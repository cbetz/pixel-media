"""Download helpers (pixelmedia.sources): retries, ArcGIS paging and checks,
the coordinate conversion, the PII guard, resumable file downloads, the
write-once rule for raw files a script derives itself, and Overpass replies
with or without their contact and address tags.

No network: HTTP is a scripted session or a small fake ArcGIS layer."""

import hashlib
import json
import re
from datetime import datetime, timedelta, timezone
from email.utils import format_datetime

import pytest
import requests
from pyproj import Transformer
from shapely.geometry import Polygon, box

from pixelmedia import sources
from pixelmedia.projection import load_config

BBOX = [-75.2, 39.9, -75.1, 40.0]
BASE = "https://example.test/arcgis/rest/services"


class _Resp:
    def __init__(self, body):
        self._body = body

    def json(self):
        return self._body


@pytest.fixture
def raw(tmp_path, monkeypatch):
    """A temporary data/raw; no sleeping."""
    monkeypatch.setattr(sources.time, "sleep", lambda s: None)
    monkeypatch.setattr(sources, "RAW", tmp_path)
    monkeypatch.setattr(sources, "MANIFEST", tmp_path / "MANIFEST.json")
    return tmp_path


def _manifest(raw):
    return json.loads((raw / "MANIFEST.json").read_text())


# ---------------------------------------------------------------- get_with_retry


def _http(status, headers=None):
    r = requests.Response()
    r.status_code = status
    r._content, r._content_consumed = b"", True  # an empty body, already read
    r.url = "https://example.test/x"
    r.headers.update(headers or {})
    return r


class _Session:
    """Answers from a script of responses and exceptions; records calls."""

    def __init__(self, script):
        self.script, self.calls = list(script), []

    def _next(self, method, url, **kw):
        self.calls.append((method, url, kw))
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    def get(self, url, **kw):
        return self._next("GET", url, **kw)

    def post(self, url, **kw):
        return self._next("POST", url, **kw)


@pytest.fixture
def http(monkeypatch):
    """Install a scripted session; returns (install, sleeps)."""
    sleeps = []
    monkeypatch.setattr(sources.time, "sleep", sleeps.append)

    def install(script):
        s = _Session(script)
        monkeypatch.setattr(sources, "session", s)
        return s

    return install, sleeps


@pytest.mark.parametrize("status", [400, 401, 403, 404, 410, 416, 422])
def test_4xx_is_raised_at_once(http, status):
    # Bug in the original: raise_for_status() sat inside the try, so a 404
    # was swallowed and asked for five more times (31 s of sleep per missing
    # imagery tile)
    install, sleeps = http
    s = install([_http(status), _http(200)])
    with pytest.raises(requests.HTTPError) as err:
        sources.get_with_retry("https://example.test/x")
    assert err.value.response.status_code == status
    assert len(s.calls) == 1 and sleeps == []


def test_408_429_and_5xx_back_off_exponentially(http):
    install, sleeps = http
    ok = _http(200)
    s = install([_http(429), _http(408), _http(500), _http(503), _http(504), ok])
    assert sources.get_with_retry("https://example.test/x") is ok
    assert len(s.calls) == 6 and sleeps == [1, 2, 4, 8, 16]


def test_retry_after_is_honoured_up_to_60_seconds(http):
    install, sleeps = http
    soon = format_datetime(datetime.now(timezone.utc) + timedelta(seconds=30), usegmt=True)
    install([_http(429, {"Retry-After": "7"}), _http(503, {"Retry-After": "3600"}),
             _http(429, {"Retry-After": soon}), _http(503, {"Retry-After": "soon"}), _http(200)])
    sources.get_with_retry("https://example.test/x")
    assert sleeps[0] == 7  # the server's number of seconds
    assert sleeps[1] == 60  # an hour is capped
    assert 25 < sleeps[2] <= 30  # an HTTP date
    assert sleeps[3] == 8  # unreadable: the ordinary backoff for the 4th try


def test_network_errors_are_retried(http):
    install, sleeps = http
    ok = _http(200)
    s = install([requests.ConnectionError("reset"), requests.Timeout("slow"), ok])
    assert sources.get_with_retry("https://example.test/x") is ok
    assert len(s.calls) == 3 and sleeps == [1, 2]


def test_the_last_failure_is_raised_without_a_final_sleep(http):
    install, sleeps = http
    s = install([_http(503)] * 3)
    with pytest.raises(requests.HTTPError) as err:
        sources.get_with_retry("https://example.test/x", tries=3)
    assert err.value.response.status_code == 503 and len(s.calls) == 3 and sleeps == [1, 2]
    sleeps.clear()
    s = install([requests.ConnectionError("down")] * 2)
    with pytest.raises(requests.ConnectionError):
        sources.get_with_retry("https://example.test/x", tries=2)
    assert len(s.calls) == 2 and sleeps == [1]


def test_success_returns_the_response_and_passes_the_request_through(http):
    install, sleeps = http
    partial = _http(206)  # the answer to a Range request is a success too
    s = install([partial])
    got = sources.get_with_retry("https://example.test/x", {"a": 1}, timeout=5, stream=True,
                                 headers={"Range": "bytes=10-"})
    assert got is partial and sleeps == []
    method, url, kw = s.calls[0]
    assert (method, url) == ("GET", "https://example.test/x")
    assert kw == {"params": {"a": 1}, "timeout": 5, "stream": True, "headers": {"Range": "bytes=10-"}}
    s = install([_http(200)])
    sources.get_with_retry("https://example.test/x", {"q": "long"}, post=True)
    method, _, kw = s.calls[0]
    assert method == "POST" and kw == {"data": {"q": "long"}, "timeout": 60, "stream": False, "headers": None}


def test_session_names_no_person_or_project():
    import os

    if "PM_USER_AGENT" in os.environ:
        pytest.skip("PM_USER_AGENT overrides the default on this machine")
    agent = sources.session.headers["User-Agent"]
    assert agent == sources.USER_AGENT == "isometric-map-build/0.1 (python-requests)"
    assert "@" not in agent and "pixel" not in agent.lower()


# ---------------------------------------------------------------- a fake ArcGIS layer


def _feature(oid, lon=-75.15, lat=39.95, **props):
    """A small square around (lon, lat) with an object id, as f=geojson returns it."""
    d = 0.0001
    ring = [[lon - d, lat - d], [lon + d, lat - d], [lon + d, lat + d], [lon - d, lat + d], [lon - d, lat - d]]
    return {"type": "Feature", "id": oid, "geometry": {"type": "Polygon", "coordinates": [ring]},
            "properties": {"objectid": oid, **props}}


class _Layer:
    """Stands in for sources.get_with_retry in front of one ArcGIS layer.

    Honours where "<field> > N", orderByFields, resultOffset, resultRecordCount
    and returnCountOnly like a FeatureServer does, with the misbehaviours of
    the real servers as switches."""

    def __init__(self, features, max_records=2, pagination=True, count_extra=0, state_plane=False,
                 claims_sr=True, shuffle_pages=False, ignores_order=False, reverses_pages=False):
        self.features, self.max_records, self.pagination = features, max_records, pagination
        self.count_extra, self.state_plane, self.claims_sr = count_extra, state_plane, claims_sr
        self.shuffle_pages = shuffle_pages
        # ignores_order: orderByFields has no effect, rows come as stored.
        # reverses_pages: the right rows for each page, highest id first
        self.ignores_order, self.reverses_pages = ignores_order, reverses_pages
        self.requests = []

    @property
    def pages(self):
        return [r for r in self.requests if "returnCountOnly" not in r]

    @staticmethod
    def _value(feature, field):
        # field names are case-insensitive in ArcGIS SQL
        return next(v for k, v in feature["properties"].items() if k.lower() == field.lower())

    def _matching(self, p):
        rows = list(self.features)
        m = re.search(r"(\w+) > (-?\d+)", p["where"])
        if m:
            rows = [f for f in rows if self._value(f, m.group(1)) > int(m.group(2))]
        if p.get("orderByFields") and not self.ignores_order:
            rows.sort(key=lambda f: self._value(f, p["orderByFields"]))
        return rows

    def _project(self, feature):
        to_feet = Transformer.from_crs("EPSG:6318", "EPSG:6565", always_xy=True)
        ring = [list(to_feet.transform(x, y)) for x, y in feature["geometry"]["coordinates"][0]]
        return {**feature, "geometry": {"type": "Polygon", "coordinates": [ring]}}

    def __call__(self, url, params=None, **kw):
        p = dict(params or {})
        self.requests.append(p)
        rows = self._matching(p)
        if p.get("returnCountOnly") == "true":
            return _Resp({"count": len(rows) + self.count_extra})
        if "resultOffset" in p and not self.pagination:
            return _Resp({"error": {"code": 400, "message": "Pagination is not supported."}})
        start = int(p.get("resultOffset", 0))
        if self.shuffle_pages and start:
            start -= 1  # no stable order: the next page overlaps the last
        size = min(self.max_records, int(p.get("resultRecordCount", self.max_records)))
        page = rows[start:start + size]
        if self.reverses_pages:
            page = page[::-1]
        body = {"type": "FeatureCollection", "features": page}
        if str(p["outSR"]) != "4326":
            if self.state_plane:
                body["features"] = [self._project(f) for f in page]
            if self.claims_sr:
                served = p["outSR"] if self.state_plane else 4326
                body["crs"] = {"type": "name", "properties": {"name": f"EPSG:{served}"}}
        if start + size < len(rows):
            body["properties"] = {"exceededTransferLimit": True}
        return _Resp(body)


@pytest.fixture
def layer(raw, monkeypatch):
    def install(features, **kw):
        fake = _Layer(features, **kw)
        monkeypatch.setattr(sources, "get_with_retry", fake)
        return fake

    return install


def _fetch(name="t.geojson", **kw):
    return sources.fetch_features("svc", 0, BBOX, name, "test layer", base_url=BASE, **kw)


def _ids(path):
    return [f["properties"]["objectid"] for f in json.loads(path.read_text())["features"]]


# ---------------------------------------------------------------- defaults: as before


def test_count_query_retries_an_error_body(tmp_path, monkeypatch):
    # Real case (Oct. 23, twice): the count query came back HTTP 200 with an
    # ArcGIS "error" body, and fetch_features crashed with KeyError: 'count'.
    # The feature pages already retried those; the count query didn't
    feature = {"type": "Feature", "geometry": None, "properties": {"objectid": 1}}
    replies = iter([
        {"type": "FeatureCollection", "features": [feature]},  # page 1
        {"error": {"code": 500, "message": "Unable to perform query"}},  # count, transient
        {"count": 1},  # count, retried
    ])
    monkeypatch.setattr(sources, "get_with_retry", lambda *a, **k: _Resp(next(replies)))
    monkeypatch.setattr(sources.time, "sleep", lambda s: None)
    monkeypatch.setattr(sources, "RAW", tmp_path)
    monkeypatch.setattr(sources, "MANIFEST", tmp_path / "MANIFEST.json")
    out = sources.fetch_features("svc", 0, [-75.2, 39.9, -75.1, 40.0], "test.geojson", "test layer",
                                 base_url="https://example.test/arcgis/rest/services")
    assert len(json.loads(out.read_text())["features"]) == 1


def test_default_arguments_send_the_request_they_always_sent(raw, layer):
    features = [_feature(i) for i in (1, 2, 3)]
    fake = layer(features, max_records=5)
    out = _fetch()
    page, count = fake.requests
    assert page == {"where": "1=1", "geometry": "-75.2,39.9,-75.1,40.0", "geometryType": "esriGeometryEnvelope",
                    "inSR": 4326, "spatialRel": "esriSpatialRelIntersects", "outFields": "*", "outSR": 4326,
                    "f": "geojson", "orderByFields": "objectid", "resultOffset": 0}
    assert count == {**{k: v for k, v in page.items() if k != "resultOffset"}, "returnCountOnly": "true", "f": "json"}
    # the file is the features exactly as the server sent them
    assert json.loads(out.read_text()) == {"type": "FeatureCollection", "features": features}
    entry = _manifest(raw)["t.geojson"]
    assert list(entry) == ["description", "query_url", "query_geometry", "bbox_wgs84", "feature_count", "fetched_at"]
    assert entry["feature_count"] == 3 and entry["bbox_wgs84"] == BBOX and entry["query_geometry"] is None
    assert entry["query_url"] == (f"{BASE}/svc/FeatureServer/0/query?where=1%3D1&geometryType=esriGeometryEnvelope"
                                  "&inSR=4326&spatialRel=esriSpatialRelIntersects&outFields=%2A&outSR=4326&f=geojson"
                                  "&orderByFields=objectid")
    assert not list(raw.glob("*.part"))


def test_offset_paging_follows_the_transfer_limit_flag(raw, layer):
    fake = layer([_feature(i) for i in range(1, 6)], max_records=2)
    assert _ids(_fetch()) == [1, 2, 3, 4, 5]
    assert [r["resultOffset"] for r in fake.pages] == [0, 2, 4]
    assert all("resultRecordCount" not in r for r in fake.requests)  # the server's own page size, as before


def test_polygon_query_is_posted_with_the_rings(raw, monkeypatch):
    calls = []

    def fake(url, params=None, **kw):
        calls.append((dict(params), kw))
        return _Resp({"count": 1} if "returnCountOnly" in params else {"features": [_feature(1)]})

    monkeypatch.setattr(sources, "get_with_retry", fake)
    poly = Polygon([(-75.2, 39.9), (-75.1, 39.9), (-75.1, 40.0), (-75.2, 39.9)])
    _fetch(polygon=poly)
    assert all(kw == {"post": True} for _, kw in calls)
    sent = json.loads(calls[0][0]["geometry"])
    assert calls[0][0]["geometryType"] == "esriGeometryPolygon" and sent["spatialReference"] == {"wkid": 4326}
    assert len(sent["rings"]) == 1 and sent["rings"][0][0] == [-75.2, 39.9]
    assert _manifest(raw)["t.geojson"]["query_geometry"] == calls[0][0]["geometry"]


def test_an_existing_file_is_skipped_or_refused_for_another_extent(raw, layer):
    fake = layer([_feature(1)])
    _fetch()
    n = len(fake.requests)
    assert _fetch() == raw / "t.geojson" and len(fake.requests) == n  # no request at all
    with pytest.raises(SystemExit, match="was fetched for bbox"):
        sources.fetch_features("svc", 0, [-75.3, 39.9, -75.1, 40.0], "t.geojson", "test layer", base_url=BASE)


def test_the_server_has_no_default(raw, layer):
    # base_url used to default to the City of Philadelphia's ArcGIS
    # organisation, so a fetcher that forgot it queried Philadelphia. Now it
    # has to be named, and the Philadelphia addresses are gone
    fake = layer([_feature(1)])
    with pytest.raises(TypeError, match="base_url"):
        sources.fetch_features("svc", 0, BBOX, "t.geojson", "test layer")
    with pytest.raises(TypeError, match="base_url"):
        sources.fetch_area_features(load_config("oldcity"), "svc", 0, "buildings", "test layer")
    assert fake.requests == [] and list(raw.iterdir()) == []
    assert not hasattr(sources, "CITY_FEATURES") and not hasattr(sources, "CITY_TILES")
    # it may still be given by position, where it always was
    out = sources.fetch_features("svc", 0, BBOX, "t.geojson", "test layer", BASE, "MapServer")
    assert out == raw / "t.geojson" and f"{BASE}/svc/MapServer/0/query?" in _manifest(raw)["t.geojson"]["query_url"]


def _calls(tree, names):
    """Every call of one of `names` in a parsed module, as plain function or attribute."""
    import ast

    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            name = getattr(node.func, "id", None) or getattr(node.func, "attr", None)
            if name in names:
                yield name, node


def test_every_fetch_in_the_repository_names_its_server():
    # Several fetch scripts run on import, so they are read here, not run
    import ast

    from pixelmedia.projection import REPO_ROOT

    found = 0
    for path in sorted([*(REPO_ROOT / "scripts").glob("*.py"), *(REPO_ROOT / "src" / "pixelmedia").glob("*.py")]):
        try:
            tree = ast.parse(path.read_text())
        except SyntaxError:  # a file someone is in the middle of editing: not this test's business
            continue
        for name, call in _calls(tree, ("fetch_features", "fetch_area_features")):
            found += 1
            named = any(k.arg in ("base_url", None) for k in call.keywords)  # None: **kwargs passed on
            by_position = name == "fetch_features" and len(call.args) >= 6
            assert named or by_position, f"{path.name}:{call.lineno}: {name}() without base_url"
    assert found >= 8, "found fewer fetch calls than the repository has: this test checked too little"


# ---------------------------------------------------------------- derived raw files


def test_the_checksum_of_a_ground_follows_its_outline_to_a_decimetre():
    # What a derived file was cut to, in one line of its metadata (scripts/01b_merge_footprints.py records
    # it, the runner compares it): the shape's rings and points in order, each coordinate to six decimals
    ground = Polygon([(-75.40, 39.91), (-75.38, 39.91), (-75.38, 39.93), (-75.40, 39.93)])
    first = sources.ground_sha256(ground)
    assert re.fullmatch(r"[0-9a-f]{64}", first) and sources.ground_sha256(Polygon(ground.exterior.coords)) == first
    # noise far under the sixth decimal is the same ground, also where it crosses zero
    noisy = Polygon([(x + 3e-9, y - 3e-9) for x, y in ground.exterior.coords])
    assert sources.ground_sha256(noisy) == first
    assert sources.ground_sha256(box(-1e-9, 0, 1, 1)) == sources.ground_sha256(box(1e-9, 0, 1, 1))
    # a corner moved by a metre, a hole, a second piece, another start of the ring: other ground
    moved = Polygon([(-75.40001, 39.91), *list(ground.exterior.coords)[1:-1]])
    holed = Polygon(ground.exterior.coords, [[(-75.39, 39.92), (-75.389, 39.92), (-75.389, 39.921)]])
    two = ground.union(box(-75.37, 39.91, -75.36, 39.92))
    others = {sources.ground_sha256(g) for g in (moved, holed, two, box(-75.40, 39.91, -75.38, 39.93))}
    assert len(others) == 4 and first not in others
    # and of the ground of a real config: the same twice
    from pixelmedia.projection import render_ground_polygon

    cfg = load_config("oldcity")
    assert sources.ground_sha256(render_ground_polygon(cfg)) == sources.ground_sha256(render_ground_polygon(cfg))


def test_write_raw_and_already_fetched_give_a_script_the_raw_file_rule(raw, capsys):
    # What 02, 04, 04h, 04i, 04j, landcover.fetch and property_attrs.fetch_nsi
    # do for a raw file they derive themselves: skip if it is there, refuse
    # another extent, never leave a truncated file under the final name
    name = "sub/t_water.geojson"
    assert sources.already_fetched(name, BBOX) is None
    sources.write_raw(raw / name, '{"type": "FeatureCollection", "features": []}')  # the folder is made
    assert json.loads((raw / name).read_text())["features"] == [] and not list(raw.rglob("*.part"))
    # no manifest entry yet (or one without a bbox): skipped without a comparison
    assert sources.already_fetched(name, BBOX) == raw / name
    assert "already downloaded" in capsys.readouterr().out
    sources.record(name, {"description": "test", "bbox_wgs84": BBOX})
    assert sources.already_fetched(name, [v + 1e-9 for v in BBOX]) == raw / name  # the same box to 7 decimals
    with pytest.raises(SystemExit, match="was fetched for bbox"):
        sources.already_fetched(name, [-75.3, 39.9, -75.1, 40.0])
    # a path given as text is written just the same
    sources.write_raw(str(raw / "plain.json"), "{}")
    assert (raw / "plain.json").read_text() == "{}"


def test_write_raw_replaces_nothing_until_the_text_is_whole(raw, monkeypatch):
    out = raw / "t.geojson"
    out.write_text("old")
    real = type(out).write_text

    def dies_midway(self, text, *a, **k):
        real(self, text[:3], *a, **k)
        raise OSError("disk full")

    with monkeypatch.context() as patch:
        patch.setattr(type(out), "write_text", dies_midway)
        with pytest.raises(OSError):
            sources.write_raw(out, "new content")
    assert out.read_text() == "old"  # the half-written text never took the final name
    sources.write_raw(out, "new content")  # and the leftover does not get in the way of the next run
    assert out.read_text() == "new content" and not list(raw.glob("*.part"))


def test_the_water_readers_look_the_raw_folder_up_when_they_are_called(tmp_path, monkeypatch):
    # pixelmedia.water and pixelmedia.waterpaint used to copy sources.RAW when
    # they were imported. Imported for the first time by a test that had
    # sources.RAW on a temporary folder, they went on reading that folder for
    # the rest of the run; imported earlier, they ignored the test's folder.
    # Now the folder is whatever sources.RAW is at the call
    from pixelmedia import projection, water, waterpaint

    cfg = {"name": "t", "bbox_wgs84": [-75.3899, 39.9202, -75.3879, 39.9214], "projection_origin": [-75.3889, 39.9208],
           "camera": {"view_bearing_deg": 54, "elevation_deg": 45, "meters_per_pixel": 0.293, "frame_px": 1024},
           "max_height_m": 20}
    frame, cam = projection.local_frame(cfg), projection.IsoCamera.from_config(cfg)

    def pond(folder, half_deg):
        lon, lat = cfg["projection_origin"]
        ring = [[lon - half_deg, lat - half_deg], [lon + half_deg, lat - half_deg], [lon + half_deg, lat + half_deg],
                [lon - half_deg, lat + half_deg], [lon - half_deg, lat - half_deg]]
        folder.mkdir()
        (folder / "t_water.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": [
            {"type": "Feature", "properties": {}, "geometry": {"type": "Polygon", "coordinates": [ring]}}]}))

    pond(tmp_path / "small", 0.0001)
    pond(tmp_path / "large", 0.0003)
    areas = {}
    for name in ("small", "large", "small"):
        monkeypatch.setattr(sources, "RAW", tmp_path / name)
        areas[name] = water.water_screen_geometry(cfg, frame, cam).area
        assert waterpaint.water_geometry(cfg, frame, cam, 0.0, 0.0, "water").area == pytest.approx(areas[name])
        assert waterpaint.water_geometry(cfg, frame, cam, 0.0, 0.0, "water_nhd").is_empty  # no such file there
    assert areas["small"] > 0 and areas["large"] == pytest.approx(9 * areas["small"], rel=1e-3)
    # neither module keeps a folder of its own to go stale
    assert "RAW" not in vars(water) and "RAW" not in vars(waterpaint)


def test_the_helpers_have_one_name_and_every_caller_uses_it():
    # They were _already_fetched and _write_raw, called from seven other
    # files; a caller left on the old name would fail only when it is run
    from pixelmedia.projection import REPO_ROOT

    assert not hasattr(sources, "_already_fetched") and not hasattr(sources, "_write_raw")
    old = [f"{path.relative_to(REPO_ROOT)}:{n}"
           for folder in ("scripts", "src/pixelmedia")
           for path in sorted((REPO_ROOT / folder).glob("*.py"))
           for n, line in enumerate(path.read_text().splitlines(), 1)
           if "_already_fetched" in line or "_write_raw" in line]
    assert old == []


# ---------------------------------------------------------------- out_fields and the PII guard


def test_out_fields_as_a_sequence_or_a_string(raw, layer):
    fake = layer([_feature(1)])
    _fetch("a.geojson", out_fields=["objectid", "class", "height_estimate"])
    _fetch("b.geojson", out_fields="objectid,class")
    assert fake.requests[0]["outFields"] == "objectid,class,height_estimate"
    assert fake.requests[2]["outFields"] == "objectid,class"
    assert "outFields=objectid%2Cclass%2Cheight_estimate" in _manifest(raw)["a.geojson"]["query_url"]


def test_forbidden_out_fields_are_refused_before_any_request(raw, layer):
    fake = layer([_feature(1)])
    with pytest.raises(ValueError, match="forbidden.*OWNER1"):
        _fetch(out_fields=["PIN", "OWNER1", "LEGAL2"])
    with pytest.raises(ValueError, match="forbidden"):
        _fetch(out_fields="objectid, val_struct")
    assert fake.requests == [] and list(raw.iterdir()) == []


def test_a_result_with_personal_fields_is_never_written(raw, layer):
    # outFields=* against a parcel layer would bring owner names: the result
    # is checked whatever was asked for, and every feature, not just the first
    layer([_feature(1), _feature(2), _feature(3, OWNER1="SMITH JOHN", SALEPRICE=250000)], max_records=5)
    with pytest.raises(ValueError, match="forbidden"):
        _fetch()
    assert not (raw / "t.geojson").exists() and not (raw / "MANIFEST.json").exists()
    assert not list(raw.glob("*.part"))


# ---------------------------------------------------------------- out_sr


def test_out_sr_asks_for_state_plane_and_unprojects_locally(raw, layer):
    features = [_feature(1, -75.3917, 39.9202), _feature(2, -75.3889, 39.9180)]
    fake = layer(features, max_records=5, state_plane=True)
    out = _fetch(out_sr=6565)
    assert all(r["outSR"] == 6565 and r["f"] in ("geojson", "json") for r in fake.requests)
    got = json.loads(out.read_text())
    assert list(got) == ["type", "features"]  # plain lon/lat GeoJSON: no "crs" member
    for f, original in zip(got["features"], features):
        assert f["properties"] == original["properties"] and f["id"] == original["id"]
        for (lon, lat), (lon0, lat0) in zip(f["geometry"]["coordinates"][0], original["geometry"]["coordinates"][0]):
            # back where the server's data started, to a millimetre, with no datum shift on the way
            assert abs(lon - lon0) < 1.5e-8 and abs(lat - lat0) < 1.5e-8
            assert len(repr(lon).split(".")[1]) <= 8 and len(repr(lat).split(".")[1]) <= 8
    entry = _manifest(raw)["t.geojson"]
    assert entry["out_sr"] == 6565 and "outSR=6565" in entry["query_url"]
    for words in ("NAD83(2011) / Pennsylvania South (ftUS)", "EPSG:6318", "no datum transformation", "8 decimals"):
        assert words in entry["coordinates"]


def test_out_sr_keeps_features_without_geometry_and_other_geometry_types(raw, monkeypatch):
    to_feet = Transformer.from_crs("EPSG:6318", "EPSG:6565", always_xy=True)
    x, y = to_feet.transform(-75.15, 39.95)
    page = {"crs": {"type": "name", "properties": {"name": "EPSG:6565"}}, "features": [
        {"type": "Feature", "id": 1, "geometry": {"type": "Point", "coordinates": [x, y]},
         "properties": {"objectid": 1}},
        {"type": "Feature", "id": 2, "geometry": None, "properties": {"objectid": 2}},
        {"type": "Feature", "id": 3, "geometry": {"type": "MultiLineString", "coordinates": [[[x, y], [x + 100, y]]]},
         "properties": {"objectid": 3}}]}
    monkeypatch.setattr(sources, "get_with_retry",
                        lambda url, params=None, **k: _Resp({"count": 3} if "returnCountOnly" in params else page))
    a, b, c = json.loads(_fetch(out_sr=6565).read_text())["features"]
    assert a["geometry"] == {"type": "Point", "coordinates": [-75.15, 39.95]}
    assert b["geometry"] is None
    assert c["geometry"]["coordinates"][0][0] == [-75.15, 39.95] and c["geometry"]["coordinates"][0][1][0] > -75.15


def test_a_server_that_answers_in_another_sr_is_refused(raw, layer):
    # It says EPSG:4326 although 6565 was asked for
    layer([_feature(1)], state_plane=False, claims_sr=True)
    with pytest.raises(RuntimeError, match="asked for outSR=6565"):
        _fetch(out_sr=6565)
    # It says nothing and sends degrees: unprojected as feet they land far away
    layer([_feature(1)], state_plane=False, claims_sr=False)
    with pytest.raises(RuntimeError, match="nowhere near the query bbox"):
        _fetch(out_sr=6565)
    assert list(raw.iterdir()) == []


def test_out_sr_may_be_geographic(raw, monkeypatch):
    # NAD83 lon/lat straight from the server (outSR=4269): the numbers are
    # used as they are, only rounded
    page = {"crs": {"type": "name", "properties": {"name": "EPSG:4269"}}, "features": [
        {"type": "Feature", "id": 1, "properties": {"objectid": 1},
         "geometry": {"type": "LineString", "coordinates": [[-75.150000004, 39.950000004], [-75.14, 39.96]]}}]}
    monkeypatch.setattr(sources, "get_with_retry",
                        lambda url, params=None, **k: _Resp({"count": 1} if "returnCountOnly" in params else page))
    (f,) = json.loads(_fetch(out_sr=4269).read_text())["features"]
    assert f["geometry"]["coordinates"] == [[-75.15, 39.95], [-75.14, 39.96]]
    entry = _manifest(raw)["t.geojson"]
    assert entry["out_sr"] == 4269 and "NAD83 (EPSG:4269)" in entry["coordinates"]


def test_out_sr_must_be_a_number(raw, layer):
    fake = layer([_feature(1)])
    with pytest.raises(ValueError, match="out_sr"):
        _fetch(out_sr="NAD83")
    assert fake.requests == []
    _fetch(out_sr="4326")  # a numeric string is fine, and 4326 converts nothing
    assert "coordinates" not in _manifest(raw)["t.geojson"]


# ---------------------------------------------------------------- paging


def test_oid_paging_for_a_server_without_result_offset(raw, layer):
    fake = layer([_feature(i) for i in (3, 9, 10, 40, 41)], max_records=2, pagination=False)
    with pytest.raises(RuntimeError, match="Pagination is not supported"):
        _fetch("offset.geojson")  # what the default does against such a server
    fake.requests.clear()
    out = _fetch(paging="oid", where="class='Building'", page_size=2)
    assert _ids(out) == [3, 9, 10, 40, 41]
    assert [r["where"] for r in fake.pages] == [
        "(class='Building') AND objectid > -1", "(class='Building') AND objectid > 9",
        "(class='Building') AND objectid > 40", "(class='Building') AND objectid > 41"]  # the last page is empty
    assert all(r["orderByFields"] == "objectid" and r["resultRecordCount"] == 2 and "resultOffset" not in r
               for r in fake.pages)
    count = fake.requests[-1]
    assert count["where"] == "class='Building'" and "resultRecordCount" not in count
    entry = _manifest(raw)["t.geojson"]
    assert entry["paging"] == "oid" and entry["oid_field"] == "objectid" and entry["page_size"] == 2
    assert entry["requests"] == 4 and "objectid > <last objectid" in entry["paging_where"]
    assert "orderByFields=objectid&resultRecordCount=2" in entry["query_url"]


def test_oid_paging_keeps_going_after_a_short_page(raw, layer):
    # gis.delcopa.gov returns fewer records than asked for; only an empty page ends the download
    fake = layer([_feature(i) for i in range(1, 8)], max_records=3)
    assert _ids(_fetch(paging="oid", page_size=1000)) == [1, 2, 3, 4, 5, 6, 7]
    assert len(fake.pages) == 4


def test_oid_paging_with_another_id_field_and_explicit_fields(raw, layer):
    features = [{"type": "Feature", "geometry": None, "properties": {"FID": i, "name": f"n{i}"}} for i in (0, 1, 2)]
    fake = layer(features, max_records=2)
    out = _fetch(paging="oid", oid_field="FID", out_fields=["name"], count_check="off")
    assert [f["properties"]["FID"] for f in json.loads(out.read_text())["features"]] == [0, 1, 2]  # FID 0 is not lost
    assert fake.requests[0]["outFields"] == "name,FID"  # the paging key is asked for
    assert fake.requests[0]["where"] == "(1=1) AND FID > -1" and fake.requests[0]["orderByFields"] == "FID"
    # the id field's capitalisation is the server's business
    fake = layer([_feature(1), _feature(2)], max_records=1)
    assert _ids(_fetch("caps.geojson", paging="oid", oid_field="OBJECTID")) == [1, 2]


def test_oid_paging_needs_an_integer_id_and_progress(raw, monkeypatch):
    no_id = {"features": [{"type": "Feature", "geometry": None, "properties": {"name": "x"}}]}
    monkeypatch.setattr(sources, "get_with_retry", lambda *a, **k: _Resp(no_id))
    with pytest.raises(RuntimeError, match="integer 'objectid'"):
        _fetch(paging="oid")
    # a server that ignores the where clause would otherwise be asked forever
    stuck = {"features": [{"type": "Feature", "geometry": None, "properties": {"objectid": -5}}]}
    monkeypatch.setattr(sources, "get_with_retry", lambda *a, **k: _Resp(stuck))
    with pytest.raises(RuntimeError, match="did not advance"):
        _fetch(paging="oid")
    assert list(raw.iterdir()) == []


def _scattered(n=10):
    """Features 1..n in an order a database might hand them out in when it is not asked to sort."""
    order = [7, 2, 9, 4, 1, 10, 5, 8, 3, 6]
    return [_feature(i) for i in order[:n]]


def test_oid_paging_refuses_a_download_a_server_that_ignores_the_order_cut_short(raw, layer, capsys):
    # Paging by "objectid > last" finds everything only if each page is the
    # lowest ids left. A server that ignores orderByFields sends any four:
    # 7, 2, 9, 4, then asked for ids above 9 it sends 10 and is done, and
    # 1, 3, 5, 6 and 8 are never seen. With count_check="warn" (which both
    # DVRPC fetches use) that file used to be written, 5 features of 10 with
    # a printed warning, and skipped as "already downloaded" ever after
    fake = layer(_scattered(), max_records=4, ignores_order=True)
    with pytest.raises(RuntimeError, match=r"server reports 10 features, downloaded 5.*did not come in objectid "
                                           r"order \(page 1: objectid 2 after 7\)"):
        _fetch(paging="oid", page_size=4, count_check="warn")
    assert [r["where"] for r in fake.pages] == ["(1=1) AND objectid > -1", "(1=1) AND objectid > 9",
                                                "(1=1) AND objectid > 10"]
    assert list(raw.iterdir()) == [] and "warning" not in capsys.readouterr().out
    # strict refused it before and still does
    layer(_scattered(), max_records=4, ignores_order=True)
    with pytest.raises(RuntimeError, match="server reports 10 features, downloaded 5"):
        _fetch(paging="oid", page_size=4)
    assert list(raw.iterdir()) == []


def test_oid_paging_out_of_order_with_no_count_to_check_is_refused_at_once(raw, layer):
    fake = layer(_scattered(), max_records=4, ignores_order=True)
    with pytest.raises(RuntimeError, match=r"page 1: objectid 2 after 7.*count_check='off'.*nothing written"):
        _fetch(paging="oid", page_size=4, count_check="off")
    assert len(fake.requests) == 1 and list(raw.iterdir()) == []  # not one more page is asked for
    # ... even when nothing would have been lost: without a count there is no telling
    fake = layer([_feature(i) for i in range(1, 8)], max_records=3, reverses_pages=True)
    with pytest.raises(RuntimeError, match="page 1: objectid 2 after 3"):
        _fetch(paging="oid", count_check="off")
    assert list(raw.iterdir()) == []


@pytest.mark.parametrize("count_check", ["strict", "warn"])
def test_oid_paging_out_of_order_is_kept_when_the_count_agrees(raw, layer, capsys, count_check):
    # Each page holds the lowest ids left, only not sorted: nothing is
    # skipped, the count query confirms it, and the file is written with a
    # note of what was seen
    fake = layer([_feature(i) for i in range(1, 8)], max_records=3, reverses_pages=True)
    assert sorted(_ids(_fetch(paging="oid", count_check=count_check))) == [1, 2, 3, 4, 5, 6, 7]
    assert [r["where"] for r in fake.pages][1] == "(1=1) AND objectid > 3"
    entry = _manifest(raw)["t.geojson"]
    assert entry["pages_out_of_order"] == "page 1: objectid 2 after 3" and entry["feature_count"] == 7
    assert "did not come in objectid order" in capsys.readouterr().out


def test_oid_paging_in_order_still_only_warns_about_a_high_count(raw, layer, capsys):
    # arcgis.dvrpc.org counts a projected envelope and reports a few too
    # many. With the pages in order that stays a warning, as before
    layer([_feature(i) for i in range(1, 8)], max_records=3, count_extra=2)
    assert _ids(_fetch(paging="oid", count_check="warn")) == [1, 2, 3, 4, 5, 6, 7]
    entry = _manifest(raw)["t.geojson"]
    assert entry["server_count"] == 9 and entry["downloaded_count"] == 7 and "pages_out_of_order" not in entry
    assert "server reports 9 features, downloaded 7" in capsys.readouterr().out
    # and the same over-count is an error once a page has come out of order
    layer([_feature(i) for i in range(1, 8)], max_records=3, count_extra=2, reverses_pages=True)
    with pytest.raises(RuntimeError, match="server reports 9 features, downloaded 7.*may have skipped"):
        _fetch("again.geojson", paging="oid", count_check="warn")
    assert not (raw / "again.geojson").exists()


@pytest.mark.parametrize("paging", ["offset", "none"])
def test_a_page_whose_properties_are_null_is_read(raw, monkeypatch, paging):
    # f=geojson carries the "there is more" flag under "properties", and some
    # servers send "properties": null. `page.get("properties", {}).get(...)`
    # raised AttributeError on it
    page = {"type": "FeatureCollection", "properties": None, "features": [_feature(1), _feature(2)]}
    monkeypatch.setattr(sources, "get_with_retry",
                        lambda url, params=None, **k: _Resp({"count": 2} if "returnCountOnly" in params else page))
    assert _ids(_fetch(paging=paging)) == [1, 2]


def test_the_transfer_limit_flag_is_found_wherever_the_server_puts_it(raw, monkeypatch):
    # f=json style: at the top level, here next to a null "properties"
    pages = {0: {"properties": None, "exceededTransferLimit": True, "features": [_feature(1), _feature(2)]},
             2: {"properties": {"exceededTransferLimit": False}, "features": [_feature(3)]}}

    def fake(url, params=None, **k):
        return _Resp({"count": 3} if "returnCountOnly" in params else pages[params["resultOffset"]])

    monkeypatch.setattr(sources, "get_with_retry", fake)
    assert _ids(_fetch()) == [1, 2, 3]
    monkeypatch.setattr(sources, "get_with_retry", lambda url, params=None, **k: _Resp(pages[0]))
    with pytest.raises(RuntimeError, match="only the first 2 features"):
        _fetch("one.geojson", paging="none")


def test_paging_none_sends_one_plain_request(raw, layer):
    # The PASDA LiDAR tile index answers "Pagination is not supported." to any
    # resultOffset, and has no "objectid" to order by (seen live, Nov. 24)
    fake = layer([_feature(i) for i in (1, 2, 3)], max_records=10, pagination=False)
    assert _ids(_fetch(paging="none")) == [1, 2, 3]
    page, count = fake.requests
    assert "resultOffset" not in page and "orderByFields" not in page and "resultRecordCount" not in page
    assert "orderByFields" not in count
    assert _manifest(raw)["t.geojson"]["paging"] == "none"


def test_paging_none_refuses_a_truncated_answer(raw, layer):
    layer([_feature(i) for i in range(1, 6)], max_records=2, pagination=False)
    with pytest.raises(RuntimeError, match="only the first 2 features"):
        _fetch(paging="none")
    assert list(raw.iterdir()) == []


def test_unknown_modes_are_refused(raw, layer):
    fake = layer([_feature(1)])
    with pytest.raises(ValueError, match="paging"):
        _fetch(paging="cursor")
    with pytest.raises(ValueError, match="count_check"):
        _fetch(count_check="lenient")
    assert fake.requests == []


def test_the_same_feature_arriving_twice_is_an_error(raw, layer):
    # No stable order between pages: one feature comes twice and another is
    # lost, and the count still agrees. The original wrote that file
    fake = layer([_feature(i) for i in range(1, 6)], max_records=2, shuffle_pages=True)
    with pytest.raises(RuntimeError, match="returned twice"):
        _fetch()
    assert len(fake.pages) == 2 and list(raw.iterdir()) == []


def test_duplicates_are_found_by_property_when_features_have_no_id(raw, monkeypatch):
    row = {"type": "Feature", "geometry": None, "properties": {"OBJECTID": 7}}
    pages = iter([{"features": [row], "exceededTransferLimit": True}, {"features": [row]}])
    monkeypatch.setattr(sources, "get_with_retry", lambda *a, **k: _Resp(next(pages)))
    with pytest.raises(RuntimeError, match="feature 7 was returned twice"):
        _fetch()


# ---------------------------------------------------------------- count_check


def test_count_check_strict_refuses_a_disagreeing_count(raw, layer):
    layer([_feature(1), _feature(2)], count_extra=1)
    with pytest.raises(RuntimeError, match="server reports 3 features, downloaded 2"):
        _fetch()
    assert list(raw.iterdir()) == []


def test_count_check_warn_writes_and_records_both_numbers(raw, layer, capsys):
    # arcgis.dvrpc.org and gis.delcopa.gov count against a projected envelope
    layer([_feature(1), _feature(2)], count_extra=1)
    assert _ids(_fetch(count_check="warn")) == [1, 2]
    entry = _manifest(raw)["t.geojson"]
    assert entry["count_check"] == "warn" and entry["server_count"] == 3
    assert entry["downloaded_count"] == 2 and entry["feature_count"] == 2
    assert "server reports 3 features, downloaded 2" in capsys.readouterr().out


def test_count_check_off_asks_no_count(raw, layer):
    fake = layer([_feature(1), _feature(2)], count_extra=5)
    _fetch(count_check="off")
    assert all("returnCountOnly" not in r for r in fake.requests)
    entry = _manifest(raw)["t.geojson"]
    assert entry["count_check"] == "off" and "server_count" not in entry


# ---------------------------------------------------------------- clip


def test_clip_keeps_only_features_that_touch_the_bbox(raw, layer):
    inside, edge = _feature(1, -75.15, 39.95), _feature(2, -75.2, 39.9)  # the second straddles the corner
    outside = _feature(3, -75.2005, 39.95)  # 40 m west of the box: a projected envelope returns it
    no_geometry = {"type": "Feature", "id": 4, "geometry": None, "properties": {"objectid": 4}}
    layer([inside, edge, outside, no_geometry], max_records=10)
    assert _ids(_fetch(clip=True)) == [1, 2]
    entry = _manifest(raw)["t.geojson"]
    assert entry["feature_count"] == 2 and entry["downloaded_count"] == 4
    assert "bbox" in entry["clip"] and "lon/lat" in entry["clip"]
    # without clip everything the server sent is kept, as before
    assert _ids(_fetch("all.geojson")) == [1, 2, 3, 4]
    assert "clip" not in _manifest(raw)["all.geojson"] and "downloaded_count" not in _manifest(raw)["all.geojson"]


def test_clip_uses_the_query_polygon_when_there_is_one(raw, layer):
    triangle = Polygon([(-75.2, 39.9), (-75.1, 39.9), (-75.2, 40.0), (-75.2, 39.9)])  # the south-west half
    layer([_feature(1, -75.18, 39.92), _feature(2, -75.12, 39.98)], max_records=10)  # the second: in the bbox only
    assert box(*BBOX).contains(box(-75.1201, 39.9799, -75.1199, 39.9801))
    assert _ids(_fetch(polygon=triangle, clip=True)) == [1]
    assert "polygon" in _manifest(raw)["t.geojson"]["clip"]


def test_clip_is_done_after_unprojecting(raw, layer):
    # State Plane coordinates are compared with the lon/lat box only once they are lon/lat
    layer([_feature(1, -75.15, 39.95), _feature(2, -75.2005, 39.95)], max_records=10, state_plane=True)
    assert _ids(_fetch(out_sr=6565, clip=True, count_check="warn")) == [1]


def test_clip_tolerates_invalid_geometry(raw, layer):
    bowtie = _feature(1)
    c = bowtie["geometry"]["coordinates"][0]
    bowtie["geometry"]["coordinates"][0] = [c[0], c[2], c[1], c[3], c[0]]  # self-crossing
    layer([bowtie])
    assert _ids(_fetch(clip=True)) == [1]


# ---------------------------------------------------------------- licence, credit, area fetch


def test_license_and_credit_are_recorded_when_given(raw, layer):
    layer([_feature(1)])
    _fetch("with.geojson", license="DVRPC Data License (credit required)",
           credit="Delaware Valley Regional Planning Commission (DVRPC)")
    _fetch("without.geojson")
    m = _manifest(raw)
    assert m["with.geojson"]["license"] == "DVRPC Data License (credit required)"
    assert m["with.geojson"]["credit"] == "Delaware Valley Regional Planning Commission (DVRPC)"
    assert "license" not in m["without.geojson"] and "credit" not in m["without.geojson"]


def test_area_fetch_passes_keyword_arguments_through(monkeypatch):
    calls = []
    monkeypatch.setattr(sources, "fetch_features", lambda *a, **k: calls.append((a, k)) or "path")
    kw = dict(base_url=BASE, where="class='Building'", out_fields=["objectid", "class"], out_sr=6565, paging="oid",
              oid_field="objectid", page_size=500, count_check="warn", clip=True, license="L", credit="C")
    # an unclipped area: by bounding box
    cfg = load_config("oldcity")
    assert sources.fetch_area_features(cfg, "svc", 0, "buildings", "desc", **kw) == "path"
    args, got = calls[0]
    assert args[:2] == ("svc", 0) and args[3:] == ("oldcity_buildings.geojson", "desc") and got == kw
    assert len(args[2]) == 4 and args[2][0] < -75.14 < args[2][2]
    # a clipped area: by the ground polygon its kept frames see, bounds as the bbox
    clipped = {**cfg, "name": "clipped", "clip_frames_to_area": True}
    sources.fetch_area_features(clipped, "svc", 0, "buildings", "desc", **kw)
    args, got = calls[1]
    poly = got.pop("polygon")
    assert got == kw and args[2] == list(poly.bounds) and args[3] == "clipped_buildings.geojson"
    assert poly.geom_type == "Polygon" and poly.area < box(*calls[0][0][2]).area  # less than the whole rectangle


# ---------------------------------------------------------------- Carto and Overpass


def _carto_env(tmp_path, monkeypatch, pages):
    replies = iter(pages)
    monkeypatch.setattr(sources, "get_with_retry", lambda *a, **k: _Resp(next(replies)))
    monkeypatch.setattr(sources.time, "sleep", lambda s: None)
    monkeypatch.setattr(sources, "RAW", tmp_path)
    monkeypatch.setattr(sources, "MANIFEST", tmp_path / "MANIFEST.json")


def test_carto_fetch_pages_and_records(tmp_path, monkeypatch):
    feat = lambda i: {"type": "Feature", "geometry": None, "properties": {"parcel_number": str(i)}}  # noqa: E731
    _carto_env(tmp_path, monkeypatch, [{"type": "FeatureCollection", "features": [feat(1), feat(2)]},
                                       {"type": "FeatureCollection", "features": [feat(3)]}])
    out = sources.fetch_carto("SELECT the_geom, parcel_number FROM t ORDER BY cartodb_id", [-75.2, 39.9, -75.1, 40.0],
                              "a_opa.geojson", "test", page=2)
    assert [f["properties"]["parcel_number"] for f in json.loads(out.read_text())["features"]] == ["1", "2", "3"]
    assert json.loads((tmp_path / "MANIFEST.json").read_text())["a_opa.geojson"]["feature_count"] == 3


def test_carto_fetch_refuses_pii_and_writes_nothing(tmp_path, monkeypatch):
    # If the service ever returned owner fields (a changed view, a typo in a
    # column list), nothing reaches data/raw
    bad = {"type": "Feature", "geometry": None, "properties": {"parcel_number": "1", "owner_1": "SMITH JOHN"}}
    _carto_env(tmp_path, monkeypatch, [{"type": "FeatureCollection", "features": [bad]}])
    with pytest.raises(ValueError, match="forbidden"):
        sources.fetch_carto("SELECT the_geom, parcel_number FROM t ORDER BY cartodb_id", [-75.2, 39.9, -75.1, 40.0],
                            "b_opa.geojson", "test")
    assert not (tmp_path / "b_opa.geojson").exists()


def test_overpass_fetch_records_the_odbl_credit(tmp_path, monkeypatch):
    body = {"elements": [{"type": "way", "id": 1, "tags": {"building": "yes", "building:colour": "#c8b89a"},
                          "geometry": [{"lat": 39.95, "lon": -75.16}]}]}
    _carto_env(tmp_path, monkeypatch, [body])
    out = sources.fetch_overpass("[out:json];way[building](39.9,-75.2,40.0,-75.1);out tags geom;",
                                 [-75.2, 39.9, -75.1, 40.0], "a_osm.json", "test")
    assert json.loads(out.read_text()) == body  # the server's JSON as received
    assert json.loads(out.read_text())["elements"][0]["id"] == 1
    entry = json.loads((tmp_path / "MANIFEST.json").read_text())["a_osm.json"]
    assert "ODbL" in entry["license"] and entry["credit"] == "© OpenStreetMap contributors"
    assert not list(tmp_path.glob("*.part"))


QUERY = "[out:json];way[building](39.9,-75.2,40.0,-75.1);out tags geom;"
ELEMENTS = {"version": 0.6, "elements": [{"type": "node", "id": 1, "lat": 39.95, "lon": -75.16}]}
TIMED_OUT = {"version": 0.6, "elements": [],
             "remark": 'runtime error: Query timed out in "query" at line 1 after 180 seconds.'}


class _NotJson:
    def json(self):
        raise requests.exceptions.JSONDecodeError("Expecting value", "<html>busy</html>", 0)


def _overpass_env(raw, monkeypatch, replies):
    replies, calls = list(replies), []

    def fake(url, params=None, **kw):
        calls.append(params)
        reply = replies.pop(0)
        return reply if isinstance(reply, _NotJson) else _Resp(reply)

    monkeypatch.setattr(sources, "get_with_retry", fake)
    return calls


def test_overpass_asks_again_after_a_reply_that_is_not_usable(raw, monkeypatch):
    # Seen on Nov. 24: one request came back as an HTML page and the identical
    # retry worked. A timed-out query answers HTTP 200 with what it had so far
    calls = _overpass_env(raw, monkeypatch, [_NotJson(), TIMED_OUT, {"remark": "busy"}, ELEMENTS])
    out = sources.fetch_overpass(QUERY, BBOX, "a.json", "test")
    assert json.loads(out.read_text()) == ELEMENTS and len(calls) == 4
    assert _manifest(raw)["a.json"]["feature_count"] == 1


def test_overpass_never_writes_an_incomplete_result(raw, monkeypatch):
    # Written once, a truncated file would be skipped as "already downloaded" for good
    calls = _overpass_env(raw, monkeypatch, [TIMED_OUT] * 4)
    with pytest.raises(RuntimeError, match="incomplete result.*timed out"):
        sources.fetch_overpass(QUERY, BBOX, "a.json", "test")
    assert len(calls) == 4 and list(raw.iterdir()) == []
    _overpass_env(raw, monkeypatch, [_NotJson()] * 4)
    with pytest.raises(RuntimeError, match="no elements in the response"):
        sources.fetch_overpass(QUERY, BBOX, "a.json", "test")
    assert list(raw.iterdir()) == []
    # an empty answer without a remark is a real answer: nothing is mapped there
    _overpass_env(raw, monkeypatch, [{"version": 0.6, "elements": []}])
    assert json.loads(sources.fetch_overpass(QUERY, BBOX, "empty.json", "test").read_text())["elements"] == []


# A shop, a house and a track as OpenStreetMap tags them: the tags the map
# uses next to the ones that say how to reach someone, where a property is,
# or who owns it
SHOP = {"type": "way", "id": 11, "nodes": [1, 2, 3, 1], "geometry": [{"lat": 39.918, "lon": -75.389}] * 4,
        "tags": {"building": "retail", "name": "A Shop", "building:levels": "2", "phone": "+1 610 555 0100",
                 "fax": "+1 610 555 0101", "email": "info@example.test", "website": "https://example.test",
                 "url": "https://example.test/menu", "contact:facebook": "ashop", "contact:phone": "+1 610 555 0100",
                 "addr:housenumber": "12", "addr:street": "West State Street", "addr:city": "Media",
                 "opening_hours": "Mo-Sa 10:00-18:00", "operator:website": "https://chain.example.test"}}
HOUSE = {"type": "way", "id": 12, "tags": {"building": "house", "addr:housenumber": "301", "addr:unit": "B"}}
TRACK = {"type": "way", "id": 13, "tags": {"railway": "rail", "name": "Media/Wawa Line", "owner": "A Transit Authority",
                                         "operator": "A Transit Authority"}}
PLAIN = {"type": "way", "id": 14, "tags": {"building": "yes"}}
BARE = {"type": "node", "id": 15, "lat": 39.92, "lon": -75.39}  # no tags at all
RELATION = {"type": "relation", "id": 16,
            "tags": {"type": "multipolygon", "building": "yes", "addr:street": "Front St"},
            "members": [{"type": "way", "ref": 1, "role": "outer", "geometry": [{"lat": 39.9, "lon": -75.4}]}]}
REPLY = {"version": 0.6, "generator": "Overpass API", "osm3s": {"timestamp_osm_base": "2026-11-24T08:44:52Z"},
         "elements": [SHOP, HOUSE, TRACK, PLAIN, BARE, RELATION]}


def test_contact_and_address_tags_are_named_by_key_or_prefix():
    for key in ("phone", "fax", "email", "website", "url", "owner", "contact:facebook", "contact:phone",
                "addr:housenumber", "addr:street", "addr:city", "addr:postcode", "addr:unit", "addr:"):
        assert sources.is_contact_tag(key), key
    # what the map uses, and keys that only look alike
    for key in ("name", "building", "building:levels", "amenity", "operator", "opening_hours", "operator:website",
                "brand:website", "phone_booth", "email:note", "owners", "address", "contact", "source:addr", "Phone"):
        assert not sources.is_contact_tag(key), key


def test_strip_contact_tags_removes_those_tags_and_nothing_else():
    import copy

    before = copy.deepcopy(REPLY)
    body, removed = sources.strip_contact_tags(REPLY)
    assert REPLY == before  # the reply handed in is not changed
    assert removed == {"addr:city": 1, "addr:housenumber": 2, "addr:street": 2, "addr:unit": 1, "contact:facebook": 1,
                       "contact:phone": 1, "email": 1, "fax": 1, "owner": 1, "phone": 1, "url": 1, "website": 1}
    assert list(removed) == sorted(removed)
    shop, house, track, plain, bare, relation = body["elements"]
    assert shop["tags"] == {"building": "retail", "name": "A Shop", "building:levels": "2",
                            "opening_hours": "Mo-Sa 10:00-18:00", "operator:website": "https://chain.example.test"}
    # in the order they had
    assert list(shop["tags"]) == ["building", "name", "building:levels", "opening_hours", "operator:website"]
    assert house["tags"] == {"building": "house"} and track["tags"] == {
        "railway": "rail", "name": "Media/Wawa Line", "operator": "A Transit Authority"}
    assert relation["tags"] == {"type": "multipolygon", "building": "yes"}
    assert relation["members"] == RELATION["members"]
    # ids, geometry and the reply's own members are untouched, in their order
    assert {k: v for k, v in shop.items() if k != "tags"} == {k: v for k, v in SHOP.items() if k != "tags"}
    assert list(body) == list(REPLY) and [e["id"] for e in body["elements"]] == [11, 12, 13, 14, 15, 16]
    assert {k: v for k, v in body.items() if k != "elements"} == {k: v for k, v in REPLY.items() if k != "elements"}
    # elements with nothing to remove are not even copied
    assert plain is PLAIN and bare is BARE
    # and stripping twice changes nothing more
    again, none = sources.strip_contact_tags(body)
    assert again == body and none == {}


def test_strip_contact_tags_on_a_reply_with_nothing_to_remove():
    reply = {"version": 0.6, "elements": [PLAIN, BARE]}
    body, removed = sources.strip_contact_tags(reply)
    assert body == reply and removed == {} and json.dumps(body) == json.dumps(reply)
    assert sources.strip_contact_tags({"elements": []}) == ({"elements": []}, {})


def test_overpass_keeps_every_tag_unless_asked_not_to(raw, monkeypatch):
    # What every fetch script gets today: the reply as received, and a
    # manifest entry with the keys it always had
    _overpass_env(raw, monkeypatch, [REPLY])
    out = sources.fetch_overpass(QUERY, BBOX, "a.json", "test")
    assert json.loads(out.read_text()) == REPLY and out.read_text() == json.dumps(REPLY)
    assert list(_manifest(raw)["a.json"]) == ["description", "query_url", "query", "bbox_wgs84", "feature_count",
                                               "license", "credit", "fetched_at"]


def test_overpass_can_store_a_reply_without_contact_and_address_tags(raw, monkeypatch, capsys):
    _overpass_env(raw, monkeypatch, [REPLY])
    out = sources.fetch_overpass(QUERY, BBOX, "a.json", "test", strip_contact=True)
    stored = out.read_text()
    assert json.loads(stored) == sources.strip_contact_tags(REPLY)[0]
    for word in ("555 0100", "info@example.test", "https://example.test", "ashop", "West State Street", "301",
                 '"owner"', "addr:", "contact:"):
        assert word not in stored, word
    for word in ("A Shop", "Media/Wawa Line", "building:levels", "A Transit Authority", "2026-11-24T08:44:52Z"):
        assert word in stored, word  # the operator tag stays: only "owner" is on the list
    entry = _manifest(raw)["a.json"]
    assert entry["feature_count"] == 6  # every element is still there
    assert entry["tags_removed"] == {
        "keys": ["phone", "fax", "email", "website", "url", "owner"], "prefixes": ["contact:", "addr:"], "count": 14,
        "by_key": {"addr:city": 1, "addr:housenumber": 2, "addr:street": 2, "addr:unit": 1, "contact:facebook": 1,
                   "contact:phone": 1, "email": 1, "fax": 1, "owner": 1, "phone": 1, "url": 1, "website": 1}}
    assert "6 elements (14 contact and address tags removed)" in capsys.readouterr().out
    # a reply with none of those tags records that the rule was applied and found nothing
    _overpass_env(raw, monkeypatch, [ELEMENTS])
    sources.fetch_overpass(QUERY, BBOX, "b.json", "test", strip_contact=True)
    note = _manifest(raw)["b.json"]["tags_removed"]
    assert note["count"] == 0 and note["by_key"] == {}
    assert json.loads((raw / "b.json").read_text()) == ELEMENTS


def _overpass_calls():
    """Every call of fetch_overpass in scripts/: (script, line, the value of its strip_contact argument or None)."""
    import ast

    calls = []
    for path in sorted((sources.REPO_ROOT / "scripts").glob("*.py")):
        for node in ast.walk(ast.parse(path.read_text())):
            if not isinstance(node, ast.Call):
                continue
            name = node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, "id", None)
            if name != "fetch_overpass":
                continue
            asked = next((kw.value for kw in node.keywords if kw.arg == "strip_contact"), None)
            calls.append((path.name, node.lineno, asked.value if isinstance(asked, ast.Constant) else asked))
    return calls


def test_every_fetch_script_stores_overpass_replies_without_contact_and_address_tags():
    # Housekeeping item 12, switched on for future fetches only (review of
    # Nov. 24, RI-11): the five fetch calls ask for the tags to be left out.
    # Phone numbers, e-mail and street addresses of OpenStreetMap elements are
    # public, and nothing the map draws needs them
    from pixelmedia import region_runner
    from pixelmedia.projection import load_config

    planned = {s.cmd[0].removeprefix("scripts/") for s in region_runner.fetch_steps(load_config("media_borough"),
                                                                                     sources.REPO_ROOT)}
    calls = [c for c in _overpass_calls() if c[0] in planned]
    # (04d and 04e fetch through 04h)
    assert [c[0] for c in calls] == ["01_fetch_buildings.py", "04g_fetch_osm.py", "04h_fetch_streets.py",
                                     "04i_fetch_pools.py", "04j_fetch_parks.py"]
    assert [c for c in calls if c[2] is not True] == []
    # The original pipeline's fetchers the runner does not plan (golf, piers,
    # bridges) are as they were: no map is built from them here. The transit
    # fetcher (04r) asks Overpass for nothing any more: its tunnel query went
    # with the tunnels this map does not have (tests/test_transit.py)
    others = [c for c in _overpass_calls() if c[0] not in planned]
    assert [c[0] for c in others] == ["04n_fetch_golf.py", "04o_fetch_piers.py", "04p_fetch_bridges.py",
                                      "04q_fetch_bridge_towers.py"]
    assert all(c[2] is None for c in others)


def _text_of(node) -> str:
    """The text of a string expression in a script's source: its constant pieces, with ... for what is
    filled in at run time (an f-string's fields)."""
    import ast

    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.JoinedStr):
        return "".join(_text_of(v) if isinstance(v, ast.Constant) else "..." for v in node.values)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return _text_of(node.left) + _text_of(node.right)
    return "..."


def test_a_reply_stored_without_its_tags_is_not_described_as_received():
    # The description goes into data/raw/MANIFEST.json beside "tags_removed": three of the five calls that
    # leave the contact and address tags out still called their file the reply "as received", "with all
    # their tags" (review of the fix round, R-infra-10; 04h's call also serves 04d and 04e)
    import ast

    wrong = []
    for path in sorted((sources.REPO_ROOT / "scripts").glob("*.py")):
        tree = ast.parse(path.read_text())
        stripped = False
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            name = node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, "id", None)
            asked = next((kw.value for kw in node.keywords if kw.arg == "strip_contact"), None)
            if name != "fetch_overpass" or not (isinstance(asked, ast.Constant) and asked.value is True):
                continue
            stripped = True
            description = next((kw.value for kw in node.keywords if kw.arg == "description"), None)
            said = _text_of(description if description is not None else node.args[3])
            if "as received" in said or "all their tags" in said:
                wrong.append(f"{path.name}:{node.lineno}: {said}")
        # ... and what the script says of that file in its own words, and the scripts that fetch through it
        through_04h = path.name in ("04d_fetch_highways.py", "04e_fetch_rail.py")
        if stripped or through_04h:
            for node in ast.walk(tree):
                if isinstance(node, (ast.Module, ast.FunctionDef)):
                    doc = " ".join((ast.get_docstring(node) or "").split())
                    if "Overpass reply as received" in doc:
                        wrong.append(f"{path.name}: the docstring of {getattr(node, 'name', 'the script')}")
    assert wrong == []


def test_a_reply_already_on_disk_is_neither_fetched_again_nor_rewritten(raw, monkeypatch):
    # The switch is about the next fetch: the replies on disk were stored with
    # those tags (the footprint file records the checksum of one of them), and
    # the skip comes before the stripping
    calls = _overpass_env(raw, monkeypatch, [REPLY])
    stored = json.dumps(REPLY)
    (raw / "a.json").write_text(stored)
    (raw / "MANIFEST.json").write_text(json.dumps({"a.json": {"bbox_wgs84": BBOX, "feature_count": 6}}))
    out = sources.fetch_overpass(QUERY, BBOX, "a.json", "test", strip_contact=True)
    assert out == raw / "a.json" and calls == [] and out.read_text() == stored
    assert "555 0100" in out.read_text() and "tags_removed" not in _manifest(raw)["a.json"]


def test_overpass_file_is_skipped_or_refused_for_another_extent(raw, monkeypatch):
    calls = _overpass_env(raw, monkeypatch, [ELEMENTS])
    sources.fetch_overpass(QUERY, BBOX, "a.json", "test")
    assert sources.fetch_overpass(QUERY, BBOX, "a.json", "test") == raw / "a.json" and len(calls) == 1
    with pytest.raises(SystemExit, match="was fetched for bbox"):
        sources.fetch_overpass(QUERY, [-75.3, 39.9, -75.1, 40.0], "a.json", "test")


# ---------------------------------------------------------------- download


DATA = bytes(range(256)) * 40  # 10,240 bytes


class _Body:
    """A streamed response: status, headers, a body, optionally cut short."""

    def __init__(self, status, body, headers, drop_after=None):
        self.status_code, self.body, self.headers, self.drop_after = status, body, headers, drop_after
        self.closed = False

    def iter_content(self, chunk):
        sent = 0
        for i in range(0, len(self.body), chunk):
            if self.drop_after is not None and sent >= self.drop_after:
                raise requests.exceptions.ChunkedEncodingError("Connection broken: IncompleteRead")
            sent += len(self.body[i:i + chunk])
            yield self.body[i:i + chunk]

    def close(self):
        self.closed = True


class _FileServer:
    """Stands in for sources.get_with_retry in front of one file."""

    def __init__(self, data=DATA, ranges=True, content_type="application/zip", drops=(), short=False):
        self.data, self.ranges, self.content_type = data, ranges, content_type
        self.drops, self.short = list(drops), short
        self.requests, self.responses = [], []

    def __call__(self, url, params=None, **kw):
        headers = dict(kw.get("headers") or {})
        self.requests.append({"url": url, "headers": headers, "stream": kw.get("stream")})
        asked = headers.get("Range")
        start = int(asked.split("=")[1].rstrip("-")) if asked and self.ranges else 0
        if asked and self.ranges and start >= len(self.data):
            r = requests.Response()
            r.status_code, r.url = 416, url
            r.headers["Content-Range"] = f"bytes */{len(self.data)}"
            raise requests.HTTPError("416 Range Not Satisfiable", response=r)
        body = self.data[start:]
        h = {"Content-Type": self.content_type, "Content-Length": str(len(body))}
        status = 200
        if asked and self.ranges:
            status, h["Content-Range"] = 206, f"bytes {start}-{len(self.data) - 1}/{len(self.data)}"
        if self.short:
            body = body[: len(body) // 2]  # the connection closes early without an error
        resp = _Body(status, body, h, self.drops.pop(0) if self.drops else None)
        self.responses.append(resp)
        return resp


@pytest.fixture
def files(tmp_path, monkeypatch):
    sleeps = []
    monkeypatch.setattr(sources.time, "sleep", sleeps.append)

    def install(**kw):
        server = _FileServer(**kw)
        monkeypatch.setattr(sources, "get_with_retry", server)
        return server

    return install, tmp_path / "lidar" / "tile.laz", sleeps


def test_download_streams_to_a_part_file_and_renames(files):
    install, dest, _ = files
    server = install()
    assert sources.download("https://example.test/tile.laz", dest, chunk=1000) is True
    assert dest.read_bytes() == DATA and not dest.with_name("tile.laz.part").exists()
    (request,) = server.requests
    assert request["stream"] is True and "Range" not in request["headers"]
    assert request["headers"]["Accept-Encoding"] == "identity"  # byte offsets must be the file's own
    assert server.responses[0].closed


def test_download_returns_false_without_a_request_when_the_file_exists(files):
    install, dest, _ = files
    server = install()
    dest.parent.mkdir(parents=True)
    dest.write_bytes(b"already here")
    assert sources.download("https://example.test/tile.laz", str(dest)) is False
    assert server.requests == [] and dest.read_bytes() == b"already here"


def test_download_resumes_a_part_file_with_a_range_request(files):
    install, dest, _ = files
    server = install()
    part = dest.with_name("tile.laz.part")
    part.parent.mkdir(parents=True)
    part.write_bytes(DATA[:4000])  # left by an interrupted run
    assert sources.download("https://example.test/tile.laz", dest, chunk=1000) is True
    assert dest.read_bytes() == DATA and not part.exists()
    assert [r["headers"].get("Range") for r in server.requests] == ["bytes=4000-"]
    assert server.responses[0].status_code == 206 and len(server.responses[0].body) == len(DATA) - 4000


def test_download_starts_again_when_the_server_ignores_range(files):
    install, dest, _ = files
    server = install(ranges=False)
    part = dest.with_name("tile.laz.part")
    part.parent.mkdir(parents=True)
    part.write_bytes(b"stale bytes from another file")
    assert sources.download("https://example.test/tile.laz", dest) is True
    assert dest.read_bytes() == DATA  # not the stale bytes followed by the file
    assert server.requests[0]["headers"]["Range"] == "bytes=29-" and server.responses[0].status_code == 200


def test_download_carries_on_after_a_dropped_connection(files):
    install, dest, sleeps = files
    server = install(drops=[3000, 2000])  # two connections die mid-body
    assert sources.download("https://example.test/tile.laz", dest, chunk=1000) is True
    assert dest.read_bytes() == DATA
    assert [r["headers"].get("Range") for r in server.requests] == [None, "bytes=3000-", "bytes=5000-"]
    assert sleeps == [1, 2]
    assert all(r.closed for r in server.responses)


def test_download_notices_a_body_that_ends_early(files):
    install, dest, _ = files
    server = install(short=True)  # every answer is cut in half without an error
    with pytest.raises(RuntimeError, match="download failed after 3 attempts"):
        sources.download("https://example.test/tile.laz", dest, tries=3)
    assert not dest.exists() and len(server.requests) == 3
    assert dest.with_name("tile.laz.part").exists()  # kept for the next run to resume


def test_download_finishes_a_part_file_that_is_already_complete(files):
    # a run stopped between the last byte and the rename: the server answers 416
    install, dest, _ = files
    server = install()
    part = dest.with_name("tile.laz.part")
    part.parent.mkdir(parents=True)
    part.write_bytes(DATA)
    assert sources.download("https://example.test/tile.laz", dest) is True
    assert dest.read_bytes() == DATA and not part.exists() and len(server.requests) == 1


def test_download_discards_a_part_file_longer_than_the_file(files):
    install, dest, _ = files
    server = install()
    part = dest.with_name("tile.laz.part")
    part.parent.mkdir(parents=True)
    part.write_bytes(DATA + b"extra")
    assert sources.download("https://example.test/tile.laz", dest) is True
    assert dest.read_bytes() == DATA
    assert [r["headers"].get("Range") for r in server.requests] == [f"bytes={len(DATA) + 5}-", None]


def test_download_starts_again_when_the_server_answers_another_range(files, monkeypatch):
    # Asked for bytes 4000-, the server sends a range that starts at 3000 and
    # happens to be as long as the one asked for. Appended, the file would
    # have the right size and the wrong content
    _, dest, _ = files
    part = dest.with_name("tile.laz.part")
    part.parent.mkdir(parents=True)
    part.write_bytes(DATA[:4000])
    asked = []

    def server(url, params=None, **kw):
        asked.append((kw.get("headers") or {}).get("Range"))
        if asked[-1]:
            body = DATA[3000:3000 + len(DATA) - 4000]
            return _Body(206, body, {"Content-Type": "application/zip", "Content-Length": str(len(body)),
                                     "Content-Range": f"bytes 3000-{3000 + len(body) - 1}/{len(DATA)}"})
        return _Body(200, DATA, {"Content-Type": "application/zip", "Content-Length": str(len(DATA))})

    monkeypatch.setattr(sources, "get_with_retry", server)
    assert sources.download("https://example.test/tile.laz", dest) is True
    assert dest.read_bytes() == DATA and not part.exists()
    assert asked == ["bytes=4000-", None]  # the partial file was dropped and the file fetched whole


def test_download_refuses_an_unexpected_content_type(files):
    # an HTML error page sent with HTTP 200 must not be saved as a LAZ tile
    install, dest, _ = files
    install(data=b"<html>Not found</html>", content_type="text/html; charset=utf-8")
    with pytest.raises(RuntimeError, match="expected content type"):
        sources.download("https://example.test/tile.laz", dest, expect_content_type="application/")
    assert not dest.exists() and not dest.with_name("tile.laz.part").exists()
    # one of several accepted prefixes is enough, case-insensitively
    server = install(content_type="Application/Octet-Stream")
    assert sources.download("https://example.test/tile.laz", dest, expect_content_type=("image/", "application/octet"))
    assert dest.read_bytes() == DATA and server.responses[0].closed


def test_download_lets_http_errors_through(files, monkeypatch):
    _, dest, sleeps = files

    def missing(url, params=None, **kw):
        r = requests.Response()
        r.status_code, r.url = 404, url
        raise requests.HTTPError("404 Not Found", response=r)

    monkeypatch.setattr(sources, "get_with_retry", missing)
    with pytest.raises(requests.HTTPError):
        sources.download("https://example.test/none.laz", dest)
    assert not dest.exists() and sleeps == []


def test_download_through_the_real_retry_layer(tmp_path, monkeypatch):
    # get_with_retry and download together: a 503 on opening, then the file
    class _Raw(_Body):
        def raise_for_status(self):
            raise AssertionError("not reached")

    busy = _http(503)
    good = _Raw(200, DATA, {"Content-Type": "application/zip", "Content-Length": str(len(DATA))})
    session = _Session([busy, good])
    monkeypatch.setattr(sources, "session", session)
    monkeypatch.setattr(sources.time, "sleep", lambda s: None)
    dest = tmp_path / "a.zip"
    assert sources.download("https://example.test/a.zip", dest, expect_content_type="application/zip") is True
    assert sources.sha256_file(dest) == hashlib.sha256(DATA).hexdigest()
    assert [c[2]["stream"] for c in session.calls] == [True, True]


def test_sha256_file(tmp_path):
    p = tmp_path / "f.bin"
    p.write_bytes(b"")
    assert sources.sha256_file(p) == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    p.write_bytes(DATA * 300)  # 3 MB: several read blocks
    assert sources.sha256_file(str(p)) == hashlib.sha256(DATA * 300).hexdigest()
