"""The live feed on this machine (scripts/38_live_feed.py), its twin in
JavaScript (worker/septa-live.js normalize(), run in Chromium), and the
made-up replay (scripts/38b_live_replay.py).

No feed is asked: every answer here is a saved or made-up one, and the two
scripts' requests go to a stand-in session that only records who would have
been asked.

Fixtures (tests/fixtures/septa/):
- transitview.json, trainview.json, fetched.txt: real SEPTA TransitViewAll
  and TrainView responses from Nov. 14, 2026, cut to a few routes, plus three
  copies of a real record edited to test the filters (a report an hour old,
  one north of the box, one with SEPTA's 999 "no estimate" lateness). They
  were saved for Philadelphia's map: none of their 72 records lies in
  Media's box, so the filter tests run them with the box they were cut for
  (SAVED_BOX).
- transitview_media_edited.json, trainview_media_edited.json: EDITED COPIES
  of the two D1 trolleys and the two Media/Wawa trains of those answers, with
  only the position changed, to points on their lines inside Media's map
  (output/media_borough/audit/phaseF2/build-transit-data/make_media_fixtures.py).
  They are not SEPTA's reports of anything that happened in Media."""

import importlib.util
import json
import re
import time

import numpy as np
import pytest

import viewer_site as vs
from pixelmedia import transit as tr
from pixelmedia.projection import REPO_ROOT

FIX = REPO_ROOT / "tests" / "fixtures" / "septa"
WORKER = REPO_ROOT / "worker" / "septa-live.js"
# The box the saved answers were cut for (Philadelphia's map), only to run their records through the filters
SAVED_BOX = [-75.28399636541867, 39.86480815125875, -74.94781362117637, 40.141246179090835]


def _script(name, module):
    spec = importlib.util.spec_from_file_location(module, REPO_ROOT / "scripts" / name)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


live = _script("38_live_feed.py", "live_feed")
replay = _script("38b_live_replay.py", "live_replay")


def _worker_box():
    """The box written into the Worker (a Worker cannot read map.json)."""
    return json.loads(re.search(r"const BOUNDS = (\[[^\]]+\]);", WORKER.read_text()).group(1))


def _inputs(edited=False):
    tail = "_media_edited" if edited else ""
    return (json.loads((FIX / f"transitview{tail}.json").read_text()), json.loads((FIX / f"trainview{tail}.json").read_text()),
            int((FIX / "fetched.txt").read_text()))


def _js_normalize(calls):
    """Run the Worker's normalize() in Chromium: calls are [tv, rr, now] or [tv, rr, now, box]."""
    from playwright.sync_api import sync_playwright

    src = WORKER.read_text()
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page()
        page.set_content("<html></html>")
        page.add_script_tag(content=src + "\nwindow.__normalize = normalize; window.__ready = true;", type="module")
        page.wait_for_function("window.__ready === true")
        out = page.evaluate("(calls) => calls.map((args) => window.__normalize(...args))", calls)
        browser.close()
    return out


@pytest.fixture(scope="module")
def outputs():
    """(Python, JavaScript) on the saved answers with the box they were cut for."""
    tv, rr, now = _inputs()
    return live.normalize(tv, rr, now, SAVED_BOX), _js_normalize([[tv, rr, now, SAVED_BOX]])[0]


def test_python_and_worker_agree(outputs):
    py, js = outputs
    assert len(py["vehicles"]) > 40
    assert json.dumps(py, sort_keys=True) == json.dumps(js, sort_keys=True)


def test_stale_and_off_map_vehicles_are_dropped(outputs):
    py, _ = outputs
    ids = {v[2] for v in py["vehicles"]}
    assert "STALE" not in ids and "FAR" not in ids
    assert "NOLATE" in ids
    nolate = next(v for v in py["vehicles"] if v[2] == "NOLATE")
    assert nolate[6] is None  # 999 means SEPTA has no estimate


def test_record_shape(outputs):
    py, _ = outputs
    tv, rr, now = _inputs()
    assert py["fetched"] == now and set(py) == {"fetched", "vehicles"}  # SEPTA's reports carry no "made_up"
    sources = {v[0] for v in py["vehicles"]}
    assert sources == {"tv", "rr"}
    for v in py["vehicles"]:
        assert len(v) == 10
        lon, lat = v[3], v[4]
        assert SAVED_BOX[0] <= lon <= SAVED_BOX[2] and SAVED_BOX[1] <= lat <= SAVED_BOX[3]
    # Regional Rail: line names, no heading
    rail = [v for v in py["vehicles"] if v[0] == "rr"]
    assert rail and all(v[5] is None for v in rail)


def test_trainview_placeholder_position_is_dropped(outputs):
    # TrainView reports trains it can't locate at one fixed point in Suburban Station
    # (39.9538889, -75.1677778), even when their current stop is miles away (7 of 24
    # trains in the fixture, e.g. 1715P at Holmesburg Jct). Observed, not documented.
    fixture = json.loads((FIX / "trainview.json").read_text())
    assert sum((t["lat"], t["lon"]) == ("39.9538889", "-75.1677778") for t in fixture) == 7
    for out in outputs:
        rr = [v for v in out["vehicles"] if v[0] == "rr"]
        assert rr and not any(round(v[3], 5) == -75.16778 and round(v[4], 5) == 39.95389 for v in rr)


# --- the map's box ---------------------------------------------------------------------------------------

def _cut(tiles, version, box):
    (tiles / version).mkdir(parents=True)
    (tiles / version / "map.json").write_text(json.dumps({"version": version, "fit": {"bounds_wgs84": box}}))


def test_box_is_read_from_map_json(tmp_path):
    media = [-75.4036, 39.9093, -75.374, 39.9323]
    tiles = tmp_path / "tiles"
    with pytest.raises(ValueError, match="no map.json for any cut"):
        live.map_box(None, tiles)
    _cut(tiles, "t1", media)
    _cut(tiles, "t2", media)
    (tiles / "half-built").mkdir()  # a folder without map.json is not a cut
    assert live.map_box(None, tiles) == media          # the box every cut shares
    assert live.map_box("t2", tiles) == media
    with pytest.raises(ValueError, match="no map.json for v18"):
        live.map_box("v18", tiles)
    # Cuts of another lattice in the same folder: no box is guessed
    _cut(tiles, "other", [-75.5, 39.8, -75.3, 40.0])
    with pytest.raises(ValueError, match="name one with --version"):
        live.map_box(None, tiles)
    assert live.map_box("other", tiles) == [-75.5, 39.8, -75.3, 40.0]
    _cut(tiles, "upside", [-75.3, 39.9, -75.4, 40.0])
    with pytest.raises(ValueError, match="not west, south, east, north"):
        live.map_box("upside", tiles)


def test_no_box_of_another_city_is_built_in():
    # The original feed carried Philadelphia's box as a constant; normalize() now has to be given one
    assert not hasattr(live, "BOUNDS")
    tv, rr, now = _inputs()
    with pytest.raises(TypeError):
        live.normalize(tv, rr, now)
    assert "-74.94781362117637" not in (REPO_ROOT / "scripts" / "38_live_feed.py").read_text() + WORKER.read_text()


def test_worker_box_is_the_maps():
    # A Worker cannot read map.json, so its box is written out: it must be the one the cuts on disk share
    if not any(live.TILES.glob("*/map.json")):
        pytest.skip("no cut of the map on this machine")
    assert live.map_box() == _worker_box()


def test_edited_copies_are_kept_by_the_maps_box_and_the_saved_answers_are_not():
    box = _worker_box()
    tv, rr, now = _inputs()
    assert live.normalize(tv, rr, now, box) == {"fetched": now, "vehicles": []}  # an empty town is a good file
    tv, rr, now = _inputs(edited=True)
    assert "EDITED COPIES" in tv["about"]
    py = live.normalize(tv, rr, now, box)
    assert [v[:3] for v in py["vehicles"]] == [["rr", "Media/Wawa", "3534"], ["rr", "Media/Wawa", "5325"],
                                               ["tv", "D1", "109"], ["tv", "D1", "118"]]
    by_id = {v[2]: v for v in py["vehicles"]}
    # [source, route, id, lon, lat, heading, late, destination, report time, cars]
    assert by_id["118"] == ["tv", "D1", "118", -75.387883, 39.917691, 214, -1, "Media", 1794680490, None]
    assert by_id["109"][5:8] == [15, 4, "69th St Transit Center"]
    assert by_id["3534"] == ["rr", "Media/Wawa", "3534", -75.394473, 39.914168, None, 0, "Doylestown", now, 4]
    assert by_id["5325"][6:] == [7, "Wawa", now, 2]
    # The Worker, left to its own box, gives the same file
    assert json.dumps(_js_normalize([[tv, rr, now]])[0], sort_keys=True) == json.dumps(py, sort_keys=True)


# --- the script's switches (nobody is asked: a stand-in session records the requests) ---------------------

class _Session:
    def __init__(self):
        self.asked = []

    def get(self, url, **kw):
        self.asked.append(url)
        if url == live.WEATHER_URL:
            body = {"properties": {"timestamp": "2026-11-26T03:00:00+00:00", "textDescription": "Light Snow",
                                   "presentWeather": [{"rawString": "-SN"}], "temperature": {"value": -1.0},
                                   "icon": "https://api.weather.gov/icons/land/night/snow?size=medium"}}
        else:
            # SEPTA's whole answer as saved (every record of it outside Media's box) and, among it, the
            # edited copies inside the box
            tv, rr, _ = _inputs()
            in_tv, in_rr, _ = _inputs(edited=True)
            tv["routes"] += in_tv["routes"]
            for group in tv["routes"]:
                for v in group.get("D1", []):
                    v["timestamp"] = int(time.time()) - 12  # reported just now: the saved times are days old
            body = tv if url == live.TRANSITVIEW else rr + in_rr

        class Reply:
            def json(self):
                return body
        return Reply()


@pytest.fixture
def desk(tmp_path, monkeypatch):
    """The script with a stand-in session, its two files under tmp_path and one cut of the map."""
    session = _Session()
    monkeypatch.setattr(live, "session", session)
    monkeypatch.setattr(live, "OUT", tmp_path / "live" / "vehicles.json")
    monkeypatch.setattr(live, "WEATHER_OUT", tmp_path / "live" / "weather.json")
    monkeypatch.setattr(live, "TILES", tmp_path / "tiles")
    _cut(tmp_path / "tiles", "t9", _worker_box())
    return session, tmp_path


def test_once_asks_three_addresses_and_writes_both_files(desk, capsys):
    session, tmp = desk
    live.main(["--once"])
    assert session.asked == [live.WEATHER_URL, live.TRANSITVIEW, live.TRAINVIEW]
    vehicles = json.loads((tmp / "live" / "vehicles.json").read_text())
    # Of the 76 records asked for, the four inside the map's box: the two real D1 cars of the saved answer
    # (same numbers, 4 km east of the map) are not among them
    assert [v[2] for v in vehicles["vehicles"]] == ["3534", "5325", "109", "118"]
    assert [v[3] for v in vehicles["vehicles"]] == [-75.394473, -75.393043, -75.382784, -75.387883]
    weather = json.loads((tmp / "live" / "weather.json").read_text())
    assert (weather["station"], weather["kind"], weather["intensity"], weather["night"]) == ("KPHL", "snow", "light", True)
    # It says whom it is about to ask before it asks
    said = capsys.readouterr().out
    assert said.startswith("asking SEPTA every 15 s") and "the weather service every 300 s (station KPHL), once" in said


def test_no_weather_leaves_the_weather_service_alone(desk):
    session, tmp = desk
    live.main(["--once", "--no-weather"])
    assert session.asked == [live.TRANSITVIEW, live.TRAINVIEW]
    assert (tmp / "live" / "vehicles.json").exists() and not (tmp / "live" / "weather.json").exists()


def test_no_transit_leaves_septa_alone_and_needs_no_map(desk, monkeypatch):
    session, tmp = desk
    monkeypatch.setattr(live, "map_box", lambda *a, **k: pytest.fail("weather alone needs no map"))
    live.main(["--once", "--no-transit"])
    assert session.asked == [live.WEATHER_URL]
    assert (tmp / "live" / "weather.json").exists() and not (tmp / "live" / "vehicles.json").exists()


def test_both_switches_or_no_map_ask_nobody(desk, tmp_path):
    session, tmp = desk
    with pytest.raises(SystemExit):
        live.main(["--once", "--no-weather", "--no-transit"])
    with pytest.raises(SystemExit, match="no map.json for v18"):
        live.main(["--once", "--version", "v18"])
    assert session.asked == [] and not (tmp / "live").exists()


def test_a_failing_half_does_not_stop_the_other(desk, monkeypatch, capsys):
    session, tmp = desk
    monkeypatch.setattr(live, "poll_weather", lambda: (_ for _ in ()).throw(RuntimeError("no answer")))
    live.main(["--once"])
    assert (tmp / "live" / "vehicles.json").exists()
    assert "weather failed: no answer" in capsys.readouterr().out


# --- scripts/38b_live_replay.py: made-up vehicles on the built shapes ------------------------------------

D1_LINE = [(6187, 1024), (5568, 1448), (4449, 2202), (2888, 3250)]   # px, as 35_build_transit.py builds them
SHORT_TURN = [(5755, 1306), (5946, 1188), (6187, 1024)]


def _routes(folder):
    """A folder of route files like output/media/transit/<release>/, on the viewer tests' map."""
    shapes = {"D1": [SHORT_TURN, D1_LINE, D1_LINE[::-1]],
              "110": [[(6995, 1024), (5000, 2600), (2048, 4835)], [(2048, 4835), (5000, 2600), (6995, 1024)]],
              "MED": [[(6124, 4096), (4116, 4031), (2662, 5120)], [(2662, 5120), (4116, 4031), (6124, 4096)]]}
    (folder / "routes").mkdir(parents=True)
    for rid, lines in shapes.items():
        body = {"route": rid, "shapes": [{"id": str(i), "pts": [v for p in line for v in p], "tunnels": []}
                                         for i, line in enumerate(lines)]}
        (folder / "routes" / f"{rid}.json").write_text(json.dumps(body))
    (folder / "routes.json").write_text(json.dumps({"map_version": "t9"}))
    return folder


@pytest.fixture
def tracks(tmp_path):
    fit = vs.cubic_fit()
    folder = _routes(tmp_path / "transit")
    return fit, [replay.track(route, west, fit, folder) for _, _, route, west, *_ in replay.CAST]


def _px(fit, v):
    from pixelmedia.viewer_geo import lonlat_to_px
    x, y = lonlat_to_px(fit, v[3], v[4])
    return float(x), float(y)


def test_replay_writes_the_feeds_own_format_and_says_it_is_made_up(tracks):
    fit, t = tracks
    out = replay.vehicles(t, 1795660000.4)
    assert out["fetched"] == 1795660000 and out["made_up"] is True and set(out) == {"fetched", "made_up", "vehicles"}
    json.dumps(out)
    assert out["vehicles"] == sorted(out["vehicles"], key=lambda v: v[0] + v[2])
    for v in out["vehicles"]:
        assert len(v) == 10 and v[2].startswith("MADEUP-") and v[8] == out["fetched"]
        assert (v[0], v[1], v[9]) in {("tv", "D1", None), ("tv", "110", None), ("rr", "Media/Wawa", 4)}
        # TransitView has a compass heading, TrainView has none; positions are rounded as SEPTA's are
        assert (v[5] is None) if v[0] == "rr" else (isinstance(v[5], int) and 0 <= v[5] < 360)
        assert v[3] == round(v[3], 6) and v[4] == round(v[4], 6)
    # The same routes and line names the real feed uses, so the viewer treats them alike
    assert {(c[0], c[1]) for c in replay.CAST} == {("tv", "D1"), ("tv", "110"), ("rr", "Media/Wawa")}
    assert sum(c[2] == "D1" for c in replay.CAST) == 2


def test_replay_vehicles_ride_their_shapes_one_trolley_each_way(tracks):
    from shapely.geometry import LineString, Point

    fit, t = tracks
    lines = {"D1": LineString(D1_LINE), "110": LineString([(6995, 1024), (5000, 2600), (2048, 4835)]),
             "Media/Wawa": LineString([(6124, 4096), (4116, 4031), (2662, 5120)])}
    seen, moved = set(), {}
    for now in range(1795660000, 1795660000 + 900, 5):
        for v in replay.vehicles(t, now)["vehicles"]:
            x, y = _px(fit, v)
            assert lines[v[1]].distance(Point(x, y)) < 1.0, (v[2], now)   # the long shape, not the short turn
            seen.add(v[2])
            moved.setdefault(v[2], []).append((now, lines[v[1]].project(Point(x, y))))
    assert seen == {"MADEUP-1", "MADEUP-2", "MADEUP-3", "MADEUP-4"}

    def runs_forward(vid):
        steps = [(b[1] - a[1]) for a, b in zip(moved[vid], moved[vid][1:]) if b[0] - a[0] == 5]
        return np.sign(np.median(steps))

    # D1_LINE is drawn east to west: the trolley to Media rides it that way and the one to 69th Street
    # comes back, whichever of the two shapes the file lists first
    assert runs_forward("MADEUP-1") == 1 and runs_forward("MADEUP-2") == -1
    dest = {c[4]: c[5] for c in replay.CAST}
    assert dest["MADEUP-1"] == "Media" and dest["MADEUP-2"] == "69th St Transit Center"
    assert runs_forward("MADEUP-3") == -1 and runs_forward("MADEUP-4") == 1   # the bus east, the train west to Wawa
    # At the end of its shape a vehicle is out of the file for longer than the viewer's 15 s between looks
    assert replay.GAP_S > 15
    times = [now for now, _ in moved["MADEUP-4"]]
    assert max(b - a for a, b in zip(times, times[1:])) >= replay.GAP_S


def test_replay_once_writes_one_file_where_it_is_told(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(replay, "ROUTES", _routes(tmp_path / "transit"))
    monkeypatch.setattr(replay.tr, "read_map", lambda version: {"t9": {"fit": vs.cubic_fit()}}[version])
    out = tmp_path / "site" / "output" / "live" / "vehicles.json"
    replay.main(["--once", "--out", str(out)])
    data = json.loads(out.read_text())
    assert data["made_up"] is True and abs(data["fetched"] - time.time()) < 5
    assert [p.name for p in out.parent.iterdir()] == ["vehicles.json"]  # no half-written file left beside it
    assert "nobody is asked" in capsys.readouterr().out


def test_replay_keeps_writing_until_it_is_stopped(tmp_path, monkeypatch):
    monkeypatch.setattr(replay, "ROUTES", _routes(tmp_path / "transit"))
    monkeypatch.setattr(replay.tr, "read_map", lambda version: {"fit": vs.cubic_fit()})
    out = tmp_path / "vehicles.json"
    seen = []

    def pause(seconds):  # stands in for the second between two files; the third time, Ctrl-C
        seen.append(json.loads(out.read_text())["made_up"])
        if len(seen) == 3:
            raise KeyboardInterrupt

    monkeypatch.setattr(replay.time, "sleep", pause)
    replay.main(["--out", str(out)])  # ends quietly, and the last file stays
    assert seen == [True, True, True] and json.loads(out.read_text())["made_up"] is True


def test_replay_without_route_files_says_what_to_run(tmp_path, monkeypatch):
    monkeypatch.setattr(replay, "ROUTES", tmp_path / "nothing-built")
    with pytest.raises(SystemExit, match="35_build_transit.py builds them"):
        replay.main(["--once", "--out", str(tmp_path / "vehicles.json")])
    assert not (tmp_path / "vehicles.json").exists()


def test_replay_asks_nobody():
    # It reads the built files and writes one: no session, no address
    src = (REPO_ROOT / "scripts" / "38b_live_replay.py").read_text()
    assert "http" not in src and "session" not in src and "requests" not in src
    assert tr.px_to_lonlat is replay.tr.px_to_lonlat
