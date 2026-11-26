"""Download helpers for ArcGIS, Carto and Overpass services, and for bulk files.

Every download is recorded in data/raw/MANIFEST.json with its exact query URL
and fetch time, so anyone can re-fetch the same data or see how stale it is.
Raw files are written once and never edited; later steps write to
data/processed/.

Three rules:

- Polite: one shared session with a generic User-Agent; network errors, 408,
  429 and 5xx are retried with exponential backoff (and the server's
  Retry-After); any other 4xx is the server saying "no" and is raised at
  once, not asked again.
- Private: an ArcGIS or Carto result with an owner, sale, tax, mailing or
  occupant field is never written (pixelmedia.privacy). Overpass replies are
  OpenStreetMap's public tags; fetch_overpass leaves out the contact and
  address tags when asked (strip_contact), and the fetch scripts of Media's
  plan ask (01, 04g, 04h, 04i, 04j). A reply fetched before they did is on
  disk as received: raw files are never rewritten.
- One coordinate frame: files hold lon/lat in the working frame
  (pixelmedia.datum). ArcGIS layers kept in a NAD83 projection are requested
  in that projection (`out_sr`) and unprojected locally, because the servers'
  own "outSR=4326" moves them by a metre.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import time
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from urllib.parse import urlencode

import requests

from . import datum, privacy
from .projection import REPO_ROOT

RAW = REPO_ROOT / "data" / "raw"
MANIFEST = RAW / "MANIFEST.json"

# Sent with every download. The default names no person or project; set
# PM_USER_AGENT to add a contact (some public services ask for one).
USER_AGENT = os.environ.get("PM_USER_AGENT", "isometric-map-build/0.1 (python-requests)")

session = requests.Session()
session.headers["User-Agent"] = USER_AGENT

# A server's Retry-After is honoured up to this many seconds
RETRY_AFTER_MAX_S = 60.0
# No query in this project needs anywhere near this many pages; a server that
# keeps answering "there is more" must not keep the loop alive
MAX_PAGES = 5000


def record(key: str, entry: dict) -> None:
    """Add one entry to the manifest. The read-modify-write is done under an
    exclusive lock, so fetch scripts running at the same time don't drop each
    other's entries."""
    entry = {**entry, "fetched_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    with open(MANIFEST.with_suffix(".lock"), "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        manifest = json.loads(MANIFEST.read_text()) if MANIFEST.exists() else {}
        manifest[key] = entry
        tmp = MANIFEST.with_suffix(".json.part")
        tmp.write_text(json.dumps(manifest, indent=2) + "\n")
        tmp.replace(MANIFEST)


def _retry_after(response) -> float | None:
    """Seconds the server asked us to wait (Retry-After: a number of seconds
    or an HTTP date), capped at RETRY_AFTER_MAX_S. None without the header."""
    value = response.headers.get("Retry-After")
    if not value:
        return None
    try:
        seconds = float(value)
    except ValueError:
        try:
            when = parsedate_to_datetime(value)
        except (TypeError, ValueError):
            return None
        if when.tzinfo is None:
            when = when.replace(tzinfo=timezone.utc)
        seconds = (when - datetime.now(timezone.utc)).total_seconds()
    return min(max(seconds, 0.0), RETRY_AFTER_MAX_S)


def get_with_retry(url: str, params=None, tries: int = 6, timeout: int = 60, post: bool = False,
                   stream: bool = False, headers: dict | None = None):
    """GET (or POST, for long polygon queries that would overflow a URL) and
    return the response once the server answers below 400 (200; 206 for a
    Range request).

    Network errors, 408, 429 and 5xx are retried with exponential backoff
    (1, 2, 4... s), or after the server's Retry-After if it sends one (up to
    60 s). Six tries wait ~30 s in all: the USGS NHD server answers 504 for
    minutes at a time when busy (Oct. 22), which four tries (~7 s) didn't
    ride out. After the last try the error is raised.

    Any other 4xx raises requests.HTTPError at once: a 404 or 400 will not
    change by asking again. (It used to be retried five times: a missing
    imagery tile cost six requests and half a minute.)

    `stream=True` returns the response with its body unread
    (iter_content); `headers` are added to the session's for this request."""
    tries = max(1, int(tries))
    for attempt in range(tries):
        final = attempt == tries - 1
        wait = 2**attempt
        try:
            if post:
                r = session.post(url, data=params, timeout=timeout, stream=stream, headers=headers)
            else:
                r = session.get(url, params=params, timeout=timeout, stream=stream, headers=headers)
        except requests.RequestException:
            if final:
                raise
        else:
            if r.status_code < 400:
                return r
            retryable = r.status_code in (408, 429) or r.status_code >= 500
            asked = _retry_after(r)
            if stream:
                r.close()
            if final or not retryable:
                r.raise_for_status()
                # a status raise_for_status has no class for (>= 600)
                raise requests.HTTPError(f"{r.status_code} Error for url: {r.url}", response=r)
            if asked is not None:
                wait = asked
        time.sleep(wait)
    raise AssertionError("unreachable: the final try returns or raises")


def _content_range(value):
    """(start, total) from "bytes 100-999/1000" or "bytes */1000"; either is
    None when the header does not say."""
    try:
        unit, _, spec = (value or "").strip().partition(" ")
        if unit.lower() != "bytes":
            return None, None
        span, _, total = spec.partition("/")
        start = int(span.split("-")[0]) if span.strip() != "*" else None
        return start, (int(total) if total.strip() not in ("", "*") else None)
    except ValueError:
        return None, None


def download(url: str, dest, *, tries: int = 5, chunk: int = 8 << 20, expect_content_type=None) -> bool:
    """Download one big file (a LAZ tile, an imagery zip) to `dest`.

    Returns False without any request when `dest` exists (raw files are
    immutable), True once the file is complete. The body is streamed in
    `chunk`-byte pieces to `dest` + ".part" and renamed when complete, so an
    interrupted run never leaves a truncated file under the final name. A
    ".part" left by an earlier run is resumed with a Range request when the
    server answers 206; when it answers 200 (no range support) the file is
    started again. A connection that drops mid-body is retried the same way,
    up to `tries` times; HTTP errors follow get_with_retry (4xx: raised at
    once).

    `expect_content_type`: a prefix or several ("application/zip",
    ("image/", "application/octet-stream")); a response of another type
    raises RuntimeError before anything is written, so an HTML error page
    sent with HTTP 200 is never saved as data.

    A ".part" is trusted to be the start of the same remote file; the caller
    records the finished file in the manifest (url, bytes, sha256_file)."""
    dest = Path(dest)
    if dest.exists():
        return False
    part = dest.with_name(dest.name + ".part")
    dest.parent.mkdir(parents=True, exist_ok=True)
    expected = (expect_content_type,) if isinstance(expect_content_type, str) else tuple(expect_content_type or ())
    tries = max(1, int(tries))
    problem = "no attempt made"
    for attempt in range(tries):
        if attempt:
            time.sleep(2 ** (attempt - 1))
        have = part.stat().st_size if part.exists() else 0
        # identity: the bytes on disk are the file's own, so Range offsets
        # and Content-Length mean what they say
        headers = {"Accept-Encoding": "identity"}
        if have:
            headers["Range"] = f"bytes={have}-"
        try:
            r = get_with_retry(url, tries=tries, stream=True, headers=headers)
        except requests.HTTPError as exc:
            if have and exc.response is not None and exc.response.status_code == 416:
                # "Nothing after byte <have>": the .part is already the whole
                # file (a run stopped between the last byte and the rename),
                # or it is longer than the file and cannot be trusted
                _, total = _content_range(exc.response.headers.get("Content-Range"))
                if total == have:
                    part.replace(dest)
                    return True
                part.unlink()
                problem = f"partial file of {have} bytes did not match the server's ({total}); restarted"
                continue
            raise
        try:
            ctype = r.headers.get("Content-Type", "")
            if expected and not ctype.lower().startswith(tuple(e.lower() for e in expected)):
                raise RuntimeError(f"{url}: expected content type {expect_content_type!r}, got {ctype!r}")
            start, total = _content_range(r.headers.get("Content-Range"))
            if r.status_code == 206 and have:
                if start != have:
                    # Not the range that was asked for: cannot be appended
                    part.unlink()
                    problem = f"server answered a range starting at {start}, not {have}; restarted"
                    continue
            else:
                # 200: the whole file (no .part yet, or the server ignores Range)
                have = 0
                total = int(r.headers["Content-Length"]) if r.headers.get("Content-Length", "").isdigit() else None
            if r.headers.get("Content-Encoding", "identity").lower() not in ("", "identity"):
                total = None  # lengths refer to the encoded stream
            try:
                with open(part, "ab" if have else "wb") as f:
                    for block in r.iter_content(chunk):
                        f.write(block)
            except requests.RequestException as exc:
                problem = f"connection lost: {exc}"
                continue
        finally:
            r.close()
        size = part.stat().st_size
        if total is not None and size != total:
            problem = f"got {size} of {total} bytes"
            if size > total:
                part.unlink()
            continue
        part.replace(dest)
        return True
    raise RuntimeError(f"{url}: download failed after {tries} attempts ({problem})")


def sha256_file(path) -> str:
    """SHA-256 of a file as lowercase hex, read in 1 MB pieces."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def ground_sha256(ground) -> str:
    """SHA-256 of a ground shape, for a derived file to say what it was cut
    to and for whoever reads the file to compare: the shape's kind, its
    rings in order and every point to six decimals (a decimetre, when the
    shape is in lon/lat as projection.render_ground_polygon gives it).
    scripts/01b_merge_footprints.py records this checksum of the ground its
    footprints were kept on; the runner compares it with the ground of
    today's frames (region_runner._merge_done).

    The same shape computed twice gives the same checksum; noise far under
    the sixth decimal does too. A ring that starts at another point is
    another checksum: the shapes compared here are computed, not drawn."""
    import shapely

    def ring(coords):
        return ",".join(f"{round(x, 6) + 0.0:.6f} {round(y, 6) + 0.0:.6f}" for x, y, *_ in coords)

    parts = []
    for polygon in shapely.get_parts(ground).tolist():
        rings = [polygon.exterior, *polygon.interiors] if polygon.geom_type == "Polygon" else [polygon]
        parts.append(";".join(ring(r.coords) for r in rings))
    return hashlib.sha256(f"{ground.geom_type}|{'|'.join(parts)}".encode()).hexdigest()


def write_raw(out: Path, text: str) -> None:
    """Write a raw file under a temporary name and rename it: a file that
    exists is skipped forever after, so it must never be a truncated one.

    With already_fetched and record, this is how a script that derives a
    raw file itself (an Overpass reply turned into GeoJSON, water traced
    from the land cover) gets the rule fetch_features follows:

        if sources.already_fetched(out_name, bbox):
            return
        sources.write_raw(sources.RAW / out_name, text)
        sources.record(out_name, {...})
    """
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".part")
    tmp.write_text(text)
    tmp.replace(out)


def already_fetched(out_name: str, bbox_wgs84) -> Path | None:
    """The raw file's path if it is on disk (the caller then skips), else
    None. Raw files are immutable, but a file fetched for a different extent
    (e.g. after a camera change) must not be reused silently: that raises
    SystemExit. `out_name` is the path under data/raw and the manifest key;
    the extent compared is the entry's bbox_wgs84 (an entry without one is
    skipped without the comparison)."""
    out = RAW / out_name
    if not out.exists():
        return None
    manifest = json.loads(MANIFEST.read_text()) if MANIFEST.exists() else {}
    prior = manifest.get(out_name, {}).get("bbox_wgs84")
    if prior is not None and [round(v, 7) for v in prior] != [round(v, 7) for v in bbox_wgs84]:
        raise SystemExit(
            f"{out_name} was fetched for bbox {prior}, not {list(bbox_wgs84)}. "
            "Delete it (and its manifest entry will be replaced) to re-fetch."
        )
    print(f"{out_name} already downloaded; raw files are immutable, skipping")
    return out


def query_json(url: str, params: dict, service: str, post: bool = False) -> dict:
    """An ArcGIS query's JSON body, retried when it is an error. ArcGIS
    sometimes reports a transient failure as HTTP 200 with an "error" body
    ("Unable to perform query"), which get_with_retry can't see; the count
    query hit one twice on Oct. 23 and crashed with KeyError: 'count'."""
    for attempt in range(4):
        body = get_with_retry(url, params, post=post).json()
        if "error" not in body:
            return body
        time.sleep(2**attempt)
    raise RuntimeError(f"{service}: {body['error']}")


def _property(feature: dict, name: str):
    """A feature property by name, ignoring case (servers disagree on
    OBJECTID / objectid). None if absent."""
    props = feature.get("properties") or {}
    if name in props:
        return props[name]
    low = name.lower()
    return next((v for k, v in props.items() if k.lower() == low), None)


def _crs_of_sr(out_sr) -> str:
    """An ArcGIS spatial reference number as a CRS name pyproj knows:
    "EPSG:6565", or "ESRI:102729" for one of Esri's own numbers."""
    from pyproj import CRS
    from pyproj.exceptions import CRSError

    try:
        CRS.from_user_input(f"EPSG:{out_sr}")
        return f"EPSG:{out_sr}"
    except CRSError:
        CRS.from_user_input(f"ESRI:{out_sr}")
        return f"ESRI:{out_sr}"


def _served_sr(page: dict):
    """The spatial reference number a GeoJSON page says it is in (its "crs"
    member, e.g. "EPSG:6565"), or None if it does not say."""
    name = str(((page.get("crs") or {}).get("properties") or {}).get("name") or "")
    digits = name.rsplit(":", 1)[-1]
    return int(digits) if digits.isdigit() else None


def _more_to_come(page: dict) -> bool:
    """Does a page say the server held records back (exceededTransferLimit)?
    f=json puts the flag at the top level, f=geojson under "properties",
    which some servers send as null."""
    return bool(page.get("exceededTransferLimit") or (page.get("properties") or {}).get("exceededTransferLimit"))


def fetch_features(
    service: str,
    layer: int,
    bbox_wgs84,
    out_name: str,
    description: str,
    base_url: str,
    server_type: str = "FeatureServer",
    order_by: str | None = "objectid",
    polygon=None,
    where: str = "1=1",
    *,
    out_fields="*",
    out_sr=4326,
    paging: str = "offset",
    oid_field: str = "objectid",
    page_size: int = 1000,
    count_check: str = "strict",
    clip: bool = False,
    license: str | None = None,
    credit: str | None = None,
) -> Path:
    """Download every feature intersecting the bbox as lon/lat GeoJSON to
    data/raw/<out_name>, and record the query in the manifest.

    The layer queried is <base_url>/<service>/<server_type>/<layer>.
    `base_url` is the server's services folder
    ("https://hydro.nationalmap.gov/arcgis/rest/services") and has no
    default: it used to be the City of Philadelphia's ArcGIS organisation,
    so a fetcher that forgot it queried Philadelphia.

    With `polygon` (a shapely lon/lat polygon), only features intersecting it
    are fetched, which for a large area seen at ~45 degrees halves the
    download. The query is then sent by POST, since the polygon would
    overflow a URL; bbox_wgs84 should be the polygon's bounds. `where`
    filters by attribute (e.g. "class IN (1,9,10)" for expressways and
    ramps); the default keeps every feature.

    The keyword arguments default to the behaviour this function always had:

    out_fields   "*" or the field names to ask for (a comma-separated string
                 or a sequence). Name them for anything property-like. A
                 forbidden name is refused before any request, and every
                 result is checked again (privacy.assert_no_pii) before
                 anything is written.
    out_sr       The spatial reference requested from the server. 4326 takes
                 the server's lon/lat as it is: right for layers held in Web
                 Mercator or WGS84. For a layer held in a NAD83 projection
                 pass that projection (6565 for the DVRPC and county
                 servers): the features come back projected and are
                 unprojected here with datum.to_lonlat (map projection only,
                 no datum operation; rounded to 8 decimals, ~1 mm), so the
                 file is lon/lat in the working frame. Those servers' own
                 outSR=4326 moves data 0.15 m west and 0.90 m north.
    paging       "offset": resultOffset pages until the server stops flagging
                 exceededTransferLimit (ArcGIS caps each response, 2,000
                 records for most layers), ordered by `order_by`.
                 "oid": pages by '<oid_field> > <last one seen>', ordered by
                 `oid_field`, `page_size` records each, until a page comes
                 back empty; for servers without resultOffset support or
                 whose pages come back short. `order_by` is ignored. This
                 only finds everything if the server honours the order: a
                 page that is not the lowest ids left hides the ones it
                 skipped from every later page. So a page whose ids do not
                 ascend is noticed, and the download is refused unless the
                 count query then agrees with it (with count_check="off"
                 there is nothing to agree with: refused at once). That
                 catches a server whose pages are visibly unsorted, not
                 every server that ignores the order: if its rows happen to
                 come in ascending runs, each page looks sorted and the
                 lower ids that follow later are still lost. Only the count
                 can show that, so keep count_check="strict" wherever the
                 server's count can be trusted.
                 "none": one request without resultOffset or orderByFields
                 (the PASDA LiDAR tile index answers "Pagination is not
                 supported." to any resultOffset); a truncated answer raises.
    oid_field    The layer's unique integer id. Used for "oid" paging (and
                 then added to out_fields if it is not among them), and in
                 every mode to detect the same feature arriving twice (pages
                 that overlap because the order was not stable), which
                 raises.
    page_size    resultRecordCount for "oid" paging. The other modes take
                 the server's own page size, as they always did.
    count_check  "strict": a count-only query must equal the number
                 downloaded, else RuntimeError. "warn": print the two numbers
                 and record both. "off": no count query. gis.delcopa.gov and
                 arcgis.dvrpc.org over-report counts for envelope queries
                 (they test a projected envelope), so use "warn" there.
                 After an out-of-order page in "oid" paging a difference is
                 an error in every mode: it can no longer be told from
                 features that were skipped.
    clip         Keep only features whose geometry intersects the query
                 polygon (as sent: simplified to ~10 m) or bbox, compared in
                 lon/lat. The same servers return features a little outside
                 the envelope. Both counts are recorded.
    license, credit   Written to the manifest entry when given: the licence
                 name or quoted terms, and the attribution line for the map.
    """
    if paging not in ("offset", "oid", "none"):
        raise ValueError(f"paging must be 'offset', 'oid' or 'none', not {paging!r}")
    if count_check not in ("strict", "warn", "off"):
        raise ValueError(f"count_check must be 'strict', 'warn' or 'off', not {count_check!r}")
    if not str(out_sr).strip().isdigit():
        raise ValueError(f"out_sr must be a spatial reference number such as 4326 or 6565, not {out_sr!r}")
    unproject = int(out_sr) != 4326
    fields = out_fields if isinstance(out_fields, str) else ",".join(out_fields)
    names = [n.strip() for n in fields.split(",") if n.strip()]
    if fields.strip() != "*":
        bad = privacy.forbidden(names)
        if bad:
            raise ValueError(f"{service}: out_fields asks for forbidden fields: {bad}")
        if paging == "oid" and oid_field.lower() not in [n.lower() for n in names]:
            fields = ",".join([*names, oid_field])  # the paging key has to come back with each feature

    out = RAW / out_name
    if already_fetched(out_name, bbox_wgs84):
        return out

    url = f"{base_url}/{service}/{server_type}/{layer}/query"
    base = {
        "where": where,
        "geometry": ",".join(str(v) for v in bbox_wgs84),
        "geometryType": "esriGeometryEnvelope",
        "inSR": 4326,
        "spatialRel": "esriSpatialRelIntersects",
        "outFields": fields,
        "outSR": out_sr,
        "f": "geojson",
    }
    region = None
    if polygon is not None:
        # ~10 m tolerance keeps the query small without losing coverage (the
        # polygon already has a 50 m margin)
        simple = polygon.simplify(0.0001)
        rings = [list(map(list, simple.exterior.coords))] + [list(map(list, r.coords)) for r in simple.interiors]
        base["geometry"] = json.dumps({"rings": rings, "spatialReference": {"wkid": 4326}})
        base["geometryType"] = "esriGeometryPolygon"
        region = simple
    if paging == "oid":
        base["orderByFields"] = oid_field
        base["resultRecordCount"] = page_size
    elif paging == "offset" and order_by:
        base["orderByFields"] = order_by
    post = polygon is not None

    features, seen, served, requests_made = [], set(), set(), 0
    disordered = None  # "oid" paging: where the first page that was not in ascending id order broke the order

    def take(page) -> list:
        """Add a page's features; refuse one that has already arrived."""
        batch = page.get("features", [])
        sr = _served_sr(page)
        if sr is not None:
            served.add(sr)
        for f in batch:
            key = f.get("id")
            if key is None:
                key = _property(f, oid_field)
            if key is not None:
                if key in seen:
                    raise RuntimeError(f"{service}: feature {key} was returned twice (pages overlap); nothing written")
                seen.add(key)
        features.extend(batch)
        return batch

    if paging == "offset":
        offset = 0
        while True:
            page = query_json(url, {**base, "resultOffset": offset}, service, post=post)
            requests_made += 1
            batch = take(page)
            offset += len(batch)
            if not batch or not _more_to_come(page):
                break
            if requests_made >= MAX_PAGES:
                raise RuntimeError(f"{service}: still more after {MAX_PAGES} pages; giving up")
    elif paging == "oid":
        last = -1
        while True:
            page = query_json(url, {**base, "where": f"({where}) AND {oid_field} > {last}"}, service, post=post)
            requests_made += 1
            batch = take(page)
            if not batch:
                break
            ids = [_property(f, oid_field) for f in batch]
            ids = [f.get("id") if i is None else i for i, f in zip(ids, batch)]
            if any(not isinstance(i, int) or isinstance(i, bool) for i in ids):
                raise RuntimeError(f"{service}: paging='oid' needs an integer {oid_field!r} on every feature")
            if max(ids) <= last:
                raise RuntimeError(f"{service}: page did not advance past {oid_field} {last}")
            if disordered is None:
                # The next page asks for ids above this page's highest. That
                # misses nothing only if the page is the lowest ids left,
                # which a server that ignores orderByFields does not send
                step = next(((a, b) for a, b in zip(ids, ids[1:]) if b <= a), None)
                if step is not None:
                    disordered = f"page {requests_made}: {oid_field} {step[1]} after {step[0]}"
                    if count_check == "off":
                        raise RuntimeError(
                            f"{service}: {disordered}. The server is not ordering by {oid_field}, so paging by it "
                            "can skip features, and with count_check='off' there is no count to check the "
                            "download against; nothing written")
            last = max(ids)
            if requests_made >= MAX_PAGES:
                raise RuntimeError(f"{service}: still more after {MAX_PAGES} pages; giving up")
    else:
        page = query_json(url, base, service, post=post)
        requests_made += 1
        take(page)
        if _more_to_come(page):
            raise RuntimeError(
                f"{service}: the server returned only the first {len(features)} features "
                "(exceededTransferLimit) and paging is 'none'; narrow the query or page it"
            )

    privacy.assert_no_pii(features)
    downloaded = len(features)

    server_count = None
    if count_check != "off":
        # resultRecordCount belongs to the paging, not to the question "how many are there"
        counting = {k: v for k, v in base.items() if k != "resultRecordCount"}
        counting.update({"returnCountOnly": "true", "f": "json"})
        server_count = query_json(url, counting, service, post=post)["count"]
        if server_count != downloaded:
            if disordered is not None:
                # "warn" is for servers whose count runs a little high. Here
                # the difference may just as well be features the paging
                # skipped, and a file written short is skipped ever after
                raise RuntimeError(
                    f"{service}: server reports {server_count} features, downloaded {downloaded}, and the pages "
                    f"did not come in {oid_field} order ({disordered}), so paging by {oid_field} may have "
                    "skipped features; nothing written")
            if count_check == "strict":
                raise RuntimeError(f"{service}: server reports {server_count} features, downloaded {downloaded}")
            print(f"{out_name}: warning: server reports {server_count} features, downloaded {downloaded}")
        elif disordered is not None:
            print(f"{out_name}: warning: pages did not come in {oid_field} order ({disordered}); "
                  f"the server's count agrees with the {downloaded} downloaded")

    conversion = None
    if unproject:
        if served and served != {int(out_sr)}:
            raise RuntimeError(f"{service}: asked for outSR={out_sr}, the server answered in {sorted(served)}")
        from pyproj import CRS

        crs = _crs_of_sr(out_sr)
        features = [{**f, "geometry": datum.unproject_geometry(f.get("geometry"), crs)} for f in features]
        _check_lands_near(features, bbox_wgs84, service, out_sr)
        geographic = datum.geographic_crs(crs)
        conversion = (
            f"requested with outSR={out_sr} ({CRS.from_user_input(crs).name}) and unprojected locally to "
            f"longitude/latitude of {geographic.name} (EPSG:{geographic.to_epsg()}) with "
            f"pixelmedia.datum.to_lonlat: map projection only, no datum transformation; "
            f"rounded to {datum.DECIMALS} decimals"
        )

    if clip:
        features = _intersecting(features, region, bbox_wgs84)

    write_raw(out, json.dumps({"type": "FeatureCollection", "features": features}))
    entry = {
        "description": description,
        "query_url": f"{url}?{urlencode({k: v for k, v in base.items() if k != 'geometry'})}",
        "query_geometry": base["geometry"] if polygon is not None else None,
        "bbox_wgs84": list(bbox_wgs84),
        "feature_count": len(features),
    }
    # Everything below is recorded only when it differs from the defaults, so
    # entries of plain fetches read as they always did
    if paging == "oid":
        entry.update({"paging": "oid", "oid_field": oid_field, "page_size": page_size,
                      "paging_where": f"({where}) AND {oid_field} > <last {oid_field} of the previous page>",
                      "requests": requests_made})
        if disordered is not None:
            # Written all the same, because the server's count agreed
            entry["pages_out_of_order"] = disordered
    elif paging == "none":
        entry["paging"] = "none"
    if conversion:
        entry.update({"out_sr": out_sr, "coordinates": conversion})
    if count_check != "strict":
        entry["count_check"] = count_check
    if clip or (server_count is not None and server_count != downloaded):
        entry["downloaded_count"] = downloaded
    if server_count is not None and count_check == "warn":
        entry["server_count"] = server_count
    if clip:
        entry["clip"] = ("kept the features whose geometry intersects the query "
                         + ("polygon" if polygon is not None else "bbox") + " (compared in lon/lat)")
    if license:
        entry["license"] = license
    if credit:
        entry["credit"] = credit
    record(out_name, entry)
    extra = f" (downloaded {downloaded})" if len(features) != downloaded else ""
    print(f"{out_name}: {len(features)} features{extra}")
    return out


def _check_lands_near(features, bbox_wgs84, service, out_sr) -> None:
    """After unprojecting: the features must lie around the query box. If a
    server ignored outSR and sent degrees, or the SR is not what it claims,
    unprojecting gives coordinates hundreds of kilometres away; better to
    stop than to write them."""
    lons, lats = [], []

    def collect(coords):
        if coords and isinstance(coords[0], (int, float)):
            lons.append(coords[0])
            lats.append(coords[1])
        else:
            for c in coords or []:
                collect(c)

    for f in features:
        g = f.get("geometry")
        if g:
            for part in g.get("geometries", [g]):
                collect(part.get("coordinates"))
    if not lons:
        return
    west, south, east, north = bbox_wgs84
    margin = 0.5  # degrees: features may reach far past the box, garbage lands much farther
    apart = (max(lons) < west - margin or min(lons) > east + margin
             or max(lats) < south - margin or min(lats) > north + margin)
    if apart:
        raise RuntimeError(
            f"{service}: after unprojecting from outSR={out_sr} the features span "
            f"lon {min(lons):.4f}..{max(lons):.4f}, lat {min(lats):.4f}..{max(lats):.4f}, "
            f"nowhere near the query bbox {list(bbox_wgs84)}; nothing written"
        )


def _intersecting(features, region, bbox_wgs84) -> list:
    """The features whose geometry intersects `region` (a shapely polygon)
    or, without one, the bbox. Features without geometry are dropped."""
    from shapely import make_valid
    from shapely.geometry import box, shape
    from shapely.prepared import prep

    target = prep(region if region is not None else box(*bbox_wgs84))
    kept = []
    for f in features:
        if not f.get("geometry"):
            continue
        geom = shape(f["geometry"])
        if not geom.is_valid:
            geom = make_valid(geom)
        if target.intersects(geom):
            kept.append(f)
    return kept


def fetch_area_features(cfg: dict, service: str, layer: int, suffix: str, description: str, **kwargs) -> Path:
    """fetch_features for an area config: by polygon for clipped areas
    (only the ground the kept frames see), by bounding box otherwise (the
    original behavior, so existing areas' queries are unchanged). Writes
    data/raw/<area>_<suffix>.geojson; every other fetch_features argument
    (base_url, where, out_fields, out_sr, paging, clip...) passes through."""
    from .projection import is_clipped, render_extent_wgs84, render_ground_polygon

    out_name = f"{cfg['name']}_{suffix}.geojson"
    if is_clipped(cfg):
        poly = render_ground_polygon(cfg)
        return fetch_features(service, layer, list(poly.bounds), out_name, description, polygon=poly, **kwargs)
    return fetch_features(service, layer, render_extent_wgs84(cfg), out_name, description, **kwargs)


def fetch_carto(sql: str, bbox_wgs84, out_name: str, description: str, fmt: str = "GeoJSON",
                page: int = 10000) -> Path:
    """Run a City Carto SQL query (https://phl.carto.com/api/v2/sql) and
    write the result to data/raw/<out_name>, paged with LIMIT/OFFSET (the
    query must ORDER BY a unique key). fmt "GeoJSON" writes a
    FeatureCollection, "json" writes {"rows": [...]}. Like fetch_features:
    immutable once written, recorded in the manifest. Every result is
    checked by privacy.assert_no_pii before anything is written."""
    from .opa import CARTO_SQL

    out = RAW / out_name
    if already_fetched(out_name, bbox_wgs84):
        return out
    items, offset = [], 0
    while True:
        params = {"q": f"{sql} LIMIT {page} OFFSET {offset}"}
        if fmt == "GeoJSON":
            params["format"] = "GeoJSON"
        body = query_json(CARTO_SQL, params, "carto")
        batch = body.get("features", []) if fmt == "GeoJSON" else body.get("rows", [])
        items.extend(batch)
        offset += len(batch)
        if len(batch) < page:
            break
    data = {"type": "FeatureCollection", "features": items} if fmt == "GeoJSON" else {"rows": items}
    privacy.assert_no_pii(data)
    write_raw(out, json.dumps(data))
    record(out_name, {"description": description, "query_url": f"{CARTO_SQL}?{urlencode({'q': sql})}",
                      "bbox_wgs84": list(bbox_wgs84), "feature_count": len(items)})
    print(f"{out_name}: {len(items)} {'features' if fmt == 'GeoJSON' else 'rows'}")
    return out


OVERPASS = "https://overpass-api.de/api/interpreter"


def _overpass_problem(body) -> str | None:
    """Why an Overpass reply must not be kept, or None if it is complete."""
    if not isinstance(body, dict) or "elements" not in body:
        return f"no elements in the response ({str(body)[:200]})"
    # A query that ran out of time or memory still answers HTTP 200 with the
    # elements found so far and a remark such as "runtime error: Query timed
    # out in "query" at line 1 after 180 seconds."
    remark = str(body.get("remark") or "")
    if "error" in remark.lower():
        return f"incomplete result ({remark[:200]})"
    return None


# OpenStreetMap tags that say how to reach a business or a person, where a
# property is, or who owns it: the keys themselves, and every key that
# starts with one of the prefixes ("contact:facebook", "addr:housenumber").
# They are public data, and nothing the map draws needs them.
CONTACT_TAGS = ("phone", "fax", "email", "website", "url", "owner")
CONTACT_TAG_PREFIXES = ("contact:", "addr:")


def is_contact_tag(key) -> bool:
    """Is this OpenStreetMap tag key one of CONTACT_TAGS or under one of
    CONTACT_TAG_PREFIXES? Exact keys only: "operator:website" is not."""
    key = str(key)
    return key in CONTACT_TAGS or key.startswith(CONTACT_TAG_PREFIXES)


def strip_contact_tags(body: dict) -> tuple[dict, dict]:
    """An Overpass reply without its contact and address tags:
    (the reply, {tag key: how many were removed}, keys sorted).

    Only the tags of the elements are touched; ids, geometry, members, every
    other tag and the reply's own members (version, generator, osm3s) stay
    as they are, in their order. `body` itself is not modified: elements
    that lose a tag are copied, the others are the same objects. A reply
    with nothing to remove comes back equal to what went in, with {}."""
    removed: dict[str, int] = {}
    elements = []
    for el in body["elements"]:
        tags = el.get("tags") if isinstance(el, dict) else None
        if isinstance(tags, dict) and any(is_contact_tag(k) for k in tags):
            for k in tags:
                if is_contact_tag(k):
                    removed[k] = removed.get(k, 0) + 1
            el = {**el, "tags": {k: v for k, v in tags.items() if not is_contact_tag(k)}}
        elements.append(el)
    return {**body, "elements": elements}, dict(sorted(removed.items()))


def fetch_overpass(query: str, bbox_wgs84, out_name: str, description: str, *, strip_contact: bool = False) -> Path:
    """Run an OpenStreetMap Overpass query (POST, with this project's
    User-Agent) and write its JSON to data/raw/<out_name>, immutable once
    written (and, like fetch_features, refused if the file on disk was
    fetched for another bbox). The manifest records the ODbL license and the
    credit line the map must show: "© OpenStreetMap contributors".

    The reply is written as received. A reply that is not JSON (the public
    server answers a busy moment with an HTML page), has no elements, or
    carries a runtime-error remark (a timed-out query returns what it had)
    is asked for again, four times in all, and never written: a truncated
    raw file would be skipped as "already downloaded" ever after.

    With `strip_contact` the reply is written without its contact and
    address tags (strip_contact_tags), and the manifest entry says so under
    "tags_removed": which keys and prefixes, and how many tags of each key
    went. It is off by default; the fetch scripts of Media's plan turn it
    on. That is about the next fetch only: a file already on disk is
    skipped before anything is stripped, so the replies stored with those
    tags stay as they are (the footprint file records the checksum of one
    of them, and a rewritten reply would give it another)."""
    out = RAW / out_name
    if already_fetched(out_name, bbox_wgs84):
        return out
    body, problem = None, None
    for attempt in range(4):
        try:
            body = get_with_retry(OVERPASS, {"data": query}, timeout=180, post=True).json()
        except ValueError:  # not JSON
            body = None
        problem = _overpass_problem(body)
        if problem is None:
            break
        if attempt < 3:
            time.sleep(2**attempt)
    if problem is not None:
        raise RuntimeError(f"Overpass: {problem}")
    entry = {"description": description, "query_url": OVERPASS, "query": query,
             "bbox_wgs84": list(bbox_wgs84), "feature_count": len(body["elements"]),
             "license": "Open Database License (ODbL) 1.0, https://opendatacommons.org/licenses/odbl/",
             "credit": "© OpenStreetMap contributors"}
    if strip_contact:
        body, removed = strip_contact_tags(body)
        entry["tags_removed"] = contact_tags_note(removed)
    write_raw(out, json.dumps(body))
    record(out_name, entry)
    print(f"{out_name}: {len(body['elements'])} elements"
          + (f" ({sum(removed.values())} contact and address tags removed)" if strip_contact else ""))
    return out


def contact_tags_note(removed: dict) -> dict:
    """What a manifest entry records under "tags_removed" for a reply
    written without its contact and address tags: the rule and the count,
    so the file can be told from the reply as OpenStreetMap sent it."""
    return {"keys": list(CONTACT_TAGS), "prefixes": list(CONTACT_TAG_PREFIXES),
            "count": sum(removed.values()), "by_key": dict(removed)}
