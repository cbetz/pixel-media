"""The live feed on this machine: SEPTA's vehicles and the weather, written
where the local viewer reads them. Nothing is published; while this script
runs, this machine asks, and nobody else.

Every 15 s it asks SEPTA's TransitViewAll and TrainView feeds, keeps the
vehicles inside the map's lon/lat box and writes output/live/vehicles.json.
The box is map.json's ("fit", "bounds_wgs84"), read when the script starts:
the cut named with --version, or the box every cut on disk shares. Start the
local server too (.venv/bin/python -m http.server 8000 --bind 127.0.0.1) and
open http://127.0.0.1:8000/viewer/

Every 5 minutes it also writes output/live/weather.json from the National
Weather Service's latest observation at Philadelphia International Airport
(station KPHL: the reading is the airport's, not the town's).

The two halves are separate: --no-weather leaves the weather service alone,
--no-transit leaves SEPTA alone. One round (--once) is two requests to SEPTA
and one to the weather service.

normalize() must give exactly what worker/septa-live.js normalize() gives
(the original project's published feed; nothing is deployed for this map);
tests/test_live_feed.py checks both against saved SEPTA responses.
weather_kind() and weather_record() match the Worker's too
(tests/test_weather.py).

Usage: .venv/bin/python scripts/38_live_feed.py [--once] [--no-weather | --no-transit]
                                                [--version CUT] [--save-fixture DIR]
"""

import argparse
import json
import math
import re
import time
from datetime import datetime

from pixelmedia.projection import REPO_ROOT
from pixelmedia.sources import session

TRANSITVIEW = "https://www3.septa.org/api/TransitViewAll/index.php"
TRAINVIEW = "https://www3.septa.org/api/TrainView/index.php"
TILES = REPO_ROOT / "output" / "media" / "tiles"
MAX_REPORT_AGE_S = 300
OUT = REPO_ROOT / "output" / "live" / "vehicles.json"
# Weather: NWS observations are public domain (api.weather.gov); KPHL reports
# hourly, plus special reports when the weather changes
STATION = "KPHL"
WEATHER_URL = f"https://api.weather.gov/stations/{STATION}/observations/latest"
WEATHER_EVERY_S = 300
WEATHER_OUT = REPO_ROOT / "output" / "live" / "weather.json"
# METAR present-weather codes. Falling snow, snow grains and ice pellets are
# drawn as snow; rain, drizzle and unknown precipitation as rain. Fog, mist
# and haze draw nothing (Stephen: nothing when it's nice); thunder is flagged
# separately (weather_thunder) and gets its own storm look
SNOW = {"SN", "SG", "PL"}
RAIN = {"RA", "DZ", "UP"}
DESCRIPTORS = {"MI", "PR", "BC", "DR", "BL", "SH", "TS", "FZ"}
LEVELS = [None, "light", "moderate", "heavy"]


def _num(v):
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def _js_number(x):
    """Whole floats as ints, as JSON.stringify writes them."""
    return int(x) if x is not None and float(x).is_integer() else x


def _round6(x):
    # Math.round(x * 1e6) / 1e6, including JavaScript's round-half-up
    return math.floor(x * 1e6 + 0.5) / 1e6


def _late(v):
    x = _num(v)
    return None if x is None or abs(x) > 600 else _js_number(x)


def _inside(lon, lat, b):
    return b[0] <= lon <= b[2] and b[1] <= lat <= b[3]


# TrainView reports trains it can't locate at one fixed point in Suburban Station,
# even when their current stop is miles away (observed, not documented; 7 of 24
# trains in tests/fixtures/septa/trainview.json). Same test as worker/septa-live.js:
# equal at 5 decimal places (about 1 m), rounding half up like JavaScript's Math.round
PLACEHOLDER = (-75.1677778, 39.9538889)


def _is_placeholder(lon, lat):
    return all(math.floor(v * 1e5 + 0.5) == math.floor(p * 1e5 + 0.5) for v, p in zip((lon, lat), PLACEHOLDER))


def map_box(version=None, tiles=None):
    """The map's lon/lat box [west, south, east, north]: map.json "fit"
    "bounds_wgs84" of the cut named, or, with no name, of every cut on disk
    (tiles: the folder of cuts, default TILES). They are cuts of one
    lattice, so they share one box; where they do not, or no cut is there,
    ValueError says what to do. Nothing of another map is ever assumed: a
    feed cut to the wrong box shows an empty town."""
    tiles = tiles or TILES
    paths = [tiles / str(version) / "map.json"] if version else sorted(tiles.glob("*/map.json"))
    boxes = {}
    for path in paths:
        if path.exists():
            boxes[path.parent.name] = [float(v) for v in json.loads(path.read_text())["fit"]["bounds_wgs84"]]
    if not boxes:
        raise ValueError(f"no map.json for {version or 'any cut'} under {tiles}: the feed keeps the vehicles "
                         "inside the map's box, so a cut of the map must be there (scripts/16_build_tiles.py)")
    if len({tuple(b) for b in boxes.values()}) > 1:
        raise ValueError(f"the cuts under {tiles} do not share one box ({boxes}); name one with --version")
    w, s, e, n = box = next(iter(boxes.values()))
    if not (all(math.isfinite(v) for v in box) and w < e and s < n):
        raise ValueError(f"map.json's box {box} is not west, south, east, north")
    return box


def normalize(transit_view, train_view, now_s, bounds):
    vehicles = []
    for group in (transit_view or {}).get("routes", []):
        for route, items in group.items():
            for v in items or []:
                lon, lat, ts = _num(v.get("lng")), _num(v.get("lat")), _num(v.get("timestamp"))
                if lon is None or lat is None or not _inside(lon, lat, bounds):
                    continue
                if ts is not None and now_s - ts > MAX_REPORT_AGE_S:
                    continue
                vid = v.get("VehicleID") if v.get("VehicleID") is not None else v.get("label", "")
                vehicles.append(["tv", str(v.get("route_id") or route), str(vid if vid is not None else ""),
                                 _js_number(_round6(lon)), _js_number(_round6(lat)), _js_number(_num(v.get("heading"))),
                                 _late(v.get("late")), str(v.get("destination") or ""),
                                 _js_number(ts if ts is not None else now_s), None])
    for t in train_view if isinstance(train_view, list) else []:
        lon, lat = _num(t.get("lon")), _num(t.get("lat"))
        if lon is None or lat is None or not _inside(lon, lat, bounds) or _is_placeholder(lon, lat):
            continue
        consist = len([c for c in str(t.get("consist") or "").split(",") if c.strip()])
        vehicles.append(["rr", str(t.get("line") or ""), str(t.get("trainno") or ""),
                         _js_number(_round6(lon)), _js_number(_round6(lat)), None, _late(t.get("late")),
                         str(t.get("dest") or ""), now_s, consist or None])
    vehicles.sort(key=lambda v: v[0] + v[2])
    return {"fetched": now_s, "vehicles": vehicles}


def weather_kind(present_weather):
    """(kind, intensity) for an NWS presentWeather list: kind "snow", "rain",
    "mix" or None; intensity "light", "moderate", "heavy" or None. Only
    rawString is read (e.g. "-SN", "+TSRA", "RASN"). Weather in the vicinity
    (VC) and blowing or drifting snow (BL, DR: snow lifted off the ground, not
    falling) don't count."""
    snow = rain = False
    level = 0
    for item in present_weather or []:
        raw = str((item or {}).get("rawString") or "").strip().upper()
        if not raw or raw.startswith("VC"):
            continue
        lvl = 1 if raw[0] == "-" else 3 if raw[0] == "+" else 2
        code = raw.lstrip("+-")
        lifted = False
        while code[:2] in DESCRIPTORS:
            lifted = lifted or code[:2] in ("BL", "DR")
            code = code[2:]
        if lifted:
            continue
        found = {code[i:i + 2] for i in range(0, len(code), 2)}
        s, r = bool(found & SNOW), bool(found & RAIN)
        if s or r:
            snow, rain, level = snow or s, rain or r, max(level, lvl)
    kind = "mix" if snow and rain else "snow" if snow else "rain" if rain else None
    return kind, LEVELS[level] if kind else None


def weather_record(observation, now_s):
    """What live/weather.json holds, from an NWS observation response."""
    props = (observation or {}).get("properties") or {}
    ts = props.get("timestamp")
    observed = int(datetime.fromisoformat(ts).timestamp()) if ts else None
    kind, intensity = weather_kind(props.get("presentWeather"))
    return {"fetched": now_s, "observed": observed, "station": STATION, "kind": kind, "intensity": intensity,
            "text": str(props.get("textDescription") or ""), "temp_c": temp_c(props.get("temperature")),
            "night": is_night(props.get("icon")), "thunder": weather_thunder(props.get("presentWeather"))}


def weather_thunder(present_weather):
    """Is there a thunderstorm at the station? Any report with the TS
    descriptor ("TSRA", "+TSRA", "TS"); a storm in the vicinity ("VCTS")
    doesn't count, as for rain and snow. Same as the Worker's weatherThunder."""
    for item in present_weather or []:
        code = str((item or {}).get("rawString") or "").strip().upper().lstrip("+-")
        if code.startswith("VC"):
            continue
        while code[:2] in DESCRIPTORS:
            if code[:2] == "TS":
                return True
            code = code[2:]
    return False


def temp_c(t):
    """Degrees Celsius as NWS reports them, unrounded; None when missing or
    when NWS quality control marks the value as failed ("X")."""
    if not isinstance(t, dict) or t.get("qualityControl") == "X":
        return None
    v = t.get("value")
    return v if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) else None


def is_night(icon):
    """NWS's icon URL says day or night (".../icons/land/night/skc?size=medium")."""
    m = re.search(r"/land/(day|night)/", str(icon or ""))
    return m.group(1) == "night" if m else None


def poll_weather():
    obs = session.get(WEATHER_URL, timeout=30, headers={"Accept": "application/geo+json"}).json()
    out = weather_record(obs, int(time.time()))
    WEATHER_OUT.parent.mkdir(parents=True, exist_ok=True)
    tmp = WEATHER_OUT.with_suffix(".tmp")
    tmp.write_text(json.dumps(out, separators=(",", ":")))
    tmp.replace(WEATHER_OUT)
    return out


def poll(bounds, save_fixture=None):
    tv = session.get(TRANSITVIEW, timeout=30).json()
    rr = session.get(TRAINVIEW, timeout=30).json()
    now = int(time.time())
    if save_fixture:
        save_fixture.mkdir(parents=True, exist_ok=True)
        (save_fixture / "transitview.json").write_text(json.dumps(tv))
        (save_fixture / "trainview.json").write_text(json.dumps(rr))
        (save_fixture / "fetched.txt").write_text(f"{now}\n")
    out = normalize(tv, rr, now, bounds)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    tmp = OUT.with_suffix(".tmp")
    tmp.write_text(json.dumps(out, separators=(",", ":")))
    tmp.replace(OUT)  # atomic: the viewer never reads a half-written file
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--once", action="store_true", help="one round, then stop")
    ap.add_argument("--no-weather", action="store_true", help="leave the weather service alone: vehicles only")
    ap.add_argument("--no-transit", action="store_true", help="leave SEPTA alone: weather only")
    ap.add_argument("--version", help="the cut whose map.json gives the box vehicles are kept in "
                                      "(default: the box every cut on disk shares)")
    ap.add_argument("--save-fixture", type=lambda p: REPO_ROOT / p)
    args = ap.parse_args(argv)
    if args.no_weather and args.no_transit:
        ap.error("--no-weather and --no-transit together leave nobody to ask")
    bounds = None
    if not args.no_transit:
        try:
            bounds = map_box(args.version)
        except ValueError as e:
            raise SystemExit(str(e))
    # Said before the first request, so whoever starts this sees whom it is about to ask
    asked = ([] if args.no_transit else [f"SEPTA every 15 s (vehicles inside {bounds} are kept)"]) \
        + ([] if args.no_weather else [f"the weather service every {WEATHER_EVERY_S} s (station {STATION})"])
    print(f"asking {' and '.join(asked)}{', once' if args.once else ''}; writing {OUT.parent}", flush=True)
    last_weather = 0.0
    while True:
        started = time.time()
        if not args.no_weather and started - last_weather >= WEATHER_EVERY_S:
            last_weather = started
            try:  # separate from SEPTA: one failing never stops the other
                w = poll_weather()
                print(f"{time.strftime('%H:%M:%S')} weather: {w['text'] or 'no description'} -> {w['kind']}", flush=True)
            except Exception as e:
                print(f"{time.strftime('%H:%M:%S')} weather failed: {e}", flush=True)
        if not args.no_transit:
            try:
                out = poll(bounds, args.save_fixture)
                kinds = {}
                for v in out["vehicles"]:
                    kinds[v[0]] = kinds.get(v[0], 0) + 1
                print(f"{time.strftime('%H:%M:%S')} {len(out['vehicles'])} vehicles {kinds}", flush=True)
            except Exception as e:  # keep the last good file
                print(f"{time.strftime('%H:%M:%S')} poll failed: {e}", flush=True)
        if args.once:
            break
        time.sleep(max(0.0, 15 - (time.time() - started)))


if __name__ == "__main__":
    main()
