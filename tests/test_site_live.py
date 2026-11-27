"""The published site's two live files: worker/site-live.js, the script that
answers /output/live/vehicles.json and /output/live/weather.json on demand.

The script is run in Chromium, as it is, with stand-ins for everything it
reaches: the clock and its timers (time moves only when a test moves it),
fetch (answers only for the three source addresses, from saved or made-up
answers; nobody is asked), a data centre's cache with the host's documented
rules, and the site's static files. A "copy" is one running copy of the
script with a memory of its own; copies made for one data centre share its
cache, copies of two data centres share nothing. The browser can resolve no
host at all (viewer_site.launch).

What the stand-ins cannot show is what the host really does: nothing here was
run on the host or in its local tools.

To plant a fault without touching the repository: copy worker/ somewhere,
change the copy, and run this module with PM_WORKER_DIR=<the copy>."""

import importlib.util
import json
import os
import re
import tomllib
from pathlib import Path
from urllib.parse import urljoin

import pytest

import viewer_site as vs
from pixelmedia.projection import REPO_ROOT

WORKER = Path(os.environ.get("PM_WORKER_DIR") or REPO_ROOT / "worker")
SITE = WORKER / "site-live.js"
ORIGINAL = WORKER / "septa-live.js"
TEMPLATE = WORKER / "site-live.template.js"
ROUTES = WORKER / "site-routes.json"
MAKER = WORKER / "make_site_live.py"
VIEWER = REPO_ROOT / "viewer"
FIX = REPO_ROOT / "tests" / "fixtures" / "septa"

V, W = "/output/live/vehicles.json", "/output/live/weather.json"
# The box the saved answers were cut for (Philadelphia's map), only to run their records through the filters
SAVED_BOX = [-75.28399636541867, 39.86480815125875, -74.94781362117637, 40.141246179090835]
# A made-up observation in the weather service's format (the one tests/test_weather.py uses)
OBS = {"properties": {"timestamp": "2026-11-18T22:00:00+00:00", "textDescription": "Light Snow",
                      "temperature": {"unitCode": "wmoUnit:degC", "value": -1.7, "qualityControl": "V"},
                      "icon": "https://api.weather.gov/icons/land/night/snow?size=medium",
                      "presentWeather": [{"intensity": "light", "modifier": None, "weather": "snow", "rawString": "-SN",
                                          "inVicinity": False}]}}


def _load(path, module):
    spec = importlib.util.spec_from_file_location(module, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


live = _load(REPO_ROOT / "scripts" / "38_live_feed.py", "live_feed_for_site")
maker = _load(MAKER, "make_site_live")

TV = json.loads((FIX / "transitview_media_edited.json").read_text())   # EDITED COPIES inside Media's box: see test_live_feed.py
RR = json.loads((FIX / "trainview_media_edited.json").read_text())
NOW = int((FIX / "fetched.txt").read_text())                           # unix s; the scenarios' clock starts here
URLS = {"tv": live.TRANSITVIEW, "rr": live.TRAINVIEW, "wx": live.WEATHER_URL}


def _box():
    """The map's box as the original has it written out."""
    return json.loads(re.search(r"const BOUNDS = (\[[^\]]+\]);", ORIGINAL.read_text()).group(1))


# What runs in the page beside the script: the stand-ins and the clock. T.reset() starts a new world.
HARNESS = r"""
(() => {
  const RealDate = Date;
  const T = window.T = { src: null };

  // logs: what the script wrote with console.log; warned: with console.warn. back: by how many ms the
  // script's own clock stands behind the world's (0, unless a scenario sets its clock back)
  T.reset = (startMs) => {
    Object.assign(T, { now: startMs, timers: [], seq: 0, busy: 0, activity: 0, asked: [], stray: [], sources: {},
                       assets: [], logs: [], warned: [], waited: [], centres: {}, ops: [], cancelled: 0, assetsReply: null,
                       back: 0 });
  };

  // --- the clock: time moves only when the test moves it -----------------------------
  T.setTimeout = (fn, ms = 0) => {
    T.activity++;
    const id = ++T.seq;
    T.timers.push({ id, due: T.now + Math.max(0, ms), fn });
    return id;
  };
  T.clearTimeout = (id) => { T.activity++; T.timers = T.timers.filter((t) => t.id !== id); };
  // One turn of the browser's own event loop (a message, not a timer: nested timers are slowed to 4 ms)
  const turns = [], channel = new MessageChannel();
  channel.port1.onmessage = () => turns.shift()();
  const tick = () => new Promise((resolve) => { turns.push(resolve); channel.port2.postMessage(0); });
  // Wait until the script has done all it can do at this moment of the clock
  T.settle = async () => {
    for (;;) {
      const seen = T.activity;
      await tick();
      await tick();
      if (T.busy === 0 && T.activity === seen) return;
    }
  };
  const fireNext = () => {
    T.timers.sort((a, b) => a.due - b.due || a.id - b.id);
    const next = T.timers.shift();
    T.now = Math.max(T.now, next.due);
    next.fn();
  };
  // Run until the promise settles; the clock jumps to each timer the script waits for
  T.run = async (promise) => {
    let state = null;
    promise.then((value) => { state = { value }; }, (error) => { state = { error }; });
    for (let steps = 0; ; steps++) {
      await T.settle();
      if (state) break;
      if (!T.timers.length) throw new Error("stuck: the request waits for something no timer will bring");
      if (steps > 5000) throw new Error("the request does not end");
      fireNext();
    }
    if ("error" in state) throw state.error;
    return state.value;
  };
  // Move the clock by ms, firing what falls due on the way
  T.advance = async (ms) => {
    const end = T.now + ms;
    for (;;) {
      await T.settle();
      T.timers.sort((a, b) => a.due - b.due || a.id - b.id);
      if (!T.timers.length || T.timers[0].due > end) break;
      fireNext();
    }
    T.now = end;
    await T.settle();
  };
  T.at = (ms) => {
    if (ms < T.now) throw new Error(`the scenario asks for a moment that has passed (${T.now - ms} ms ago)`);
    return T.advance(ms - T.now);
  };

  // --- the sources: fetch answers only for the addresses the test has set up ----------
  const reply = (text, status) => ({
    ok: status >= 200 && status < 300, status,
    json: async () => JSON.parse(text), text: async () => text,
    body: { cancel: async () => { T.cancelled++; } },
  });
  T.fetch = (url, init = {}) => {
    T.activity++;
    url = String(url);
    const source = T.sources[url];
    if (!source) {
      T.stray.push(url);
      return Promise.reject(new TypeError("no network in this test: " + url));
    }
    const call = { url, at: T.now, ua: (init.headers || {})["User-Agent"] ?? null, headers: Object.keys(init.headers || {}),
                   cf: init.cf ?? null, method: init.method || "GET", aborted: null };
    T.asked.push(call);
    const how = typeof source === "function" ? source(call) : source;
    return new Promise((resolve, reject) => {
      if (init.signal) init.signal.addEventListener("abort", () => { call.aborted = T.now; reject(new DOMException("aborted", "AbortError")); });
      if (how.hang) return; // never answers: only the abort ends it
      T.setTimeout(() => {
        if (call.aborted !== null) return;
        if (how.error) reject(new TypeError(how.error)); else resolve(reply(how.body, how.status ?? 200));
      }, how.delay ?? 300);
    });
  };

  // --- one data centre's cache, with the rules the host's page gives -----------------
  T.centre = (name) => {
    if (T.centres[name]) return T.centres[name];
    const store = new Map();
    const key = (k) => {
      if (typeof k !== "string") {
        if (k.method !== "GET") throw new TypeError("cache: the key must be a GET request");
        k = k.url;
      }
      if (!/^https?:\/\//.test(k)) throw new TypeError("cache: the key must be an absolute address");
      return k;
    };
    const cache = {
      async match(k) {
        T.activity++;
        const url = key(k);
        T.ops.push(["match", name, url, T.now]);
        const entry = store.get(url);
        return entry && T.now < entry.until ? reply(entry.text, 200) : undefined;
      },
      async put(k, response) {
        T.activity++;
        const url = key(k);
        T.ops.push(["put", name, url, T.now]);
        if (response.status === 206) throw new TypeError("cache: a 206 cannot be kept");
        if ((response.headers.get("Vary") || "").trim() === "*") throw new TypeError("cache: Vary: * cannot be kept");
        const said = (response.headers.get("Cache-Control") || "").toLowerCase();
        if (/no-store|no-cache|private/.test(said)) throw new Error("cache: 413, Cache-Control says not to keep this");
        const life = /s-maxage=(\d+)/.exec(said) || /max-age=(\d+)/.exec(said);
        if (!life) throw new Error("cache: this stand-in wants the lifetime said (max-age or s-maxage)");
        if (response.headers.has("Set-Cookie")) return;
        T.busy++;
        try {
          store.set(url, { text: await response.text(), until: T.now + Number(life[1]) * 1000, said,
                           type: response.headers.get("Content-Type") });
        } finally {
          T.busy--;
        }
      },
      async delete(k) { T.activity++; return store.delete(key(k)); },
    };
    return (T.centres[name] = { cache, store });
  };
  T.stored = (name) => Object.fromEntries([...T.centre(name).store].map(([url, e]) =>
    [new URL(url).pathname, { said: e.said, type: e.type, left: e.until - T.now, value: JSON.parse(e.text) }]));

  // --- a running copy of the script, in a data centre ----------------------------------
  T.load = async (text) => {
    const address = URL.createObjectURL(new Blob([text], { type: "text/javascript" }));
    try { return await import(address); } finally { URL.revokeObjectURL(address); }
  };
  T.copy = async (centre = "one") => {
    const id = "__copy" + (++T.seq);
    window[id] = {
      caches: { default: T.centre(centre).cache }, fetch: T.fetch,
      Date: { now: () => T.now - T.back, parse: (s) => RealDate.parse(s) },
      setTimeout: T.setTimeout, clearTimeout: T.clearTimeout,
      console: { log: (...words) => { T.logs.push(words.map(String).join(" ")); },
                 warn: (...words) => { T.warned.push(words.map(String).join(" ")); } },
    };
    const module = await T.load(
      `const { caches, fetch, Date, setTimeout, clearTimeout, console } = globalThis.${id};\n${T.src}\n` +
      "export const __parts = { normalize, weatherKind, weatherThunder, weatherRecord, BOUNDS, STATION, TRANSITVIEW, TRAINVIEW," +
      " WEATHER_URL, USER_AGENT, SOURCE_TIMEOUT_MS, HOLD_MS, WAIT_MS, WAIT_STEP_MS, MAX_REPORT_AGE_S, LIVE };\n");
    const env = { ASSETS: { fetch: async (request) => {
      T.assets.push(request);
      return (T.assetsReply = new Response("a static file\n", { status: 200, headers: { "X-From": "static" } }));
    } } };
    const ctx = { waitUntil: (promise) => { T.waited.push(promise); } };
    const request = (path, init) => new Request("https://map.example" + path, init);
    return { module, parts: module.__parts, env, ctx, request,
             get: (path, init) => module.default.fetch(request(path, init), env, ctx) };
  };
  T.show = async (r) => ({ status: r.status, how: r.headers.get("X-Live-Answer"), headers: Object.fromEntries(r.headers),
                           body: await r.text() });
  T.ask = async (copy, path, init) => T.show(await T.run(copy.get(path, init)));
  // Many requests, each coming at its own moment whether or not the ones before it have been answered:
  // items are { at, make }; the answers come back in the items' order, with when each came and was done
  T.arrivals = (items) => T.run(new Promise((resolve) => {
    const shown = new Array(items.length);
    let left = items.length;
    items.forEach((item, i) => T.setTimeout(() => {
      const came = T.now;
      item.make().then(async (r) => {
        const done = T.now;
        T.busy++;
        try { shown[i] = { came, done, ...(await T.show(r)) }; } finally { T.busy--; }
        if (--left === 0) resolve(shown);
      });
    }, item.at - T.now));
  }));
  T.polls = (url) => T.asked.filter((c) => c.url === url).map((c) => c.at);
})();
"""


@pytest.fixture(scope="module")
def world():
    """run(script, **arg): a new world whose clock stands at NOW, the three sources answering with the saved
    feeds (300 ms after they are asked), and the script's text loaded; the JavaScript given is the scenario."""
    from playwright.sync_api import sync_playwright

    with sync_playwright() as p:
        browser = vs.launch(p)
        page = browser.new_page()
        page.set_content("<html></html>")
        page.add_script_tag(content=HARNESS)
        page.add_script_tag(content=ORIGINAL.read_text() + "\nwindow.O = { normalize, weatherKind, weatherThunder, weatherRecord,"
                                                           " BOUNDS }; window.__original = true;", type="module")
        page.wait_for_function("window.__original === true")
        page.evaluate("""async (t) => { window.T.src = t.site; window.CORE = await window.T.load(t.core);
                                        window.WX = await window.T.load(t.wx); }""",
                      {"site": SITE.read_text(), "core": (VIEWER / "transit_core.js").read_text(),
                       "wx": (VIEWER / "weather.js").read_text()})

        def run(script, **arg):
            arg = {"start": NOW * 1000, "urls": URLS, "tv": json.dumps(TV), "rr": json.dumps(RR), "obs": json.dumps(OBS),
                   "V": V, "W": W, **arg}
            return page.evaluate("""async (arg) => {
                const T = window.T, O = window.O, V = arg.V, W = arg.W, t0 = arg.start;
                T.reset(arg.start);
                T.sources[arg.urls.tv] = { body: arg.tv };
                T.sources[arg.urls.rr] = { body: arg.rr };
                T.sources[arg.urls.wx] = { body: arg.obs };
                const scenario = (async () => {
                """ + script + """
                })();
                // A scenario that does not end (a request that waits for a clock nobody moves) fails; it does not hang
                const tooLong = new Promise((_, reject) => setTimeout(() => reject(new Error("the scenario did not end in 20 s")), 20000));
                return Promise.race([scenario, tooLong]);
            }""", arg)

        yield run
        browser.close()


def _vehicles(now, tv=TV, rr=RR):
    """What scripts/38_live_feed.py writes for these answers at this second, in Media's box."""
    return live.normalize(tv, rr, now, _box())


# --- one asking: what is asked, and what the answer is ------------------------------------------------

def test_first_request_asks_both_feeds_once_and_answers_what_the_local_feed_writes(world):
    got = world("""const c = await T.copy();
                   const a = await T.ask(c, V);
                   const original = JSON.stringify(O.normalize(JSON.parse(arg.tv), JSON.parse(arg.rr), Math.floor(T.now / 1000)));
                   return { a, original, asked: T.asked, stray: T.stray, now: T.now, waited: T.waited.length };""")
    a = got["a"]
    assert (a["status"], a["how"]) == (200, "asked")
    # The file: the local feed's, for the second the answers came in (300 ms after the request)
    assert json.loads(a["body"]) == _vehicles(NOW) and len(json.loads(a["body"])["vehicles"]) == 4
    assert a["body"] == got["original"], "byte for byte what the original's normalize() gives, stringified"
    # Both SEPTA feeds, once each, at the moment the request came; nobody else
    assert [(c["url"], c["at"]) for c in got["asked"]] == [(URLS["tv"], NOW * 1000), (URLS["rr"], NOW * 1000)]
    assert got["stray"] == [] and got["now"] == NOW * 1000 + 300
    # The page's own test of a feed file (viewer/transit.js poll)
    data = json.loads(a["body"])
    assert isinstance(data["fetched"], int) and isinstance(data["vehicles"], list)
    # The request's work is handed to the host to finish even if the visitor leaves (once: the whole of it)
    assert got["waited"] == 1


def test_every_request_to_a_source_says_which_application_asks_and_names_no_person(world):
    got = world("""const c = await T.copy();
                   await T.ask(c, V); await T.ask(c, W);
                   return { asked: T.asked, ua: c.parts.USER_AGENT };""")
    assert [c["url"] for c in got["asked"]] == [URLS["tv"], URLS["rr"], URLS["wx"]]
    original = re.search(r'"User-Agent": "([^"]+)"', ORIGINAL.read_text()).group(1)
    assert got["ua"] == original == "isometric-map-live/0.1"
    for call in got["asked"]:
        assert call["ua"] == original and call["headers"] == ["User-Agent"] and call["method"] == "GET"
        assert call["cf"] == {"cacheTtl": 0}, "the original's setting, kept as it runs there (the script's comment says what the host's page says of it)"
    authors = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text())["project"].get("authors", [])
    words = {w.lower() for a in authors for w in (a.get("name"), a.get("email"), (a.get("email") or "").split("@")[0]) if w}
    assert not [w for w in words if w in original.lower()] and "@" not in original and "http" not in original


def test_the_weather_answer_is_the_local_feeds_record(world):
    got = world("""const c = await T.copy();
                   const a = await T.ask(c, W);
                   const original = JSON.stringify(O.weatherRecord(JSON.parse(arg.obs), Math.floor(T.now / 1000)));
                   return { a, original, asked: T.asked };""")
    a = got["a"]
    assert (a["status"], a["how"]) == (200, "asked") and a["body"] == got["original"]
    assert json.loads(a["body"]) == live.weather_record(OBS, NOW)
    assert json.loads(a["body"])["observed"] == 1795039200 and json.loads(a["body"])["station"] == "KPHL"
    assert [(c["url"], c["at"]) for c in got["asked"]] == [(URLS["wx"], NOW * 1000)], "the station's latest observation, once"


# --- kept answers --------------------------------------------------------------------------------------

def test_a_kept_answer_younger_than_15_s_is_returned_without_asking(world):
    got = world("""const c = await T.copy();
                   const first = await T.ask(c, V);
                   const opsAfterFirst = T.ops.length;
                   await T.at(t0 + 5300);
                   const second = await T.ask(c, V);
                   await T.at(t0 + 12999);                 // 2,001 ms before the answer is 15 s old
                   const third = await T.ask(c, V);
                   const opsOfThisCopy = T.ops.length;
                   const other = await T.copy();           // another running copy in the same data centre
                   const fourth = await T.ask(other, V);
                   return { first, second, third, fourth, asked: T.asked.length, opsAfterFirst, opsOfThisCopy, ops: T.ops, now: T.now };""")
    assert got["asked"] == 2, "one asking (both feeds) for four requests"
    for name in ("second", "third", "fourth"):
        assert (got[name]["status"], got[name]["how"], got[name]["body"]) == (200, "kept", got["first"]["body"]), name
    assert got["now"] == NOW * 1000 + 12999, "none of the three waited"
    # A copy that has a young answer in its memory does not even look into the cache; another copy reads it there
    assert got["opsAfterFirst"] == got["opsOfThisCopy"] == 4
    assert got["ops"][4:] == [["match", "one", "https://map.example/output/live/kept/vehicles.json", NOW * 1000 + 12999]]


def test_an_answer_15_s_old_asks_the_source_once_more(world):
    got = world("""const c = await T.copy();
                   const first = await T.ask(c, V);
                   await T.at(t0 + 15000);
                   const second = await T.ask(c, V);
                   return { first, second, tv: T.polls(arg.urls.tv), rr: T.polls(arg.urls.rr) };""")
    assert got["tv"] == got["rr"] == [NOW * 1000, NOW * 1000 + 15000]
    assert (got["second"]["status"], got["second"]["how"]) == (200, "asked")
    assert json.loads(got["second"]["body"]) == _vehicles(NOW + 15) != json.loads(got["first"]["body"])


def test_a_request_just_before_the_answer_is_15_s_old_waits_for_that_moment_and_asks(world):
    # A page asks every 15 s, give or take the network: a request 1.5 s early must not be handed the answer
    # the page already has
    got = world("""const c = await T.copy();
                   await T.ask(c, V);
                   await T.at(t0 + 13500);
                   const early = await T.ask(c, V);
                   return { early, tv: T.polls(arg.urls.tv), now: T.now };""")
    assert got["tv"] == [NOW * 1000, NOW * 1000 + 15000], "asked when the kept answer was 15 s old, not a millisecond sooner"
    assert (got["early"]["how"], got["now"]) == ("asked", NOW * 1000 + 15300)
    assert json.loads(got["early"]["body"])["fetched"] == NOW + 15


def test_a_page_that_asks_every_15_s_gets_a_new_answer_each_time_and_septa_is_asked_no_more_often(world):
    # One visitor alone, the common case: 16 requests 15 s apart, each up to 0.4 s early or late
    jitter = [0, -350, 120, -80, 400, -400, 30, -200, 250, -10, 380, -390, 5, -300, 90, -150]
    got = world("""const c = await T.copy();
                   const seen = [];
                   for (let i = 0; i < arg.jitter.length; i++) {
                     await T.at(t0 + 15000 * i + arg.jitter[i]);
                     const came = T.now;
                     const r = await T.ask(c, V);
                     seen.push({ how: r.how, fetched: JSON.parse(r.body).fetched, waited: T.now - came });
                   }
                   return { seen, tv: T.polls(arg.urls.tv), rr: T.polls(arg.urls.rr) };""", jitter=jitter)
    assert [s["how"] for s in got["seen"]] == ["asked"] * 16, "every request brought an answer the page did not have"
    fetched = [s["fetched"] for s in got["seen"]]
    assert all(b - a >= 15 for a, b in zip(fetched, fetched[1:]))
    assert len(got["tv"]) == len(got["rr"]) == 16
    gaps = [b - a for a, b in zip(got["tv"], got["tv"][1:])]
    assert min(gaps) >= 15000, f"SEPTA was asked {min(gaps)} ms after the asking before"
    assert max(s["waited"] for s in got["seen"]) <= 300 + 800, "held for the jitter at most, then the source's 300 ms"


def test_two_addresses_do_not_share_an_answer(world):
    got = world("""const c = await T.copy();
                   const v1 = await T.ask(c, V), w1 = await T.ask(c, W);
                   await T.at(t0 + 10000);
                   const v2 = await T.ask(c, V), w2 = await T.ask(c, W);
                   const stored = T.stored("one");
                   await T.at(t0 + 20000);
                   const v3 = await T.ask(c, V), w3 = await T.ask(c, W);       // vehicles old, weather still young
                   await T.at(t0 + 300300);
                   const w4 = await T.ask(c, W);                                // weather five minutes old
                   return { v1, w1, v2, w2, v3, w3, w4, stored, tv: T.polls(arg.urls.tv), wx: T.polls(arg.urls.wx) };""")
    assert set(json.loads(got["v1"]["body"])) == {"fetched", "vehicles"} and "station" in json.loads(got["w1"]["body"])
    assert [got[k]["how"] for k in ("v1", "w1", "v2", "w2", "v3", "w3", "w4")] == ["asked", "asked", "kept", "kept", "asked", "kept", "asked"]
    assert got["v2"]["body"] == got["v1"]["body"] and got["w2"]["body"] == got["w3"]["body"] == got["w1"]["body"]
    assert got["tv"] == [NOW * 1000, NOW * 1000 + 20000]
    assert got["wx"] == [NOW * 1000 + 300, NOW * 1000 + 300300], "the weather service once in five minutes"
    # Each file has its own two entries, and they hold what they say
    assert sorted(got["stored"]) == ["/output/live/kept/vehicles.json", "/output/live/kept/weather.json",
                                     "/output/live/tried/vehicles.json", "/output/live/tried/weather.json"]
    kept_v, kept_w = (got["stored"][f"/output/live/kept/{name}"]["value"] for name in ("vehicles.json", "weather.json"))
    assert {k: kept_v[k] for k in ("asked", "text")} == {"asked": NOW * 1000, "text": got["v1"]["body"]}
    assert {k: kept_w[k] for k in ("asked", "text")} == {"asked": NOW * 1000 + 300, "text": got["w1"]["body"]}
    # "id" tells one asking from another that began in the same millisecond (see the test of two such copies)
    assert sorted(kept_v) == sorted(kept_w) == ["asked", "id", "text"] and kept_v["id"] != kept_w["id"]
    assert re.fullmatch(rf"{NOW * 1000}-[0-9a-z]+", kept_v["id"])


def test_the_answer_says_what_its_look_into_the_hosts_cache_found(world):
    # "kept" does not show that the host's cache keeps anything: a running copy answers a young answer from its
    # own memory, and with a cache that stores nothing it still says "asked", then "kept". X-Live-Cache says
    # what the request's look into the cache found: after a deploy, a second request 20 to 60 s after a first
    # that says "asked" with "hit" shows that the cache kept the first one's answer
    script = """const c = await T.copy("one");
                if (arg.storesNothing) T.centre("one").cache.put = async () => {};   // put() "resolves to undefined regardless of whether the cache successfully stored the response"
                const first = await T.ask(c, V);
                await T.at(t0 + 5000);
                const same = await T.ask(c, V);                                // the same copy, 5 s later: from its memory
                const other = await T.ask(await T.copy("one"), V);             // another copy of the data centre: it has the cache alone
                await T.at(t0 + 25000);
                const later = await T.ask(c, V, { method: "HEAD" });           // the first copy, 25 s after its first answer
                T.sources[arg.urls.tv] = { status: 503, body: "" };
                await T.at(t0 + 400000);                                       // nothing is kept any more, and SEPTA is down
                const none = await T.ask(c, V);
                return { rows: [first, same, other, later, none].map((r) => [r.status, r.how, r.headers["x-live-cache"]]),
                         polls: T.polls(arg.urls.tv).map((at) => at - t0) };"""
    keeps, loses = world(script, storesNothing=False), world(script, storesNothing=True)
    assert keeps["rows"] == [[200, "asked", "miss"], [200, "kept", "unread"], [200, "kept", "hit"], [200, "asked", "hit"], [503, "none", "miss"]]
    assert keeps["polls"] == [0, 25000, 400000]
    # A cache that stores nothing: the one copy still says "asked" and then "kept"; what gives it away is that
    # no look ever finds anything, and that the other copy has to ask for itself
    assert loses["rows"] == [[200, "asked", "miss"], [200, "kept", "unread"], [200, "asked", "miss"], [200, "asked", "miss"], [503, "none", "miss"]]
    assert loses["polls"] == [0, 5000, 25000, 400000]


def test_an_entry_of_the_cache_that_is_not_one_the_script_writes_is_no_answer(world):
    # Whatever lies in the cache under the two addresses, only an entry with the fields the script writes is
    # taken: anything else is as if nothing were there (a miss), and the source is asked
    entries = ['{"asked": NOW, "text": 5}', '{"asked": NOW}', '{"asked": "NOW", "text": "{}"}', '{"text": "{}"}',
               '{"at": "NOW", "failed": false}', '"a string"', "null", "[]", "7", "<html>Not Found</html>", ""]
    got = world("""const rows = [];
                   for (const [i, text] of arg.entries.entries()) {
                     const cache = T.centre("c" + i).cache, body = text.replaceAll("NOW", String(T.now));
                     for (const what of ["kept", "tried"]) {
                       await cache.put("https://map.example/output/live/" + what + "/vehicles.json",
                                       new Response(body, { headers: { "Cache-Control": "s-maxage=300" } }));
                     }
                     const r = await T.ask(await T.copy("c" + i), V);
                     rows.push([r.status, r.how, r.headers["x-live-cache"], r.status === 200 ? JSON.parse(r.body).vehicles.length : null]);
                   }
                   return { rows, askings: T.polls(arg.urls.tv).length };""", entries=entries)
    assert got["rows"] == [[200, "asked", "miss", 4]] * len(entries) and got["askings"] == len(entries)


# --- more than one request, more than one copy, more than one data centre -----------------------------

def test_requests_at_the_same_moment_ask_the_source_once_and_all_get_the_answer(world):
    got = world("""const c = await T.copy();
                   const all = await T.run(Promise.all([c.get(V), c.get(V), c.get(V, { method: "HEAD" }), c.get(V)]));
                   const shown = await Promise.all(all.map(T.show));
                   return { shown, asked: T.asked.length, now: T.now };""")
    assert got["asked"] == 2, "one asking: both feeds once"
    assert [s["status"] for s in got["shown"]] == [200] * 4
    assert [s["how"] for s in got["shown"]] == ["asked", "kept", "kept", "kept"]
    assert got["shown"][1]["body"] == got["shown"][3]["body"] == got["shown"][0]["body"] and got["shown"][2]["body"] == ""
    assert got["now"] <= NOW * 1000 + 500, "the others waited for the one that asked: two looks, 250 ms apart"


def test_a_second_copy_in_the_data_centre_waits_for_the_first_ones_answer(world):
    got = world("""const one = await T.copy("one"), two = await T.copy("one");
                   const first = one.get(V);
                   await T.settle();                        // the first has written that it is asking, and waits for SEPTA
                   const second = two.get(V);
                   const shown = await Promise.all((await T.run(Promise.all([first, second]))).map(T.show));
                   await T.at(t0 + 9000);
                   const later = await T.ask(two, V);
                   return { shown, later, asked: T.asked.length };""")
    assert got["asked"] == 2
    assert [(s["status"], s["how"]) for s in got["shown"]] == [(200, "asked"), (200, "kept")]
    assert got["shown"][1]["body"] == got["shown"][0]["body"] == got["later"]["body"] and got["later"]["how"] == "kept"


def test_copies_that_look_in_the_very_same_instant_each_ask_once_and_that_is_the_worst(world):
    # The cache has no lock: two copies of the script that both find nothing written may both ask. One asking
    # per copy is the bound, however many requests each of them gets
    got = world("""const copies = [await T.copy("one"), await T.copy("one"), await T.copy("one")];
                   const all = [];
                   for (const c of copies) for (let i = 0; i < 5; i++) all.push(c.get(V));
                   const shown = await Promise.all((await T.run(Promise.all(all))).map(T.show));
                   for (let s = 1; s < 13; s++) { await T.at(t0 + s * 1000); for (const c of copies) shown.push(await T.ask(c, V)); }
                   return { status: shown.map((s) => s.status), tv: T.polls(arg.urls.tv), rr: T.polls(arg.urls.rr) };""")
    assert got["tv"] == got["rr"] == [NOW * 1000] * 3, "three copies, three askings at that instant, for 51 requests in 13 s"
    assert got["status"] == [200] * 51


def test_only_the_copy_that_asked_holds_a_request(world):
    # If every copy held its requests until the answer is 15 s old, all of them would wake and ask in that
    # instant. A copy that did not ask hands out the kept answer at once
    got = world("""const asker = await T.copy("one"), other = await T.copy("one");
                   await T.ask(asker, V);
                   await T.at(t0 + 13500);
                   const atOnce = await T.ask(other, V);
                   const then = T.now;
                   const held = await T.ask(asker, V);
                   return { atOnce: atOnce.how, then, held: held.how, now: T.now, tv: T.polls(arg.urls.tv) };""")
    assert (got["atOnce"], got["then"]) == ("kept", NOW * 1000 + 13500)
    assert (got["held"], got["now"]) == ("asked", NOW * 1000 + 15300) and got["tv"] == [NOW * 1000, NOW * 1000 + 15000]


def test_two_copies_that_asked_in_the_same_instant_do_not_go_on_asking_twice(world):
    # Both think the kept answer is theirs, and each would hold its page's next request and ask again, every
    # 15 s for as long as both have a page. The cache keeps the answer of one of them: only that copy holds
    got = world("""const x = await T.copy("one"), y = await T.copy("one");
                   let twin;                                                        // both begin before either has written anything
                   const items = [{ at: t0, make: () => { const first = x.get(V); twin = y.get(V); return first; } },
                                  { at: t0, make: () => twin }];
                   for (let k = 1; k <= 4; k++) {                                  // two pages, each a little early every time
                     items.push({ at: t0 + 15000 * k - 100, make: () => x.get(V) });
                     items.push({ at: t0 + 15000 * k - 60, make: () => y.get(V) });
                   }
                   const shown = await T.arrivals(items);
                   return { how: shown.map((s) => s.how), fetched: shown.map((s) => JSON.parse(s.body).fetched - arg.now),
                            tv: T.polls(arg.urls.tv).map((at) => at - t0) };""", now=NOW)
    assert got["tv"] == [0, 0, 15000, 30000, 45000, 60000], "twice in the first instant, then once in 15 s"
    assert got["how"] == ["asked", "asked"] + ["kept", "asked"] * 4
    # The page on the copy that asks gets a new answer every time; the other page gets each answer one request later
    assert got["fetched"][1::2] == [0, 15, 30, 45, 60] and got["fetched"][0::2] == [0, 0, 15, 30, 45]


def test_two_data_centres_each_ask_for_themselves(world):
    got = world("""const here = await T.copy("one"), there = await T.copy("two");
                   const a = await T.ask(here, V);
                   await T.at(t0 + 4000);
                   const b = await T.ask(there, V);
                   await T.at(t0 + 12000);
                   const c = await T.ask(here, V), d = await T.ask(there, V);
                   return { how: [a, b, c, d].map((r) => r.how), tv: T.polls(arg.urls.tv), stored: [T.stored("one"), T.stored("two")] };""")
    assert got["how"] == ["asked", "asked", "kept", "kept"]
    assert got["tv"] == [NOW * 1000, NOW * 1000 + 4000], "nothing kept in one data centre is known in another"
    assert [s["/output/live/kept/vehicles.json"]["value"]["asked"] for s in got["stored"]] == [NOW * 1000, NOW * 1000 + 4000]


def test_a_client_that_asks_in_a_loop_with_queries_does_not_make_septa_be_asked_more_often(world):
    got = world("""const c = await T.copy(), other = await T.copy();
                   const items = [];
                   for (let i = 0; i < 620; i++) {                              // 20 requests a second for 31 s, on two copies
                     items.push({ at: t0 + i * 50, make: () => (i % 7 ? c : other).get(V + "?again=" + i + "&x=" + "y".repeat(i % 40)) });
                   }
                   const shown = await T.arrivals(items);
                   return { status: [...new Set(shown.map((s) => s.status))], how: shown.map((s) => s.how),
                            longest: Math.max(...shown.map((s) => s.done - s.came)),
                            tv: T.polls(arg.urls.tv), rr: T.polls(arg.urls.rr), keys: [...new Set(T.ops.map((o) => o[2]))].sort() };""")
    assert got["status"] == [200]
    assert got["tv"] == got["rr"] == [NOW * 1000, NOW * 1000 + 15000, NOW * 1000 + 30000], "620 requests: three askings, 15 s apart"
    assert got["how"].count("asked") == 3 and set(got["how"]) == {"asked", "kept"}, "nobody was handed an answer older than 15 s"
    assert got["longest"] <= 2000 + 500, "held two seconds at most, then the wait for the one that asks"
    assert got["keys"] == ["https://map.example/output/live/kept/vehicles.json", "https://map.example/output/live/tried/vehicles.json"], \
        "a query never makes a new entry"


# --- a request that is stopped on the way ------------------------------------------------------------------

def test_the_whole_answer_is_handed_to_the_host_before_the_first_wait(world):
    # The host may stop what a request does once its visitor has gone; what is handed to ctx.waitUntil goes
    # on. The whole answer is handed over, and at once: a request stopped after it has marked its turn and
    # before it asks would otherwise leave a mark with nobody asking
    got = world("""const c = await T.copy();
                   const reply = c.get(V);                               // begun; nothing has been waited for yet
                   const handedAtOnce = T.waited.length;
                   let done = false;
                   if (T.waited[0]) T.waited[0].then(() => { done = true; });
                   await T.settle();                                     // it has written its mark and waits for SEPTA
                   const whileAsking = { done, stored: Object.keys(T.stored("one")), feedsAsked: T.asked.length };
                   const shown = await T.show(await T.run(reply));
                   await T.settle();
                   const whenDone = { done, how: shown.how, stored: Object.keys(T.stored("one")).sort(), handed: T.waited.length };
                   // Nothing is handed over for what is no answer of a live file: another address, another method
                   await T.run(c.module.default.fetch(c.request("/viewer/"), c.env, c.ctx));
                   await T.ask(c, V, { method: "POST", body: "x" });
                   return { handedAtOnce, whileAsking, whenDone, handedInAll: T.waited.length };""")
    assert got["handedAtOnce"] == 1, "handed to the host before the request's first await"
    assert got["whileAsking"] == {"done": False, "stored": ["/output/live/tried/vehicles.json"], "feedsAsked": 2}
    # What was handed over is done when the answer is kept, not before
    assert got["whenDone"] == {"done": True, "how": "asked", "handed": 1,
                               "stored": ["/output/live/kept/vehicles.json", "/output/live/tried/vehicles.json"]}
    assert got["handedInAll"] == 1


@pytest.mark.parametrize("path", [V, W])
def test_a_turn_that_was_taken_and_never_carried_out_is_given_up_after_ten_seconds(world, path):
    # A request that is stopped after it has marked its turn (here: its write of the mark never comes back)
    # leaves a mark with nobody asking. Honoured for its whole time it silenced the copy for 15 s, and the
    # weather for five minutes: no animation and no badge on any page that came. A mark that has neither an
    # answer nor a failure 10 s after it was written (a source is given up after 8) no longer counts
    got = world("""const c = await T.copy("one");
                   const cache = T.centre("one").cache, put = cache.put.bind(cache);
                   let first = true;
                   cache.put = (k, r) => { if (!first) return put(k, r); first = false; return new Promise(() => {}); };
                   c.get(arg.path).catch(() => {});                        // the request that is never heard of again
                   await T.settle();
                   const rows = [];
                   for (const ms of [1000, 5000, 8500, 9500, 10000, 11000]) {
                     await T.at(t0 + ms);
                     const came = T.now;
                     const r = await T.ask(c, arg.path);
                     rows.push([ms, r.status, r.how, T.now - came]);
                   }
                   return { rows, asked: [...new Set(T.asked.map((a) => a.at - t0))], sources: T.asked.length };""", path=path)
    # Until then a request waits for the answer that does not come: 3 s, and never past the moment the
    # asking would have had to be over (9 s after the mark); then it is told that nothing is there
    assert got["rows"][:4] == [[1000, 503, "none", 3000], [5000, 503, "none", 3000], [8500, 503, "none", 500], [9500, 503, "none", 0]]
    # From 10 s on the next request asks, and gets its answer
    assert got["rows"][4:] == [[10000, 200, "asked", 300], [11000, 200, "kept", 0]]
    assert got["asked"] == [10000] and got["sources"] == (2 if path == V else 1)


def test_a_mark_left_in_the_cache_by_a_request_that_was_stopped_does_not_silence_the_data_centre(world):
    # The same, seen by the other copies: the mark is in the cache, and the request that wrote it was stopped
    # before it asked. Each request here comes to a copy that remembers nothing
    got = world("""await T.centre("one").cache.put("https://map.example/output/live/tried/weather.json",
                       new Response(JSON.stringify({ at: t0, failed: false }), { headers: { "Cache-Control": "s-maxage=300" } }));
                   const rows = [];
                   for (const s of [1, 9, 10, 60, 299]) {
                     await T.at(t0 + s * 1000);
                     const came = T.now;
                     const r = await T.ask(await T.copy("one"), W);
                     rows.push([s, r.status, r.how, T.now - came]);
                   }
                   return { rows, asked: T.polls(arg.urls.wx).map((at) => (at - t0) / 1000) };""")
    assert got["rows"] == [[1, 503, "none", 3000], [9, 503, "none", 0], [10, 200, "asked", 300], [60, 200, "kept", 0], [299, 200, "kept", 0]]
    assert got["asked"] == [10], "the weather service once, ten seconds after the mark; not after five minutes, and not again"


def test_a_failed_asking_is_not_taken_for_one_that_was_never_carried_out(world):
    # A mark that says its asking failed counts for its whole time, in every copy of the data centre: a
    # weather service that is down is tried once in five minutes, not once in ten seconds or once per copy
    got = world("""T.sources[arg.urls.wx] = { status: 503, body: "" };
                   const first = await T.ask(await T.copy("one"), W);
                   const rows = [];
                   for (const s of [11, 60, 299, 300]) {
                     await T.at(t0 + s * 1000);
                     const before = T.asked.length;
                     const r = await T.ask(await T.copy("one"), W);              // a copy that remembers nothing: it goes by the cache's mark
                     rows.push([s, r.status, r.how, T.asked.length - before]);
                   }
                   return { first: [first.status, first.how], rows };""")
    assert got["first"] == [503, "none"]
    assert got["rows"] == [[11, 503, "none", 0], [60, 503, "none", 0], [299, 503, "none", 0], [300, 503, "none", 1]]


def test_a_timer_that_fires_early_never_makes_septa_be_asked_sooner_than_15_s_after_the_asking_before(world):
    # The hold wakes a request when the kept answer is 15 s old. What the host's timers do is not known: if
    # one fires a millisecond early, SEPTA is still not asked before the 15 s are over. (The request waits
    # for what is left of them and then asks: the tests below. Before it did, it found the mark of its own
    # answer's asking still standing and asked nobody: this test passed then as it passes now)
    got = world("""const plain = T.setTimeout;
                   T.setTimeout = (fn, ms = 0) => plain(fn, ms >= 1000 && ms < 2500 ? ms - 1 : ms);   // only the hold sleeps that long
                   const c = await T.copy("one");
                   T.setTimeout = plain;
                   const status = [];
                   for (let i = 0; i < 6; i++) {
                     await T.at(t0 + 15000 * i - (i ? 1200 : 0));                // each request 1.2 s early
                     status.push((await T.ask(c, V)).status);
                   }
                   return { status, tv: T.polls(arg.urls.tv).map((at) => at - t0) };""")
    assert got["status"] == [200] * 6
    gaps = [b - a for a, b in zip(got["tv"], got["tv"][1:])]
    assert len(got["tv"]) >= 4 and min(gaps) >= 15000, f"SEPTA was asked {min(gaps)} ms after the asking before"


# A copy "c" whose own waits end too early: arg.short says by how many ms, wait by wait, and arg.always by how
# many every wait after those. Only what the script waits for a moment of its clock is early (the hold): the
# 8 s after which a source is given up, and the sources' own times, are left as they are. "waits" lists each
# such wait as [when it began (ms after the start), how long it was to be, how much too early it ended]
EARLY_COPY = """const short = [...arg.short], waits = [];
                const plain = T.setTimeout;
                T.setTimeout = (fn, ms = 0) => {
                  if (ms === 8000) return plain(fn, ms);
                  const early = Math.min(ms, short.length ? short.shift() : arg.always);
                  waits.push([T.now - t0, ms, early]);
                  return plain(fn, ms - early);
                };
                const c = await T.copy("one");
                T.setTimeout = plain;
                """


@pytest.mark.parametrize("short", [[1], [700], [300, 1], [1, 1]])
def test_a_request_that_was_held_asks_when_it_wakes_though_its_timer_ended_early(world, short):
    # A timer that ended a millisecond early left the held request with the mark of its own answer's asking
    # still standing: it asked nobody and brought the answer the page already had, after a wait. Held by the
    # clock, it waits what is left (twice, if that wait is early too) and asks at the moment the kept answer
    # is 15 s old: not a millisecond sooner, and not later
    got = world(EARLY_COPY + """
                   const first = await T.ask(c, V);
                   await T.at(t0 + 13800);                                       // 1.2 s early, as a page can be
                   const held = await T.ask(c, V);
                   return { first: first.how, held: [held.status, held.how], same: held.body === first.body,
                            fetched: JSON.parse(held.body).fetched - arg.now, waits, done: T.now - t0,
                            tv: T.polls(arg.urls.tv).map((at) => at - t0), rr: T.polls(arg.urls.rr).map((at) => at - t0) };""",
                short=short, always=0, now=NOW)
    assert got["first"] == "asked"
    assert got["held"] == [200, "asked"] and not got["same"] and got["fetched"] == 15, "a new answer, not the one the page has"
    assert got["tv"] == got["rr"] == [0, 15000], "asked when the kept answer was 15 s old, to the millisecond"
    assert got["done"] == 15300
    # What it waited for: the 1.2 s, and then each time what the clock said was left
    want, at, left = [], 13800, 1200
    for early in short + [0]:
        want.append([at, left, early])
        at += left - early
        left = 15000 - at
    assert got["waits"] == want and len(want) <= 3


@pytest.mark.parametrize("short", [[1], [1, 1]])
def test_a_weather_request_that_was_held_asks_when_it_wakes_though_its_timer_ended_early(world, short):
    # The hold is the same lines for both files, and the tests around this one ask for the vehicles: a version
    # that held a weather request the old way (one wait, and the clock taken as it is), or not at all, passed
    # every one of them. So the same for the weather: a request 1.2 s before the kept report is five minutes
    # old, whose timer ends a millisecond early (and the wait for what is left early once more), asks the
    # weather service at the moment the five minutes are over, and SEPTA is not asked for it
    got = world(EARLY_COPY + """
                   const first = await T.ask(c, W);
                   await T.at(t0 + 298800);                                      // 1.2 s before the five minutes are over
                   const held = await T.ask(c, W);
                   return { first: first.how, held: [held.status, held.how], same: held.body === first.body,
                            fetched: JSON.parse(held.body).fetched - arg.now, waits, done: T.now - t0,
                            wx: T.polls(arg.urls.wx).map((at) => at - t0),
                            septa: T.polls(arg.urls.tv).length + T.polls(arg.urls.rr).length };""",
                short=short, always=0, now=NOW)
    assert got["first"] == "asked"
    assert got["held"] == [200, "asked"] and not got["same"] and got["fetched"] == 300, "a new report, not the one the page has"
    assert got["wx"] == [0, 300000], "asked when the kept report was five minutes old, to the millisecond"
    assert got["septa"] == 0 and got["done"] == 300300
    want, at, left = [], 298800, 1200
    for early in short + [0]:
        want.append([at, left, early])
        at += left - early
        left = 300000 - at
    assert got["waits"] == want and len(want) <= 3


def test_a_clock_that_will_not_move_does_not_hold_a_request_for_ever_and_nobody_is_asked_too_soon(world):
    # A world in which no wait of the script ever reaches the moment it waits for: each ends 1 ms early, so
    # that a wait of 1 ms does not move the clock at all. The request is held for three waits and no more.
    # The kept answer is then still a young one by that clock, and is returned as one: SEPTA is not asked.
    # The page's next request, 15 s later, asks like any request that finds an old answer
    got = world(EARLY_COPY + """
                   const first = await T.ask(c, V);
                   await T.at(t0 + 13800);
                   const held = await T.ask(c, V);
                   const done = T.now - t0, heldWaits = waits.slice(), askedByThen = T.polls(arg.urls.tv).length;
                   await T.at(t0 + 28800);
                   const next = await T.ask(c, V);
                   return { held: [held.status, held.how], same: held.body === first.body, done, heldWaits, askedByThen,
                            next: [next.status, next.how, JSON.parse(next.body).fetched - arg.now],
                            tv: T.polls(arg.urls.tv).map((at) => at - t0) };""", short=[], always=1, now=NOW)
    assert got["held"] == [200, "kept"] and got["same"], "the answer the page has, as what it is: one younger than 15 s"
    assert got["heldWaits"] == [[13800, 1200, 1], [14999, 1, 1], [14999, 1, 1]] and got["done"] == 14999
    assert got["askedByThen"] == 1, "nobody was asked before the 15 s were over"
    assert got["next"] == [200, "asked", 29] and got["tv"] == [0, 28800]


def test_a_clock_set_back_while_a_request_is_held_does_not_hold_it_longer_than_three_waits_of_two_seconds(world):
    # The script's clock is set back by 5 s while a request is held: by that clock 6.2 s are then left of the
    # kept answer's 15. No wait is longer than the hold's own 2 s and there are three at most, so the request
    # is answered after 5.2 s, with the kept answer, which by its clock is a young one; nobody is asked
    got = world("""const c = await T.copy("one");
                   const first = await T.ask(c, V);
                   await T.at(t0 + 13800);
                   const came = T.now;
                   const reply = c.get(V);                                       // held: 1.2 s are left
                   await T.settle();
                   const timersWhileHeld = T.timers.map((t) => t.due - T.now);
                   T.back = 5000;
                   const held = await T.show(await T.run(reply));
                   return { held: [held.status, held.how], same: held.body === first.body, timersWhileHeld,
                            waited: T.now - came, tv: T.polls(arg.urls.tv).map((at) => at - t0) };""")
    assert got["timersWhileHeld"] == [1200]
    assert got["held"] == [200, "kept"] and got["same"]
    assert got["waited"] == 1200 + 2000 + 2000 and got["tv"] == [0]


# --- a source that fails ---------------------------------------------------------------------------------

def test_septa_failing_gives_the_last_good_answer_for_five_minutes_then_unavailable(world):
    seconds = [15, 16, 29, 30, 120, 135, 285, 299, 300, 301, 315]
    got = world("""const c = await T.copy();
                   const good = await T.ask(c, V);
                   T.sources[arg.urls.tv] = { status: 500, body: arg.tv };          // from now on SEPTA's first feed answers 500 (whatever the body)
                   const rows = [];
                   for (const s of arg.seconds) {
                     await T.at(t0 + s * 1000);
                     const before = T.asked.length;
                     const r = await T.ask(c, V);
                     const fetched = r.status === 200 ? JSON.parse(r.body).fetched : null;
                     // What the page says: with this answer when the page has just been opened, and when it has been open all along
                     const opened = window.CORE.statusText({ fetched: fetched ?? 0, nowS: T.now / 1000, count: 2, failed: r.status !== 200 });
                     const open = window.CORE.statusText({ fetched: JSON.parse(good.body).fetched, nowS: T.now / 1000, count: 2, failed: r.status !== 200 });
                     rows.push({ s, status: r.status, how: r.how, same: r.body === good.body, asked: T.asked.length - before, opened, open, body: r.body,
                                 headers: r.headers });
                   }
                   T.sources[arg.urls.tv] = { body: arg.tv };                         // SEPTA is back
                   await T.at(t0 + 330000);
                   const back = await T.ask(c, V);
                   return { rows, back, logs: T.logs, cancelled: T.cancelled };""", seconds=seconds)
    rows = {r["s"]: r for r in got["rows"]}
    # Tried once in 15 s (both feeds), whoever asks in between: 15, 30, 120, 135, 285, 300, 315
    assert [r["asked"] for r in got["rows"]] == [2, 0, 0, 2, 2, 2, 2, 0, 2, 0, 2]
    for s in (15, 16, 29, 30, 120, 135, 285, 299):
        assert (rows[s]["status"], rows[s]["how"], rows[s]["same"]) == (200, "old", True), s
    for s in (300, 301, 315):
        assert (rows[s]["status"], rows[s]["how"]) == (503, "none"), s
        assert rows[s]["body"] == '{"error":"unavailable"}\n' and rows[s]["headers"]["retry-after"] == "15"
        assert rows[s]["headers"]["cache-control"] == "no-store"
    # The page: the count while the file is under two minutes old, then that the data is out of date; a page
    # opened once nothing is kept is told that the layer is unavailable
    assert rows[30]["opened"].startswith("Two SEPTA vehicles on the map; updated at ")
    assert rows[135]["opened"].startswith("SEPTA's live data hasn't updated since ") and rows[135]["opened"].endswith("vehicles may be out of date.")
    assert rows[300]["opened"] == "Live transit is unavailable right now."
    assert rows[300]["open"].startswith("SEPTA's live data hasn't updated since ")
    # Back: the next request asks and gets a new file
    assert (got["back"]["status"], got["back"]["how"]) == (200, "asked") and json.loads(got["back"]["body"])["fetched"] == NOW + 330
    # Each failure is written to the host's log with the address and the status, and the failed answer's body is let go
    assert got["logs"] and all(re.fullmatch(r"vehicles\.json: Error: https://www3\.septa\.org/\S+: HTTP 500", line) for line in got["logs"])
    assert got["cancelled"] == 7


@pytest.mark.parametrize("status", [301, 403, 404, 429, 500, 502, 503])
def test_any_status_of_a_source_that_is_not_2xx_is_a_failed_asking(world, status):
    # A refusal or a rate limit (403, 429) is what a source would send the host's addresses when it minds
    # them: no file is made of what comes with it, even when that is a good feed
    got = world("""const c = await T.copy();
                   const good = await T.ask(c, V);
                   T.sources[arg.urls.rr] = { status: arg.status, body: arg.rr };
                   await T.at(t0 + 15000);
                   const kept = await T.ask(c, V);
                   const none = await T.ask(await T.copy("two"), V);            // a data centre that has nothing kept
                   return { kept: [kept.status, kept.how, kept.body === good.body], none: [none.status, none.how], logs: T.logs };""",
                status=status)
    assert got["kept"] == [200, "old", True] and got["none"] == [503, "none"]
    assert got["logs"] == [f"vehicles.json: Error: {URLS['rr']}: HTTP {status}"] * 2


def test_the_files_time_is_the_second_the_answers_were_in_not_the_second_the_asking_began(world):
    # "fetched" is what a page counts an answer's age from, and what normalize() drops old reports by: the
    # second SEPTA's answers were in. The kept answer's own age counts from when its asking began
    got = world("""T.sources[arg.urls.tv] = { body: arg.tv, delay: 1200 };       // SEPTA's first feed takes 1.2 s
                   const c = await T.copy();
                   const a = await T.ask(c, V);
                   const answeredAt = T.now - t0;
                   await T.at(t0 + 16000);
                   const b = await T.ask(c, V);
                   return { fetched: [JSON.parse(a.body).fetched, JSON.parse(b.body).fetched], answeredAt,
                            polls: T.polls(arg.urls.tv).map((at) => at - t0),
                            keptSince: T.stored("one")["/output/live/kept/vehicles.json"].value.asked - t0 };""")
    assert got["answeredAt"] == 1200 and got["fetched"] == [NOW + 1, NOW + 17]
    assert got["polls"] == [0, 16000] and got["keptSince"] == 16000


def test_the_weather_service_failing_gives_the_last_observation_for_two_hours_then_unavailable(world):
    seconds = [200, 300, 301, 3600, 7199, 7200, 7500]
    got = world("""const c = await T.copy();
                   const good = await T.ask(c, W);
                   T.sources[arg.urls.wx] = { status: 503, body: "{}" };
                   const rows = [];
                   for (const s of arg.seconds) {
                     await T.at(t0 + s * 1000);
                     const before = T.asked.length;
                     const r = await T.ask(c, W);
                     rows.push({ s, status: r.status, how: r.how, same: r.body === good.body, asked: T.asked.length - before,
                                 retry: r.headers["retry-after"] ?? null });
                   }
                   return { rows };""", seconds=seconds)
    rows = {r["s"]: r for r in got["rows"]}
    assert [r["asked"] for r in got["rows"]] == [0, 1, 0, 1, 1, 0, 1], "tried once in five minutes"
    assert (rows[200]["how"], rows[200]["same"]) == ("kept", True)
    for s in (300, 301, 3600, 7199):
        assert (rows[s]["status"], rows[s]["how"], rows[s]["same"]) == (200, "old", True), s
    for s in (7200, 7500):
        assert (rows[s]["status"], rows[s]["how"], rows[s]["retry"]) == (503, "none", "300"), s


def test_a_source_that_never_answers_is_given_up_after_8_s_and_not_asked_again_at_once(world):
    got = world("""const c = await T.copy();
                   T.sources[arg.urls.rr] = { hang: true };                      // SEPTA's second feed accepts and never answers
                   const cold = await T.ask(c, V);
                   const ended = T.now;
                   await T.at(t0 + 9000);
                   const again = await T.ask(c, V);
                   return { cold, again, ended, asked: T.asked, logs: T.logs, timers: T.timers.length };""")
    assert (got["cold"]["status"], got["cold"]["how"], got["ended"]) == (503, "none", NOW * 1000 + 8000)
    assert [(c["url"], c["aborted"]) for c in got["asked"]] == [(URLS["tv"], None), (URLS["rr"], NOW * 1000 + 8000)], \
        "the request that hung was broken off; nobody was asked a second time"
    assert (got["again"]["status"], got["again"]["how"]) == (503, "none")
    assert got["logs"] == [f"vehicles.json: Error: {URLS['rr']}: no answer in 8000 ms"] and got["timers"] == 0


def test_an_answer_that_turns_five_minutes_old_while_septa_is_asked_is_not_returned(world):
    got = world("""const c = await T.copy();
                   await T.ask(c, V);
                   T.sources[arg.urls.tv] = { hang: true };
                   await T.at(t0 + 295000);                                       // 4 min 55 s old when the request comes
                   const r = await T.ask(c, V);                                   // ... and 5 min 3 s when SEPTA is given up
                   return { status: r.status, how: r.how, now: T.now - t0 };""")
    assert got == {"status": 503, "how": "none", "now": 303000}


def test_an_answer_that_is_not_json_is_a_failed_asking(world):
    got = world("""const c = await T.copy();
                   const good = await T.ask(c, V);
                   T.sources[arg.urls.rr] = { body: "<html>Service Unavailable</html>" };
                   await T.at(t0 + 15000);
                   const kept = await T.ask(c, V);
                   const fresh = await T.copy("two");                             // a data centre that has nothing kept
                   const none = await T.ask(fresh, V);
                   return { kept, none, same: kept.body === good.body };""")
    assert (got["kept"]["status"], got["kept"]["how"], got["same"]) == (200, "old", True)
    assert (got["none"]["status"], got["none"]["how"]) == (503, "none")


# --- an answer of SEPTA's that is no feed -----------------------------------------------------------------
#
# The rule (worker/site-live.template.js notTransitView, notTrainView): TransitViewAll's answer is an object
# whose "routes" is a list; TrainView's answer is a list. Those are the shapes of the saved answers
# (tests/fixtures/septa/) and what normalize() goes through. Anything else that comes with status 200 and as
# JSON is no feed and fails the asking; a feed with nothing in it is a good answer.

def _no_feed(source, why):
    """The one line the script writes to the host's log for an answer that is no feed."""
    return f"vehicles.json: Error: {URLS[source]}: no feed: {why}"


def test_an_answer_of_septa_that_is_no_feed_is_a_failed_asking_and_the_last_good_answer_stays(world):
    # SEPTA answers with status 200 and something that is not the feed: here an object that holds an error.
    # normalize() makes a file with no vehicles of it, and a page that is given that file takes its vehicles
    # away and says that there are none. It is a failed asking, as a 500 is: the last good answer stays for
    # five minutes (the page says from two minutes on that the data has not updated), then the file is
    # unavailable. SEPTA is tried once in 15 s, and each failed asking is one warning in the host's log
    seconds = [15, 16, 30, 135, 299, 300, 315]
    # What a visitor's request carries; none of it belongs in the log
    query = "?who=a-visitor&where=40.0001,-75.0001"
    headers = {"CF-Connecting-IP": "203.0.113.77", "X-Forwarded-For": "203.0.113.77", "Accept-Language": "xx-visitor",
               "X-Visitor": "seen-by-nobody"}
    # ... and what the host itself notes on a request it hands over: where the visitor is, and on whose network
    cf = {"city": "Elsewhereville", "region": "Elsewhere", "asOrganization": "Somebody's Network", "asn": 64511}
    got = world("""const c = await T.copy();
                   const good = await T.ask(c, V);
                   T.sources[arg.urls.tv] = { body: JSON.stringify({ error: "No results" }) };      // status 200, and JSON
                   const visit = () => Object.assign(c.request(V + arg.query, { headers: arg.headers }), { cf: arg.cf });
                   const rows = [];
                   for (const s of arg.seconds) {
                     await T.at(t0 + s * 1000);
                     const before = T.asked.length, came = T.now;
                     const r = await T.show(await T.run(c.module.default.fetch(visit(), c.env, c.ctx)));
                     const fetched = r.status === 200 ? JSON.parse(r.body).fetched : null;
                     // What a page that has just been opened says with this answer
                     const opened = window.CORE.statusText({ fetched: fetched ?? 0, nowS: T.now / 1000, count: 4, failed: r.status !== 200 });
                     rows.push({ s, status: r.status, how: r.how, same: r.body === good.body, asked: T.asked.length - before, opened,
                                 retry: r.headers["retry-after"] ?? null, waited: T.now - came });
                   }
                   T.sources[arg.urls.tv] = { body: arg.tv };                                         // the feed again
                   await T.at(t0 + 330000);
                   const back = await T.ask(c, V);
                   return { vehicles: JSON.parse(good.body).vehicles.length, rows, warned: T.warned, logs: T.logs,
                            back: [back.status, back.how, JSON.parse(back.body).fetched - arg.now],
                            carried: [visit().headers.get("cf-connecting-ip"), visit().cf.city, new URL(visit().url).search] };""",
                seconds=seconds, query=query, headers=headers, cf=cf, now=NOW)
    rows = {r["s"]: r for r in got["rows"]}
    assert got["vehicles"] == 4
    # Tried once in 15 s (both feeds), whoever asks in between: at 15, 30, 135, 299 and 315 s. The failure is
    # written down, so a request in between waits for nothing: only the ones that ask take the feeds' 300 ms
    assert [r["asked"] for r in got["rows"]] == [2, 0, 2, 2, 2, 0, 2]
    assert [r["waited"] for r in got["rows"]] == [300, 0, 300, 300, 300, 0, 300]
    for s in (15, 16, 30, 135, 299):
        assert (rows[s]["status"], rows[s]["how"], rows[s]["same"]) == (200, "old", True), s
    for s in (300, 315):
        assert (rows[s]["status"], rows[s]["how"], rows[s]["retry"]) == (503, "none", "15"), s
    # The page: the count while the file is under two minutes old, then that the data has not updated; it is
    # never told that there are no vehicles
    assert rows[30]["opened"].startswith("Four SEPTA vehicles on the map; updated at ")
    assert rows[135]["opened"].startswith("SEPTA's live data hasn't updated since ") and rows[299]["opened"] == rows[135]["opened"]
    assert rows[300]["opened"] == "Live transit is unavailable right now."
    # The feed again: the next request asks and gets a new file
    assert got["back"] == [200, "asked", 330]
    # The host's log: one warning for each failed asking and nothing else; the file, the source's address, why
    assert got["warned"] == [_no_feed("tv", 'the answer\'s "routes" is missing, not a list')] * 5 and got["logs"] == []
    # ... with nothing of a visitor in it (the query, a header, the address the request came to), and nothing
    # out of the source's answer either
    assert got["carried"] == ["203.0.113.77", "Elsewhereville", query], \
        "the stand-in's request did carry the visitor's headers, the host's notes and the query"
    written = "\n".join(got["warned"] + got["logs"])
    for needle in ("visitor", "203.0.113", "40.0001", "seen-by-nobody", "map.example", "No results", "Elsewhere", "Somebody", "64511"):
        assert needle not in written, needle
    # (What the stand-in's request cannot carry, a browser's name for one, is held on the script's text:
    # test_of_a_visitors_request_the_script_reads_the_address_and_the_method_and_nothing_else)


# What comes with status 200 and as JSON and is not the feed: (the feed that sends it, its answer, why the
# script says it is none). The other feed sends its good answer
NO_FEED = [
    ("tv", '{"error": "No results"}', 'the answer\'s "routes" is missing, not a list'),
    ("tv", "{}", 'the answer\'s "routes" is missing, not a list'),
    ("tv", '{"routes": {"D1": []}}', 'the answer\'s "routes" is an object, not a list'),
    ("tv", '{"routes": null}', 'the answer\'s "routes" is null, not a list'),
    ("tv", '{"routes": "none"}', 'the answer\'s "routes" is a string, not a list'),
    ("tv", "null", "the answer is null, not an object"),
    ("tv", "[]", "the answer is a list, not an object"),
    ("tv", '"Service unavailable"', "the answer is a string, not an object"),
    ("tv", "0", "the answer is a number, not an object"),
    ("tv", "false", "the answer is a boolean, not an object"),
    ("rr", '{"error": "No results"}', "the answer is an object, not a list"),
    ("rr", "{}", "the answer is an object, not a list"),
    ("rr", "null", "the answer is null, not a list"),
    ("rr", '"Service unavailable"', "the answer is a string, not a list"),
    ("rr", "7", "the answer is a number, not a list"),
]


# From 15 s on one feed (arg.source) sends arg.body with status 200 while the other sends its saved answer:
# what a copy that has an answer kept returns then, and what a data centre that has nothing kept returns
ONE_FEED_SENDS = """const c = await T.copy();
                    const good = await T.ask(c, V);
                    T.sources[arg.urls[arg.source]] = { body: arg.body };
                    await T.at(t0 + 15000);
                    const kept = await T.ask(c, V);
                    const none = await T.ask(await T.copy("two"), V);
                    return { kept: [kept.status, kept.how, kept.body === good.body], none: [none.status, none.how, none.body],
                             warned: T.warned, logs: T.logs, asked: T.asked.length };"""


@pytest.mark.parametrize("source, body, why", NO_FEED)
def test_what_is_no_feed_fails_the_asking_whichever_feed_sent_it(world, source, body, why):
    # One feed sends what is not its shape while the other sends its good answer: the asking fails as a whole
    # (a train does not vanish because the buses' feed sent an error, nor the other way round), for a copy
    # that has an answer kept and in a data centre that has none
    got = world(ONE_FEED_SENDS, source=source, body=body)
    assert got["kept"] == [200, "old", True] and got["none"] == [503, "none", '{"error":"unavailable"}\n']
    assert got["warned"] == [_no_feed(source, why)] * 2 and got["logs"] == []
    assert got["asked"] == 6, "three askings of both feeds: the first, and one for each of the two requests after it"


# Beyond the rule: an answer that has the feed's shape, with something in its lists that normalize() cannot
# read. (the feed that sends it, its answer)
UNREADABLE = [("tv", '{"routes": [null]}'), ("tv", '{"routes": [{"D1": 7}]}'), ("tv", '{"routes": [{"D1": [null]}]}'),
              ("rr", "[null]")]


@pytest.mark.parametrize("source, body", UNREADABLE)
def test_what_normalize_cannot_read_in_a_feeds_lists_fails_the_asking_as_it_did_before_the_rule(world, source, body):
    # The rule asks for the two lists and does not look into them. An entry that normalize() cannot read makes
    # it throw, as it did before there was a rule: the asking fails and the last good answer stays. The line in
    # the log is then the runtime's own, a plain line that names no address, not the warning of the rule
    got = world(ONE_FEED_SENDS, source=source, body=body)
    assert got["kept"] == [200, "old", True] and got["none"] == [503, "none", '{"error":"unavailable"}\n']
    assert got["warned"] == [] and len(got["logs"]) == 2 and got["logs"][0] == got["logs"][1]
    assert got["logs"][0].startswith("vehicles.json: TypeError: ") and "\n" not in got["logs"][0]


# Where the rule ends: answers that have the feed's outer shape and carry an error INSIDE it. (the feed that
# sends it, its answer). Made up: which shape SEPTA's errors have, nobody has seen
ERROR_INSIDE = [("tv", '{"routes": [{}], "error": "No results"}'), ("tv", '{"routes": [{"error": "No results"}]}'),
                ("tv", '{"routes": ["Service unavailable"]}'), ("rr", '[{"error": "No results"}]'), ("rr", '["No trains"]')]


@pytest.mark.parametrize("source, body", ERROR_INSIDE)
def test_where_the_rule_ends_an_error_inside_the_feeds_shape_is_read_as_a_feed_with_nobody_in_it(world, source, body):
    # WHAT THE RULE LETS THROUGH, written down so that it is known beforehand and not found out one night. The
    # rule asks for the outer shape, and normalize() passes over an entry that has no position: so an answer
    # of the feed's shape with an error inside it is a good answer of no vehicles of that feed. The file is
    # written anew with the other feed's vehicles alone, a page that is given it takes that feed's vehicles
    # away, and nothing goes to the log. Whoever tightens the rule changes this test with it
    got = world("""const c = await T.copy();
                   const before = await T.ask(c, V);
                   T.sources[arg.urls[arg.source]] = { body: arg.body };
                   await T.at(t0 + 15000);
                   const r = await T.ask(c, V);
                   const file = JSON.parse(r.body);
                   return { before: JSON.parse(before.body).vehicles.map((v) => v[0]), r: [r.status, r.how],
                            after: file.vehicles.map((v) => v[0]), fetched: file.fetched - arg.now,
                            warned: T.warned, logs: T.logs };""", source=source, body=body, now=NOW)
    other = "rr" if source == "tv" else "tv"
    assert sorted(got["before"]) == ["rr", "rr", "tv", "tv"]
    assert got["r"] == [200, "asked"] and got["fetched"] == 15 and got["after"] == [other, other]
    assert got["warned"] == [] and got["logs"] == []


def test_both_feeds_sending_what_is_no_feed_is_one_line_that_names_both(world):
    got = world("""T.sources[arg.urls.tv] = { body: "null" };
                   T.sources[arg.urls.rr] = { body: JSON.stringify({ error: "No results" }) };
                   const r = await T.ask(await T.copy(), V);
                   return { r: [r.status, r.how], warned: T.warned, logs: T.logs };""")
    assert got["r"] == [503, "none"] and got["logs"] == []
    assert got["warned"] == [_no_feed("tv", "the answer is null, not an object") + "; "
                             + f"{URLS['rr']}: no feed: the answer is an object, not a list"]
    assert "\n" not in got["warned"][0]


# Feeds with nothing in them, as at night: (TransitViewAll's answer, TrainView's answer), None for the saved
# answer with its two vehicles
EMPTY_FEEDS = [('{"routes": [{}]}', None), (None, "[]"), ('{"routes": [{}]}', "[]"), ('{"routes": []}', "[]"),
               ('{"routes": [[]]}', "[]"), ('{"routes": [{"D1": []}]}', None)]


@pytest.mark.parametrize("tv, rr", EMPTY_FEEDS)
def test_a_feed_with_nothing_in_it_is_a_good_answer_of_no_vehicles(world, tv, rr):
    # Nobody out at night: "routes" holds an empty object (or a route without a vehicle, or nothing), the list
    # of trains is empty. That is the feed's shape and a good answer: the file is written anew without those
    # vehicles, the page says how many there are, and nothing goes to the log. ("[[]]": a program that writes
    # an empty table may write it as an empty list; normalize() reads that as no vehicles too)
    got = world("""const c = await T.copy();
                   const before = await T.ask(c, V);
                   if (arg.tvNow !== null) T.sources[arg.urls.tv] = { body: arg.tvNow };
                   if (arg.rrNow !== null) T.sources[arg.urls.rr] = { body: arg.rrNow };
                   await T.at(t0 + 15000);
                   const r = await T.ask(c, V);
                   const cold = await T.ask(await T.copy("two"), V);                 // and in a data centre that has nothing kept
                   const file = JSON.parse(r.body);
                   const says = window.CORE.statusText({ fetched: file.fetched, nowS: T.now / 1000, count: file.vehicles.length, failed: false });
                   return { before: JSON.parse(before.body).vehicles.length, r: [r.status, r.how], cold: [cold.status, cold.how, cold.body === r.body],
                            file, says, warned: T.warned, logs: T.logs };""", tvNow=tv, rrNow=rr)
    assert got["before"] == 4 and got["r"] == [200, "asked"] and got["cold"] == [200, "asked", True]
    # The file is what the local feed writes for these answers at that second (the empty list in "routes" it
    # cannot read: for that, what it writes for an empty object)
    tv_read = {"routes": [{}]} if tv == '{"routes": [[]]}' else json.loads(tv) if tv else TV
    want = _vehicles(NOW + 15, tv=tv_read, rr=json.loads(rr) if rr else RR)
    assert got["file"] == want and len(want["vehicles"]) == (0 if tv and rr else 2)
    assert got["says"].startswith(("No SEPTA vehicles on the map right now" if tv and rr else "Two SEPTA vehicles on the map") + "; updated at ")
    assert got["warned"] == [] and got["logs"] == []


def test_a_weather_answer_without_a_time_does_not_replace_the_last_observation(world):
    # The original would write a record with "observed": null, from which the page draws nothing; here the
    # last good observation stays
    got = world("""const c = await T.copy();
                   const good = await T.ask(c, W);
                   T.sources[arg.urls.wx] = { body: JSON.stringify({ properties: { textDescription: "Clear" } }) };
                   await T.at(t0 + 300300);
                   const kept = await T.ask(c, W);
                   const none = await T.ask(await T.copy("two"), W);
                   return { kept, none, same: kept.body === good.body, logs: T.logs };""")
    assert (got["kept"]["status"], got["kept"]["how"], got["same"]) == (200, "old", True)
    assert (got["none"]["status"], got["none"]["how"]) == (503, "none")
    assert got["logs"] == [f"weather.json: Error: {URLS['wx']}: an answer without a time"] * 2


def test_a_failing_source_is_tried_once_in_15_s_however_many_ask(world):
    got = world("""T.sources[arg.urls.tv] = { error: "connection refused" };
                   const copies = [await T.copy("one"), await T.copy("one")];
                   const items = [];
                   for (let i = 0; i <= 300; i++) items.push({ at: t0 + i * 50, make: () => copies[i % 2].get(V) });   // 15 s, 20 a second
                   const shown = await T.arrivals(items);
                   return { status: [...new Set(shown.map((s) => s.status))], tv: T.polls(arg.urls.tv), rr: T.polls(arg.urls.rr),
                            during: shown.filter((s) => s.came < t0 + 300).map((s) => s.done - t0),
                            after: [...new Set(shown.filter((s) => s.came > t0 + 300 && s.came < t0 + 15000).map((s) => s.done - s.came))],
                            ops: T.ops.length };""")
    assert got["status"] == [503]
    assert got["tv"] == got["rr"] == [NOW * 1000, NOW * 1000 + 15000], "301 requests in 15 s: one asking, and the next when 15 s have passed"
    # Those that came while the one asking had no answer yet (at 50, 100 ... 250 ms) learned of the failure
    # at their first look, 250 ms after they came; once it is written down nobody waits at all, in the copy
    # that asked or in the other
    assert got["during"] == [300, 300, 350, 400, 450, 500] and got["after"] == [0]
    assert got["ops"] < 3 * 301, "and a request during the outage costs a look or two into the cache, not a wait"


def test_the_cache_losing_an_entry_or_failing_does_not_stop_the_answers(world):
    got = world("""const c = await T.copy();
                   const first = await T.ask(c, V);
                   T.centre("one").store.clear();                                // the host dropped both entries early
                   await T.at(t0 + 6000);
                   const fromMemory = await T.ask(c, V);
                   const askedSoFar = T.asked.length;
                   const cache = T.centre("one").cache;                          // and now the cache cannot be reached at all
                   cache.match = async () => { throw new Error("cache down"); };
                   cache.put = async () => { throw new Error("cache down"); };
                   await T.at(t0 + 15000);
                   const asked = await T.ask(c, V);
                   await T.at(t0 + 20000);
                   const kept = await T.ask(c, V);
                   return { how: [first, fromMemory, asked, kept].map((r) => [r.status, r.how]), askedSoFar, total: T.asked.length,
                            logs: T.logs };""")
    assert got["how"] == [[200, "asked"], [200, "kept"], [200, "asked"], [200, "kept"]]
    assert (got["askedSoFar"], got["total"]) == (2, 4)
    assert got["logs"] and all(line.startswith("cache: https://map.example/output/live/") and "cache down" in line for line in got["logs"])


# --- what is answered, and what is not --------------------------------------------------------------------

def test_other_addresses_reach_the_static_files_untouched(world):
    paths = ["/", "/viewer/", "/viewer/index.html", "/viewer/about", "/output/media/tiles/v1/map.json?b=1", "/output/live/",
             "/output/live", "/output/live/other.json", "/output/live/vehicles.json/", "/output/live/vehicles.jsonx",
             "/OUTPUT/LIVE/VEHICLES.JSON", "/output/live/kept/vehicles.json", "/output/live/tried/weather.json",
             "//output/live/vehicles.json", "/x/output/live/weather.json", "/constructor", "/output/live/vehicles%2Ejson"]
    got = world("""const c = await T.copy();
                   const rows = [];
                   for (const path of arg.paths) for (const method of ["GET", "HEAD", "POST"]) {
                     const request = c.request(path, { method });
                     const reply = await T.run(c.module.default.fetch(request, c.env, c.ctx));
                     rows.push([path, method, T.assets.at(-1) === request, reply === T.assetsReply]);
                   }
                   return { rows, passed: T.assets.length, asked: T.asked.length, ops: T.ops.length, timers: T.timers.length };""",
                paths=paths)
    assert len(got["rows"]) == got["passed"] == 3 * len(paths)
    assert all(same_request and same_reply for _, _, same_request, same_reply in got["rows"]), \
        "the very request goes to the static files and their very answer comes back"
    assert (got["asked"], got["ops"], got["timers"]) == (0, 0, 0), "no source, no cache, no timer for an address that is not live"


def test_head_gets_the_headers_and_no_body(world):
    got = world("""const c = await T.copy();
                   const head = await T.ask(c, V, { method: "HEAD" });           // nothing kept yet: the source is asked, as for GET
                   const get = await T.ask(c, V);
                   T.sources[arg.urls.wx] = { status: 500, body: "" };
                   const none = await T.ask(c, W, { method: "HEAD" });
                   return { head, get, none, asked: T.asked.length };""")
    assert (got["head"]["status"], got["head"]["how"], got["head"]["body"]) == (200, "asked", "")
    assert (got["get"]["status"], got["get"]["how"]) == (200, "kept") and len(got["get"]["body"]) > 100
    how = ("x-live-answer", "x-live-cache")             # how each answer came about: the two differ in that alone
    same = {k: v for k, v in got["get"]["headers"].items() if k not in how}
    assert {k: v for k, v in got["head"]["headers"].items() if k not in how} == same and len(same) == 3
    assert [got[name]["headers"]["x-live-cache"] for name in ("head", "get", "none")] == ["miss", "unread", "miss"]
    assert (got["none"]["status"], got["none"]["body"], got["none"]["headers"]["retry-after"]) == (503, "", "300")
    assert got["asked"] == 3


def test_only_get_and_head_are_answered(world):
    got = world("""const c = await T.copy();
                   const rows = [];
                   for (const path of [V, W]) for (const method of ["POST", "PUT", "DELETE", "PATCH", "OPTIONS"]) {
                     const r = await T.ask(c, path, { method, body: method === "OPTIONS" || method === "DELETE" ? undefined : "x" });
                     rows.push([r.status, r.headers.allow, r.headers["cache-control"], r.how]);
                   }
                   return { rows, asked: T.asked.length, ops: T.ops.length, passed: T.assets.length };""")
    assert got["rows"] == [[405, "GET, HEAD", "no-store", None]] * 10
    assert (got["asked"], got["ops"], got["passed"]) == (0, 0, 0)


def test_the_answers_headers_let_nobody_keep_a_copy_and_the_kept_entries_are_not_the_public_addresses(world):
    got = world("""const c = await T.copy();
                   const v = await T.ask(c, V), w = await T.ask(c, W);
                   return { v: v.headers, w: w.headers, stored: T.stored("one") };""")
    for headers in (got["v"], got["w"]):
        assert headers == {"cache-control": "no-store", "content-type": "application/json; charset=utf-8",
                           "x-content-type-options": "nosniff", "x-live-answer": "asked", "x-live-cache": "miss"}
    stored = got["stored"]
    assert V not in stored and W not in stored, "nothing is kept under an address a page asks for"
    # The lifetimes said to the cache: the last good answer five minutes / two hours, the mark of an asking 15 s / five minutes
    assert {path: e["said"] for path, e in stored.items()} == {
        "/output/live/kept/vehicles.json": "s-maxage=300", "/output/live/tried/vehicles.json": "s-maxage=15",
        "/output/live/kept/weather.json": "s-maxage=7200", "/output/live/tried/weather.json": "s-maxage=300"}
    assert stored["/output/live/tried/vehicles.json"]["value"] == {"at": NOW * 1000, "failed": False}


def test_the_handler_needs_nothing_but_the_request_and_the_static_files(world):
    # No binding, no variable, no ctx: fetch(request, env) alone answers
    got = world("""const c = await T.copy();
                   const r = await T.show(await T.run(c.module.default.fetch(c.request(V), c.env)));
                   return { status: r.status, how: r.how, exports: Object.keys(c.module).sort(), handler: Object.keys(c.module.default) };""")
    assert (got["status"], got["how"]) == (200, "asked")
    assert got["exports"] == ["__parts", "default"] and got["handler"] == ["fetch"]   # __parts is added by this test


def test_of_a_visitors_request_the_script_reads_the_address_and_the_method_and_nothing_else():
    # Held on the script's own text, because the tests' stand-in request cannot carry all that a real one does
    # (a Request made in the tests' browser drops User-Agent, Referer and Cookie): of a request the handler
    # reads the address, to tell which file is asked for, and the method. The request itself is handed to the
    # static files and to nothing else; what answers, asks the sources and writes the log is given the file's
    # entry and the origin, and no request. So nothing of a visitor can reach a source or the host's log
    for path in (TEMPLATE, SITE):
        code = "\n".join(re.sub(r"(^|\s)//.*$", "", line) for line in path.read_text().split("\n"))
        assert re.findall(r"\brequest\b(?:\.\w+)?", code) == ["request", "request.url", "request", "request.method", "request.method"], \
            f"{path.name}: the request is named as the handler's argument, for its address, for the static files and twice for its method"
        assert "  async fetch(request, env, ctx) {\n    const url = new URL(request.url);\n" in code, path.name
        assert "    if (spec === null) return env.ASSETS.fetch(request);\n" in code, path.name
        # ... and the one way on from the handler takes the entry and the origin (the scheme and the host)
        assert re.findall(r"\banswer\((.*?)\)", code) == ["spec, origin", "spec, url.origin"], path.name
        assert "arguments" not in code, f"{path.name}: the handler's arguments by another name"


# --- one source of truth -----------------------------------------------------------------------------------

def test_the_functions_equal_the_originals_on_the_saved_feeds(world):
    tv, rr = json.loads((FIX / "transitview.json").read_text()), json.loads((FIX / "trainview.json").read_text())
    cases = json.loads((REPO_ROOT / "tests" / "fixtures" / "weather" / "present_weather_cases.json").read_text())["cases"]
    got = world("""const P = (await T.copy()).parts;
                   const calls = [[arg.saved.tv, arg.saved.rr, arg.now, arg.box], [arg.saved.tv, arg.saved.rr, arg.now],
                                  [JSON.parse(arg.tv), JSON.parse(arg.rr), arg.now], [JSON.parse(arg.tv), JSON.parse(arg.rr), arg.now + 400],
                                  [null, null, arg.now], [{ routes: [{}] }, [], arg.now], [{ error: "x" }, { error: "y" }, arg.now]];
                   const pw = arg.cases.map((c) => c.map((r) => ({ rawString: r })));
                   const obs = JSON.parse(arg.obs);
                   return { mine: calls.map((c) => P.normalize(...c)), theirs: calls.map((c) => O.normalize(...c)),
                            kind: [pw.map(P.weatherKind), pw.map(O.weatherKind)],
                            thunder: [pw.map(P.weatherThunder), pw.map(O.weatherThunder)],
                            record: [P.weatherRecord(obs, arg.now), O.weatherRecord(obs, arg.now),
                                     P.weatherRecord({}, arg.now), O.weatherRecord({}, arg.now)],
                            box: [P.BOUNDS, O.BOUNDS], age: P.MAX_REPORT_AGE_S };""",
                saved={"tv": tv, "rr": rr}, now=NOW, box=SAVED_BOX, cases=[c["raw"] for c in cases])
    assert got["mine"] == got["theirs"]
    # ... and both are the local feed's: the saved answers in the box they were cut for, and Media's edited copies
    assert got["mine"][0] == live.normalize(tv, rr, NOW, SAVED_BOX) and len(got["mine"][0]["vehicles"]) > 40
    assert got["mine"][1] == {"fetched": NOW, "vehicles": []}, "left to its own box, none of Philadelphia's vehicles is kept"
    assert got["mine"][2] == _vehicles(NOW) and len(got["mine"][2]["vehicles"]) == 4
    assert got["mine"][3] == _vehicles(NOW + 400) and len(got["mine"][3]["vehicles"]) == 2, "the trolleys' reports are too old by then"
    assert got["kind"][0] == got["kind"][1] == [[c["kind"], c["intensity"]] for c in cases]
    assert got["thunder"][0] == got["thunder"][1]
    assert got["record"][0] == got["record"][1] == live.weather_record(OBS, NOW) and got["record"][2] == got["record"][3]
    assert got["box"][0] == got["box"][1] == _box() and got["age"] == live.MAX_REPORT_AGE_S


def test_site_live_js_is_what_the_script_writes_today(tmp_path, capsys):
    original, template = ORIGINAL.read_text(), TEMPLATE.read_text()
    text = maker.build(original, template)
    assert SITE.read_text() == text, "worker/site-live.js is not current: run .venv/bin/python worker/make_site_live.py"
    # The original's part stands in it byte for byte, once, and nothing of the original's bucket and cron came along
    part = maker.shared_part(original)
    assert text.count(part) == 1 and part.startswith("const TRANSITVIEW = ") and part.rstrip().endswith("}")
    for name in ("function normalize(", "function weatherKind(", "function weatherThunder(", "function weatherRecord(", "const BOUNDS = "):
        assert part.count(name) == 1 and text.count(name) == 1, name
    assert "BUCKET" not in text and "scheduled(" not in text and "pollOnce" not in text.replace("pollOnce()", "")
    # --check says so, and says the opposite when either source has changed since
    for name in (maker.ORIGINAL, maker.TEMPLATE, maker.OUT):
        (tmp_path / name).write_text((WORKER / name).read_text())
    assert maker.main(["--check"], folder=tmp_path) == 0
    (tmp_path / maker.ORIGINAL).write_text(original.replace("const MAX_REPORT_AGE_S = 300;", "const MAX_REPORT_AGE_S = 900;"))
    assert maker.main(["--check"], folder=tmp_path) == 1 and "NOT current" in capsys.readouterr().out
    assert (tmp_path / maker.OUT).read_text() == text, "--check writes nothing"
    assert maker.main([], folder=tmp_path) == 0 and "const MAX_REPORT_AGE_S = 900;" in (tmp_path / maker.OUT).read_text()
    assert maker.main(["--check"], folder=tmp_path) == 0


def test_the_script_that_writes_it_refuses_an_original_of_another_shape():
    original, template = ORIGINAL.read_text(), TEMPLATE.read_text()
    with pytest.raises(ValueError, match="expected one line starting with"):
        maker.build(original.replace("async function pollWeather(", "async function askTheWeather("), template)
    with pytest.raises(ValueError, match="expected one line starting with"):
        maker.build(original.replace("const TRANSITVIEW = ", "const TRANSIT_VIEW = "), template)
    # A request or the bucket inside the part: it is no longer a part that only computes
    moved = original.replace("function tempC(t) {", "async function getIt(env) { await env.BUCKET.get('x'); }\nfunction tempC(t) {")
    with pytest.raises(ValueError, match="only computes"):
        maker.build(moved, template)
    with pytest.raises(ValueError, match="must hold 'function normalize\\(' once"):
        maker.build(original.replace("function normalize(", "function normalise("), template)
    with pytest.raises(ValueError, match="mark line"):
        maker.build(original, template.replace(maker.MARK, "// no mark"))


def test_the_numbers_are_the_originals_and_the_pages(world):
    got = world("""const P = (await T.copy()).parts;
                   return { live: Object.fromEntries(Object.entries(P.LIVE).map(([path, s]) => [path, [s.name, s.freshMs, s.keepMs]])),
                            sources: [P.TRANSITVIEW, P.TRAINVIEW, P.WEATHER_URL], station: P.STATION,
                            times: [P.SOURCE_TIMEOUT_MS, P.HOLD_MS, P.WAIT_MS, P.WAIT_STEP_MS],
                            page: { weatherPoll: window.WX.POLL_MS, weatherStale: window.WX.STALE_S, transitStale: window.CORE.STALE_S } };""")
    assert got["live"] == {V: ["vehicles.json", 15000, 300000], W: ["weather.json", 300000, 7200000]}
    # The sources are the local feed's
    assert got["sources"] == [live.TRANSITVIEW, live.TRAINVIEW, live.WEATHER_URL] and got["station"] == live.STATION
    # A page asks as often as an answer is kept: every 15 s, every five minutes
    page_poll = int(re.search(r"^const POLL_MS = (\d+);", (VIEWER / "transit.js").read_text(), re.M).group(1))
    assert page_poll == got["live"][V][1] and got["page"]["weatherPoll"] == got["live"][W][1]
    # How long the last good answer is returned: vehicles as long as normalize() keeps a report; weather as long
    # as the page draws an observation
    assert got["live"][V][2] == live.MAX_REPORT_AGE_S * 1000 and got["live"][W][2] == got["page"]["weatherStale"] * 1000
    # The page calls a vehicles file out of date before the script stops returning it
    assert got["page"]["transitStale"] * 1000 < got["live"][V][2]
    # A source is given up well before the page asks again, and the waits are short beside that
    timeout, hold, wait, step = got["times"]
    assert timeout < page_poll and hold < page_poll - timeout and step < wait < timeout
    # A held request waits three times at most (once, and for what is left where a timer ended early), never
    # longer than the hold at a time: held for the longest and then asking a source that never answers, it is
    # still answered before the page asks again
    hold_waits = int(re.search(r"^const HOLD_WAITS = (\d+);", SITE.read_text(), re.M).group(1))
    assert hold_waits == 3 and hold_waits * hold + timeout < page_poll
    # An asking that was never carried out is given up two seconds after a source would have been: before a
    # page asks again, and long before the weather's five minutes are over
    assert "\nconst LOST_MS = SOURCE_TIMEOUT_MS + 2000;\n" in SITE.read_text() and timeout + 2000 < page_poll


def test_the_scripts_box_is_the_maps():
    if not any(live.TILES.glob("*/map.json")):
        pytest.skip("no cut of the map on this machine")
    box = json.loads(re.search(r"const BOUNDS = (\[[^\]]+\]);", SITE.read_text()).group(1))
    assert box == live.map_box()


def test_the_routes_file_sends_the_script_the_two_addresses_and_nothing_else(world):
    routes = json.loads(ROUTES.read_text())
    assert routes == {"version": 1, "include": [V, W], "exclude": []}
    got = world("return Object.keys((await T.copy()).parts.LIVE);")
    assert sorted(got) == sorted(routes["include"]), "the addresses the script answers are the ones it is sent"
    # The host's limits for this file: at least one rule, at most 100, each at most 100 characters; no wildcard
    assert 1 <= len(routes["include"]) + len(routes["exclude"]) <= 100
    assert all(len(rule) <= 100 and "*" not in rule and rule.startswith("/") for rule in routes["include"])
    # ... and they are the two the page asks for, from /viewer/
    src = (VIEWER / "viewer.js").read_text()
    feed = re.search(r'const feed = "([^"]+)";', src).group(1)
    asked = [urljoin("https://map.example/viewer/", feed + name) for name in re.findall(r"\$\{feed\}([\w.]+)", src)]
    assert sorted(asked) == [f"https://map.example{V}", f"https://map.example{W}"]


def test_one_file_that_the_host_can_take_as_it_is():
    text = SITE.read_text()
    code = "\n".join(line for line in text.split("\n") if not line.lstrip().startswith("//"))
    assert not re.search(r"^\s*import\b|\bimport\s*\(|\brequire\s*\(|\bprocess\.|\bwindow\b|\bdocument\b", code, re.M), \
        "nothing a browser or the host would have to resolve, and nothing only one of them has"
    assert re.findall(r"^export\b.*$", code, re.M) == ["export default site;"], "the only export is the handler"
    assert text.startswith("// WRITTEN BY worker/make_site_live.py")
    assert len(text.encode()) < 64 * 1024, "small beside any limit of the host"


def test_nothing_personal_in_the_files_of_the_script():
    authors = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text())["project"].get("authors", [])
    words = {w.lower() for a in authors for w in (a.get("name"), a.get("email"), (a.get("email") or "").split("@")[0]) if w}
    for path in (SITE, TEMPLATE, MAKER, ROUTES, ORIGINAL):
        low = path.read_text().lower()
        for w in words:
            assert w not in low, f"{path.name} names the author"
        assert not re.search(r"[\w.+-]+@[\w-]+\.[a-z]{2,}", low), f"{path.name}: an e-mail address"
        assert not re.search(r"/users/|/home/|/private/|\\\\users\\\\|claude\.ai|session_", low), f"{path.name}: a path of a machine or a session"
