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

  T.reset = (startMs) => {
    Object.assign(T, { now: startMs, timers: [], seq: 0, busy: 0, activity: 0, asked: [], stray: [], sources: {},
                       assets: [], logs: [], waited: [], centres: {}, ops: [], cancelled: 0, assetsReply: null });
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
      Date: { now: () => T.now, parse: (s) => RealDate.parse(s) },
      setTimeout: T.setTimeout, clearTimeout: T.clearTimeout,
      console: { log: (...words) => { T.logs.push(words.map(String).join(" ")); } },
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
    # one fires a millisecond early, the request finds its own mark still standing (it has an answer, so it
    # is not a mark that was never carried out) and SEPTA is not asked before the 15 s are over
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
