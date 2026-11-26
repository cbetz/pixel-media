"""Write worker/site-live.js, the one script of the published site, from the
two files it is made of.

worker/septa-live.js is the original project's feed: its normalize(),
weatherKind(), weatherRecord(), its constants and the map's box are what the
tests hold to scripts/38_live_feed.py. The published site does not run that
file (it is a cron feed that writes into a bucket); it runs a script that
answers two addresses on demand, worker/site-live.template.js. So that the
functions and the box exist once, this script copies them: the lines of
septa-live.js from "const TRANSITVIEW" up to the line before "async function
pollWeather", unchanged, go into the template where its mark stands, and the
result is site-live.js. Nothing else is done to either text.

site-live.js is kept in the repository, because the site is assembled from
it as it is (to <site>/_worker.js). tests/test_site_live.py fails when it is
not what this script would write today: after a change to septa-live.js or
to the template, run this script again.

Usage: .venv/bin/python worker/make_site_live.py          write worker/site-live.js
       .venv/bin/python worker/make_site_live.py --check  say whether it is current, write nothing
"""

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ORIGINAL = "septa-live.js"
TEMPLATE = "site-live.template.js"
OUT = "site-live.js"
FIRST = "const TRANSITVIEW = "            # the copied part begins with this line
AFTER = "async function pollWeather("     # and ends before this one: from here on the original writes into its bucket
MARK = "// @@ worker/septa-live.js's part is put here by worker/make_site_live.py @@"
HEAD = ("// WRITTEN BY worker/make_site_live.py from worker/site-live.template.js and worker/septa-live.js.\n"
        "// Change those two and run it again; a change made here is lost, and tests/test_site_live.py fails on it.\n"
        "//\n")
BEGIN = ("// >>> From worker/septa-live.js, unchanged: its lines from \"const TRANSITVIEW\" to the one before\n"
         "// \"async function pollWeather\". POLLS_PER_RUN is its cron's and is not used below: here one asking is one poll.\n")
END = "// <<< End of the part from worker/septa-live.js.\n"


def shared_part(original: str) -> str:
    """The original's lines that the site's script shares: its addresses, the
    map's box, its constants and its pure functions. ValueError when the two
    lines that bound the part are not there exactly once and in that order,
    or when the part does anything but compute (an import, an export, a
    request, the bucket): the original has then changed shape, and what to
    copy has to be decided anew by a person."""
    lines = original.split("\n")
    first = [i for i, line in enumerate(lines) if line.startswith(FIRST)]
    after = [i for i, line in enumerate(lines) if line.startswith(AFTER)]
    if len(first) != 1 or len(after) != 1 or after[0] <= first[0]:
        raise ValueError(f"{ORIGINAL}: expected one line starting with {FIRST!r} and, below it, one starting with "
                         f"{AFTER!r}; found {len(first)} and {len(after)}")
    part = "\n".join(lines[first[0]:after[0]]).rstrip("\n")
    for word in ("import ", "export ", "fetch(", "env.", "await ", "caches"):
        if word in part:
            raise ValueError(f"{ORIGINAL}: the part to copy holds {word!r}; it was a part that only computes")
    for name in ("function normalize(", "function weatherKind(", "function weatherRecord(", "const BOUNDS = "):
        if part.count(name) != 1:
            raise ValueError(f"{ORIGINAL}: the part to copy must hold {name!r} once")
    return part


def build(original: str, template: str) -> str:
    """The text of site-live.js for these two texts."""
    if template.count(MARK + "\n") != 1 or f"\n{MARK}\n" not in template:
        raise ValueError(f"{TEMPLATE}: the mark line must stand there once, on a line of its own")
    return HEAD + template.replace(MARK + "\n", BEGIN + shared_part(original) + "\n" + END)


def main(argv=None, folder: Path = HERE) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="say whether site-live.js is current; write nothing")
    args = ap.parse_args(argv)
    text = build((folder / ORIGINAL).read_text(), (folder / TEMPLATE).read_text())
    out = folder / OUT
    current = out.exists() and out.read_text() == text
    if args.check:
        print(f"{out}: {'current' if current else 'NOT current: run worker/make_site_live.py'}")
        return 0 if current else 1
    if not current:
        out.write_text(text)
    print(f"{out}: {'already current' if current else 'written'} ({len(text.encode())} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
