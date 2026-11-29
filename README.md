# Pixel Media

Pixel Media is an isometric pixel-art map of Media Borough, the seat of Delaware County, Pennsylvania, built on [Pixel Philly](https://github.com/sstirling/pixel-philly), Stephen Stirling's map of Philadelphia. See it at [media.cbetz.com](https://media.cbetz.com) (map version `v1`). The map is 28 frames of 1,024 pixels on a canvas of 8,192 by 5,120, at about 0.3 metres of ground per pixel, drawn from a 3D model that is built from public data. SEPTA's trolley, buses and trains move on it from live reports, and rain or snow falls on it when it falls at Philadelphia International Airport. A click on a public place, or its name in the search box, shows the place's outline and a small card; a click on a home shows nothing. The site is static files and one small function; its pages load no analytics or tracking script and set no cookies.

**The map is an AI-generated illustration, not a survey.** Buildings, streets and water come from public data, but an image model drew every pixel, and it can invent, move or leave out details. Do not use it to find a property line, plan a route or make any decision that matters. The [About page](viewer/about.html) says what else to keep in mind.

## Built on Pixel Philly

Pixel Media is a port of [Pixel Philly](https://github.com/sstirling/pixel-philly) by Stephen Stirling (MIT licence), an isometric pixel-art map of Philadelphia. The code, the camera and the method (a 3D model from public data, rendered and then redrawn as pixel art) come from that project, which in turn credits [isometric-nyc](https://github.com/cannoneyed/isometric-nyc) and [tiny.london](https://tiny.london). The first 23 commits of this repository are Pixel Philly's own history; the commits by `cbetz` after them are the port.

What the port added, for a town without Philadelphia's records:

- **Data.** Building outlines merged from three open sources (`scripts/01_fetch_buildings.py`, `scripts/01b_merge_footprints.py`), the state's 2021 aerial photographs, the 2024 LiDAR, land cover, and land-use, zoning and structure layers in place of property records (`scripts/04f_fetch_property.py`; no owner, sale or tax field is requested). Every download is logged in `data/raw/MANIFEST.json` with its query, licence and credit.
- **Scene.** Roof shapes from LiDAR (`src/pixelmedia/roofs.py`), walls and windows typical of each building's type (`src/pixelmedia/facade_attrs.py`), trees from the LiDAR canopy, and a ground photo corrected step by step: roof lean, cast shadows, tone, lawns, painted water, painted rail and trolley tracks. Each step is cached under a key that follows its code and its data.
- **Drawing.** Window layouts for a small map with a ragged edge (`scripts/15_joint_sample.py --windows inside` and `--windows context`), a first look at every drawing (`scripts/15b_first_look.py`), and the tools to train a style file for the town.
- **After the drawing, by rules and without a model.** A water step that keeps the model's water and repaints only what a drawing lost (`scripts/10_repaint_water.py`), and a rail step that continues the trolley's rails on State Street where a drawing stopped (`scripts/10c_repaint_rails.py`).
- **Viewer.** Address search through the U.S. Census Bureau's geocoder, this town's vehicles (the State Street trolley and the bus that runs for it, the buses, Media/Wawa trains at the station), and pixel art that stays crisp at exactly 1:1.
- **Places.** Public places that answer to a click or to their name (`viewer/places.js`). Which places is a list kept by hand (`config/media_places.json`); `scripts/36b_build_places.py` works out, for one version of the map, the pixels that are each place's own. Nothing is drawn until a visitor asks, a home never answers, and a listed building in which open data counts dwellings answers only on the owner's dated word (`config/media_places_notes.toml`).
- **Site.** One on-demand function for the two live files (`worker/site-live.js`), and a script that assembles and checks the folder that is uploaded (`scripts/45_build_site.py`).
- **Tests** for all of it (`tests/`, 105 files).

Left out of the port: Pixel Philly's neighbourhood prints page, its data snapshot download and its visit counter.

## The drawing step

The image model is Qwen-Image-Edit-2511 with the 8-step Lightning add-on (both Apache 2.0, pinned in `gpu/modal_app.py`), run on rented GPUs through Modal. The pixel-art look comes from a style file: a small add-on model (a LoRA) trained for this town with `scripts/14_train_lora.py --profile media`, on pairs of the borough's own renders and redraws of them made by Google's Gemini 3 Pro Image (`scripts/13_build_trainset.py`). `src/pixelmedia/gemini.py` notes that the Gemini API terms bar using the service "to develop models that compete with the Services"; it is said here so that anyone who reuses the map or the style knows how the style was made. [`docs/training.md`](docs/training.md) walks through training a style file for another town, with what each step cost here. How a copy of the map was drawn (run, model, style file, prompt) is recorded with its tiles and shown on its About page.

## How the map is made, in outline

```bash
uv sync --python 3.12 --group dev --group gpu    # creates .venv with the test and GPU tools
uv run playwright install chromium               # the headless browser that renders the scene and runs the page tests
```

The area is `config/media_borough.json`. The `PM_AREA` environment variable picks another one; without it every script works on Media.

1. **Data, scene, render and checks.** The region runner runs the numbered scripts in order and can be run again after any stop: the downloads this area needs (among `01` to `04s`), the scene (`05_build_scene.py`), the colour and mask renders (`06_render.py`), the alignment check (`09_check_alignment.py`) and the QA scan (`18_qa_scan.py`). The downloads come to a little under 2 GB, most of it LiDAR.

   ```bash
   uv run python scripts/22_run_region.py media_borough --plan              # lists the steps and what is done; runs nothing
   uv run python scripts/22_run_region.py media_borough --stop-before-gpu
   ```

2. **A look at the 3D render**, before anything is drawn:

   ```bash
   uv run python scripts/16_build_tiles.py --stage render --force
   uv run python -m http.server 8000 --bind 127.0.0.1    # then open http://127.0.0.1:8000/viewer/?area=media&v=r1
   ```

3. **The drawing.** This step buys GPU time: it needs a Modal account, `gpu/modal_app.py` deployed and its weights downloaded once (`uv run modal run gpu/modal_app.py::download_weights`).

   ```bash
   uv run python scripts/15_joint_sample.py --full --volume --windows inside --name <run> --prompt-text "<prompt>" [--style <style file>]
   uv run python scripts/15_joint_sample.py --collect --name <run>
   uv run python scripts/15b_first_look.py --name <run>    # does it sit on the render, does a border show, was every frame drawn
   ```

4. **After the drawing**, the water and the rails:

   ```bash
   uv run python scripts/10_repaint_water.py --prompt <run> --invented-water fix
   uv run python scripts/10c_repaint_rails.py --prompt <run>
   ```

5. **Tiles.** A finished version is cut once and frozen; it is never built again.

   ```bash
   uv run python scripts/16_build_tiles.py --prompt <run> --stage rails --version v1
   uv run python scripts/26_freeze_map.py --version v1 --run <run>
   ```

6. **The vehicle layer's files**: SEPTA's timetable, the route lines, the building masks that vehicles pass behind, and the sprites.

   ```bash
   uv run python scripts/04r_fetch_transit.py
   uv run python scripts/35_build_transit.py --version v1
   uv run python scripts/36_build_occlusion.py --version v1
   uv run python scripts/37_vehicle_sprites.py
   ```

7. **The places** that answer to a click or to their name, for one version of the map:

   ```bash
   uv run python scripts/36b_build_places.py --version v1
   ```

Each script's first lines say what it reads, what it writes and why. Media's downloads and everything generated from them are not in git: of `data/raw/` git keeps only `MANIFEST.json`, and Media's scene files in `data/processed/` and all of `output/` are left out.

## The site: static pages and one function

- **Pages.** `viewer/` is plain JavaScript modules and OpenSeadragon, with no framework and no bundler: `index.html` and `viewer.js` (the map), `transit.js` and `transit_core.js` (the vehicles), `weather.js`, `geocode.js` (address search), `places.js` (the places) and `about.html`. The pages find a map by relative path (`output/media/tiles/<version>/map.json`), so once a map is built, `python -m http.server` in the repository's folder shows it.
- **Live files.** While its tab is in front, the map page asks its own server for `output/live/vehicles.json` every 15 seconds and for `output/live/weather.json` every five minutes. On the site, `worker/site-live.js` answers those two addresses and no other (`worker/site-routes.json`). It returns the answer it has kept while that is younger than 15 seconds (vehicles) or five minutes (weather); otherwise it asks SEPTA's TransitView and TrainView feeds, or the National Weather Service's latest observation at Philadelphia International Airport, once, and keeps the new answer in the host's cache. Nothing runs on a timer and nothing is stored: with no map open, nobody is asked.
- **On your own machine** `scripts/38_live_feed.py` writes the same two files while it runs, and `scripts/38b_live_replay.py` writes made-up vehicles and asks nobody.
- **The function is generated.** `worker/make_site_live.py` copies the normalising code of Pixel Philly's feed (`worker/septa-live.js`) into `worker/site-live.template.js` and writes `worker/site-live.js`; a test fails when that file is not current.
- **Assembly.** `scripts/45_build_site.py --version v1 --site-url https://<host> --out <a folder outside the repository>` puts together exactly what is uploaded: the pages, one frozen version's tiles, the vehicle layer's files, the places file, the function as `_worker.js` with its `_routes.json`, and the host's files (`_headers`, `_redirects`, `404.html`, `robots.txt`, the licence text). It then checks the folder: the file list, every address the pages can ask for, no e-mail address, no local path, no data hidden in a picture. It uploads nothing; it prints the commands for a Cloudflare Pages direct upload.

## Tests

```bash
uv run pytest
```

The page tests open the real pages, and run the live function, in headless Chromium. The sampler's tests need the `gpu` group (PyTorch on a CPU). Some tests read the borough's downloaded data or a built map and skip when those are not on disk.

## Data sources and credit

The credits are not a list kept by hand. `scripts/16_build_tiles.py` writes them into each version's `map.json` from `data/raw/MANIFEST.json`, and the map's credits panel and its About page print them with the terms recorded at download. For the borough:

- Aerial imagery: Pennsylvania Emergency Management Agency (PEMA) orthoimagery, 2021, via PASDA
- Lidar: U.S. Geological Survey 3D Elevation Program (2024), via PASDA
- Building footprints: Microsoft GlobalMLBuildingFootprints (CDLA-Permissive-2.0)
- Building outlines and land use: Delaware Valley Regional Planning Commission (DVRPC; DVRPC Data License)
- Zoning: Delaware County, Pennsylvania, via PASDA
- Land cover: U.S. EPA EnviroAtlas (2022)
- Hydrography: U.S. Geological Survey, National Hydrography Dataset
- Protected areas: U.S. Geological Survey Gap Analysis Project, PAD-US 4.1
- Wetlands: U.S. Fish and Wildlife Service, National Wetlands Inventory
- Borough boundary: U.S. Census Bureau
- U.S. Army Corps of Engineers, National Structure Inventory 2026
- USA Structures: ORNL; FEMA Geospatial Response Office (CC BY 4.0)
- Streets, rail, parks, pools and the lines between attached buildings: © OpenStreetMap contributors (ODbL 1.0)

Live vehicles: positions and routes from SEPTA. Weather: National Weather Service, as reported at Philadelphia International Airport. Address search: the U.S. Census Bureau's geocoder; what a search sends is on the About page.

Pixel Media is not affiliated with Media Borough, Delaware County or any of the data providers.

## Licence

MIT, see [`LICENSE`](LICENSE): copyright 2026 Stephen Stirling for Pixel Philly, the original work, and copyright 2026 cbetz for the changes and additions made for Pixel Media. The vendored OpenSeadragon (BSD 3-Clause) and three.js (MIT) keep their own licences, which lie next to each library. Data, and the map drawn from it, keep their sources' terms. [`NOTICE`](NOTICE) lists both.

## What in this repository still describes Pixel Philly

`CHANGELOG.md` below its first section, `docs/history.md`, `docs/building_age_styles.md` and `data/README.md` are Pixel Philly's texts about Philadelphia, kept as the record of how the method was developed. Commands in them use that project's names (`PP_AREA`, `src/pixelphilly/`, `scripts/00_get_data.py`) and do not run here as written.

Pixel Philly's Philadelphia data is still here as well: its area files under `config/` (every area but `media_borough.json`, with `config/retired/` and `config/flyover/`), reviewed lists such as `config/vessels.json`, `config/golf.json` and the two bridge lists, the scene and QA files of its areas in `data/processed/` (109 files) and `data/landmarks/manifest.json`. Some tests still load these files (`tests/test_area.py`, for one); Media's map is not built from them.
