# Training a style file for your town

The drawing step (README, step 3) works with the image model alone. A style file makes the result one look: the same greens, the same outlines and the same plain roofs in every frame. It is a small add-on model (a LoRA) for Qwen-Image-Edit-2511, taught from pairs of pictures: a render of your town, and that render redrawn as pixel art by a teacher. The teacher here is Google's Gemini 3 Pro Image.

This is how Media's style file was made in November 2026, written so that another town can follow it. The steps and the scripts are the ones Media went through. The commands below are written for a town the scripts do not know. Media's own were the same scripts, with its settings written into the code. The options that stand in for those settings are tested on a made-up town, and no second real town has been trained. What else was not tried is at the end.

## What it cost for Media

| Step | What was bought | Cost |
|---|---|---|
| 1. The look | 10 teacher pictures, in three tries | $1.34 |
| 2 and 3. The set | 185 teacher calls for 144 views; 116 pairs kept | $24.79 |
| 4. Training | 2,000 steps on one H100, 96 minutes | $6.74 |
| 5. The first drawing with the style | the town's 28 frames | $0.57 |
| | | about $33 |

The scripts count with $0.134 a teacher picture and $3.95 an hour of H100 at Modal; the training's figure is what Modal metered. Prices change. From the first call for the set to the first drawing with the style took about six hours, most of it the set and the look at every pair.

## Before you start

- **Renders of your area** (README, steps 1 and 2). Every script takes the area from `PM_AREA`, so set it in every shell you work in: `export PM_AREA=<area>`. Without it every script works on Media.
- **The README's commands are written for Media.** For another area `scripts/16_build_tiles.py` also needs `--name <map>`, the folder the map's tiles go to (`output/<map>/tiles/`). The rail step (`scripts/10c_repaint_rails.py` and `--stage rails`) is only for an area whose file sets `"rail_paint"`; without it the last stage is `water`, which is what `--stage` takes when nothing is said.
- **A Modal account**, with the drawing app deployed and the base weights downloaded once, as any drawing needs (README, step 3).
- **A Gemini API key** in `.env`: copy `.env.example` to `.env` and put the key after `GEMINI_API_KEY=`. Its project needs billing switched on, because a free key's quota for this model is 0.
- **An area file that keeps the teacher's water**: `"repaint_river": false`, as `config/media_borough.json` has. Without it the set's builder expects every frame redrawn and its river repainted first, which is Pixel Philly's way for a city on a river. Its dry run says which applies.
- **A scene in one piece.** The set's builder renders its shifted views and its quarters from the area's scene, and it does that only for an area whose scene is one file, as a town's is. An area rendered in several tiles gets its frames alone (`--kinds lattice`).
- **A decision that is yours.** `src/pixelmedia/gemini.py` notes that the Gemini API terms bar using the service "to develop models that compete with the Services". Read the terms and decide for your own use before a style is taught from Gemini's pictures.

The two teacher scripts and the training script each have a `--dry-run` that prints what would be sent and what it would cost, and sends nothing. Read it before each paid run.

## 1. Settle the look on a few frames

Send a handful of frames to the teacher with a prompt from `prompts/`, and look at what comes back beside the renders in `output/<area>/renders/`.

```bash
uv run python scripts/07_redraw.py --prompt redraw_v5 --frames frame_02_02 frame_03_02 --dry-run
uv run python scripts/07_redraw.py --prompt redraw_v5 --frames frame_02_02 frame_03_02
```

Frames are named by column and row; take a few of your own. The pictures go to `output/<area>/redraws/<prompt>/`, one folder per prompt, so that two wordings can be compared side by side. To change the look, copy `prompts/redraw_v5.txt` under a new name, edit it, and pass that name to `--prompt`. Keep its `{water_sentence}` line: the scripts fill it in for each picture.

`redraw_v5` is the wording Media settled on in its third try. It is Pixel Philly's wording (`redraw_v3`) with a few additions: the greens are named by colour, every tree is redrawn with an outline, roofs keep the render's colour and greys stay grey. Pictures made here with the prompt you settle on are taken up by the set in the next step and are not paid for twice, unless their frame is one you then hold out.

## 2. Build the set

First choose three or four frames to hold out: frames that between them show what your town is made of, and not the ones step 1 sent. The set's builder never sends them to the teacher, no view that touches them goes into the set, and the trainer draws them while it learns, so they show the style on ground it was never taught. Each one costs the set the views that touch it. Media held out 4 of its 28 frames, and 60 of its 204 views went with them.

```bash
SET=(--prompt redraw_v5 --qa copy --held-out frame_04_02 frame_06_04 frame_03_05)
uv run python scripts/13_build_trainset.py "${SET[@]}" --dry-run
uv run python scripts/13_build_trainset.py "${SET[@]}" --max-calls 160
```

An area that is not written into the script's `PROFILES` needs `--prompt` and `--held-out` on every call, so the same options go on each command of this script. `SET` holds them here.

The set is made of three kinds of view, all 1,024 px: the frames themselves (24 for Media), views shifted by half a frame (24), and the four quarters of each frame rendered at twice the detail (96). On a quarter the teacher redraws more and copies less. A shifted view or a quarter that is more than 85% water is left out.

`--qa copy` is the rule Media used. A picture passes when it sits on its render (a shift of at most 2 px), is not a copy of it (at most 20% copied) and has the frame's size. A picture that fails is sent once more; a second failure is kept in `rejected/` with the reason. The run can be stopped and started again, and finished views are skipped. It writes `output/<area>/trainset/`: `control/` (the renders), `target/` (the teacher's pictures), `manifest.jsonl`, `plan.json` and contact sheets in `sheets/`.

## 3. Look at every pair

The contact sheets in `output/<area>/trainset/sheets/` show every pair, render beside picture, the most-flagged first. Look at all of them. The rule measures whether a picture sits on its render, not whether it is right.

In Media's set the teacher misread about a third of the views: bare lots and bare earth drawn as lawn, roof colours changed, courts and the railway drawn as something else, small ground features dropped (a ball field's infield). Of 144 pairs, 71 were clean at first look. 42 were sent again, and 21 of those were kept. Of the other 31, 24 were kept as they were and 7 were dropped. That left 116; 28 were dropped in all.

```bash
uv run python scripts/13_build_trainset.py "${SET[@]}" --strike <id> <id> --reason "bare lot drawn as lawn"
uv run python scripts/13_build_trainset.py "${SET[@]}" --redo <id> <id> --reason "roof colours changed"
uv run python scripts/13_build_trainset.py "${SET[@]}" --sheets
```

`--strike` drops pairs and costs nothing. `--redo` sends their views again, and each is a paid call; with `--prompt <name>` after `"${SET[@]}"` it sends them with another wording. `--sheets` only builds the sheets again.

## 4. Train

```bash
uv run modal deploy gpu/train_app.py
uv run python scripts/14_train_lora.py prepare --profile area --dry-run
uv run python scripts/14_train_lora.py prepare --profile area
uv run python scripts/14_train_lora.py start --profile area --dry-run
uv run python scripts/14_train_lora.py start --profile area
uv run python scripts/14_train_lora.py status --profile area
uv run python scripts/14_train_lora.py fetch --profile area
```

`--profile area` is the area `PM_AREA` picks, and each command first says which area it took. For a town the script has no profile for, it makes the names from the area's own, exactly as its file is named (`config/<area>.json`):

- the run, `qe2511_<area>_r16_v1`, which is also the style file's name;
- the caption every pair is taught with, `Redraw this render as isometric pixel art in the pixel <area> style.` The drawing in step 5 must be given the same words, letter for letter. `prepare` prints them and keeps them in `output/lora/<run>/prepared.json`;
- the sample frames: the first three the set held out, in the lattice's order (row by row), whatever order they were typed in. `--samples` names others.

On Media, `--profile area` is `--profile media`.

`prepare` copies the pairs into one folder and uploads it to your Modal Volume. It refuses a set whose pairs were drawn with two prompt versions unless it is given `--mixed-prompts` (Media's set: 95 pairs of the first prompt, 21 of a second). `start` says what the run will cost and where the file will live, checks the upload on a CPU, launches the job and returns. The job runs on Modal whether or not your machine stays awake. `fetch` copies the checkpoints and the sample pictures into `output/lora/<run>/` and writes the run's GPU time into `output/gpu_runs.jsonl`.

What the trainer is told is Pixel Philly's settings, unchanged: rank 16, 2,000 steps, a learning rate of 1e-4, the pairs at 768 and 1,024 px, a checkpoint every 250 steps and pictures of the sample frames every 500.

What a run can cost is bounded. The job stops itself after 3 hours and nothing starts it again, and `start` refuses to launch the same run twice (`--again` goes on with a run that failed). A second style of the same town is trained under a name of its own: add `--run-name <name>` to every command of it. It gets files of its own everywhere, and nothing of the first style is replaced.

The sample pictures are a rough guide only. The trainer draws them in 30 steps without the Lightning add-on that the drawing step uses, so a style is judged by a drawing.

## 5. Draw with the style

Wait until `status` says that the finished style file is there. A drawing launched before that fails when it loads the file, after the GPU's start-up is paid for. This step has no `--dry-run`.

```bash
uv run python scripts/15_joint_sample.py --full --volume --windows inside --name <drawing> \
    --style /runs/lora/qe2511_<area>_r16_v1/qe2511_<area>_r16_v1.safetensors \
    --prompt-text "Redraw this render as isometric pixel art in the pixel <area> style."
uv run python scripts/15_joint_sample.py --collect --name <drawing>
uv run python scripts/15b_first_look.py --name <drawing>
```

`--style` is the file's path in the Modal Volume, which `start` printed. A checkpoint lies beside the finished file with its step in the name (`..._000001500.safetensors`). `--style-scale` turns the style down from 1.0. Media's map is the finished file at 1.0.

From here the README's steps 4 to 7 go on as for any drawing, with the two differences for another area that stand under "Before you start".

## 6. Say how the style was made

`scripts/16_build_tiles.py` copies the drawing's record (model, style file, prompt) into the version's `map.json`, and the About page prints it. Say in words as well how the style was taught, in your README and on your About page, so that anyone who reuses the map or the style knows. Media's do.

## What we learned

- **Say how to draw, never what to draw.** A stricter prompt for the second round named things, and the teacher then drew what the words named: rails on a stream, a ball field on tennis courts.
- **A colour named close to the render's own invites a copy.** With a green near the render's, a wood came back 56% copied. The copy rule exists for this.
- **The teacher drops small things from one call to the next**, so every picture has to be looked at, the redone ones too.
- **Keep water out of the caption.** Pixel Philly found that naming water in the prompt made the model paint a river where there was none, so the caption is one fixed sentence and the style learns water from the pictures.
- **What the render does not show, the style cannot draw.** The model drew Media's trolley tracks as a road until the tracks were painted into the render (`"rail_paint": true` in the area file).

## What was not tried

- **A second real town.** The steps were run for Media only. The `area` profile is tested on a made-up town (`tests/test_train_lora.py`), not trained on another real one.
- **Media's style file on another town's renders.**
- **Other settings**: another rank, more or fewer steps, a larger or a smaller set.
- **A style with no Gemini picture in its set.** Pixel Philly trained one (`--profile clean`, `scripts/23_build_clean_trainset.py`), and its changelog records that it drew worse than the model with no style at all.
