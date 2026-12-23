# Guide

Everything about using the project, from how the duck learns to how a new duck is made, trained, kept and tested. The README has the short version; notes for working on the code are in `docs/code_reference.md`.

All commands run from the project folder and start with `.venv/Scripts/python`. Type them in PowerShell or Git Bash; the old cmd.exe window does not understand the forward slashes.

## Contents

- [How the duck learns](#how-the-duck-learns): the duck, its senses, its brain, the floor, the score, the exam
- [Worlds and bodies](#worlds-and-bodies): the JSON files that set what is asked of him and what he is made of
- [Making a new duck](#making-a-new-duck): the catalogue, from a new recipe to a kept brain
- [Training](#training): the training command, its options, and what to do when progress stalls
- [Watching and judging](#watching-and-judging): the dashboard, the walking test, the live viewers and videos
- [Testing a kept duck](#testing-a-kept-duck): challenges he never trained for, and the joint explorer
- [Where things are](#where-things-are): the folders, what is in git, and keeping it tidy
- [Ideas for later](#ideas-for-later)

## How the duck learns

### The duck

Diego, a 3D duck in the MuJoCo physics engine (`duck/assets/duck.xml`): a long body, legs set far back, a bendy neck, a head and beak, folded wings and webbed feet. It weighs 1.53 kg and stands 25 cm tall. It has 12 motors: two in the neck, and in each leg a hip swing, a hip side, a knee, an ankle and toes. The wings are fixed to the body. The standard motors are position motors with limited strength, so falling and struggling are real. From Duck 4 on the duck has force motors instead: the brain sets each joint's force directly (see Worlds and bodies). Open `docs/duck_joints.html` in a browser to drag each joint and see its range and strength.

### Its senses

Before every move the duck senses 39 numbers: its height, how far it has drifted sideways, its tilt, how fast it moves and turns, the angle and speed of each of its 12 joints, whether each foot touches the ground, and the speed it is asked to walk at. It is blind: it feels the floor only through its feet and joints.

### Its brain

A small neural network (two layers of 256 cells) chooses the 12 motor commands 50 times per second (100 times for Duck 4.2, whose body has faster reflexes). It learns by trial and error with PPO (reinforcement learning, from the Stable-Baselines3 library). While learning it adds a random wobble to its moves to try new things; at the exam and when it is filmed, the wobble is off.

The brain is left/right symmetric (the "NET" method of Abdolhosseini and others, 2019): it always answers a mirrored situation with the mirrored command, so the duck learns to walk once instead of once for each leg. The mirror table is in `duck/mirror.py` and the brain in `duck/symmetric_policy.py`.

### The floor

From Duck 3 on, every training attempt gets a freshly drawn cobblestone floor: rolling bumps with square 6 cm stones on top, at a random height from flat up to the most (1 cm for Duck 3, 3 cm for Duck 3.1's first run and 4 cm for its second). A height of exactly 0 is the old flat floor. Duck 3.2, Duck 3.3 and the Duck 4 family, which learn to run, train on the flat floor. How tall the stones get is part of the duck's world (see Worlds and bodies), and 0 means flat. `MAX_ROUGHNESS` is the tallest floor the model holds (4 cm); stone heights are a share of it, so raising it keeps lower floors the same to a few billionths of a metre. On tall stones even that can change single attempts: after the raise from 3 cm, Duck 3.1's 3 cm walking test gives 6 of 10 instead of 7. The cobblestones stay available for later ducks and for the tests. The floor code is in `duck/floor.py`.

### How it is scored

Every attempt asks for a random speed from the world's speed range: 0.2 to 0.7 m/s for the walking ducks (Duck 3.1 included), 0.2 to 1.5 m/s for Duck 3.2, and up to 9.5 m/s for Duck 4.2. On each of the 50 steps per second the duck earns (the weights below are the walking worlds'; each world sets its own):

- **Forward:** 3 points per m/s of forward speed, at most at the asked speed. Going faster loses points the same way as going slower: the reward is 3 x (target - |speed - target|).
- **Staying up:** 0.2 points.
- **Energy:** minus 1.5 points for every joule its motors spend. This is what makes stepping win over hopping or lunging.
- **Drift:** minus 0.5 points per metre away from the straight line.

A body that decides more often (Duck 4.2: 100 times a second) earns each part in proportion to its shorter step, so points per second stay the same.

The running worlds of Duck 4 and later change this recipe: motor work costs nothing (energy 0), and resting a joint on its end stop costs points instead (see Worlds and bodies). Duck 4.2's newest worlds also add a sprinter's start and a speed balance (also explained there).

An attempt ends after 20 seconds, or earlier if the duck falls (its body drops below 60% of its standing height or tips more than about 50 degrees). Standing still for 20 seconds scores only about 200.

### The exam

Training scores jump around because of the wobble and the random speeds, so training also gives the brain a fixed, noise-free exam: at the start, every 250,000 steps and at the end. It always uses the same attempts (seeds from 1000, each its own start), and the asked speeds are 12 speeds spread evenly across the training range (at 0.2 to 0.7 m/s: 0.20, 0.25 and so on up to 0.70), so the exam covers the same speeds as training. Before Duck 3.2's second run, each attempt's seed drew a random speed instead. The exam follows the duck's world, so it always matches training:

- **A world with stones (from Duck 3.1's second run):** 24 attempts (seeds 1000 to 1023) with floor heights spread evenly from flat up to the most (at 4 cm: 0, 0.17 cm, 0.35 cm and so on up to 4 cm). It is reported in two halves of 12: the **lower** stones (flat to about 1.9 cm) and the **taller** stones (about 2.1 to 4 cm), and the score is the average of all 24. Each half asks for all 12 speeds once, in a mixed order, so the tallest stones do not always get the fastest speed.
- **A flat world (Duck 3.2):** 12 attempts on the flat floor.
- **Extras:** a world's rocks or backpack are on in every exam attempt, each attempt's seed fixing where the rocks come from.
- **Older exams** (Duck 3 and Duck 3.1's first run) had a **flat** part of 12 attempts and a **rough** part of the same 12 attempts on stones climbing up to the most height (Duck 3 used the full 1 cm for all 12). Their logs keep those columns, so scores from different exams cannot be compared.

The exam score is the average of the two parts; the falls are added up, out of 24. The best possible score depends on the world. In the walking worlds (0.2 to 0.7 m/s) it is about 1,150, which would need walking at exactly the asked speed with no energy at all, and a realistic best is around 1,045. Faster worlds allow far higher scores (Duck 4.2 scored about 9,000 in the 0.2 to 6 m/s world), and the speed balance worlds divide the points again. So scores only compare within one world.

### What counts as walking

The walking test (`duck.evaluate`) asks for 0.4 m/s in 10 attempts of 20 seconds. The duck walks if at least 8 attempts finish without falling, at an average speed of at least 0.2 m/s, and within 0.5 m of the straight line.

The attempts use seeds 0 to 9 by default, the same floors and starts every time, so a brain always gets the same result. To try new ones, pass `--seed` (the first seed; the others count up from it) and `--attempts` (more than 10 also works; the duck then needs 8 in 10 of them). For example, Duck 3.1 on 30 new layouts of 3 cm stones: `.venv/Scripts/python -m duck.evaluate duck_catalogue/duck_03_1/brain --roughness 0.03 --seed 200 --attempts 30`.

## Worlds and bodies

A duck is three things: its **brain**, its **body** and the **world** it learns in. Brains live in the catalogue; worlds and bodies are small files, so trying a new combination never means editing code.

- **A world** (`worlds/<name>.json`) is everything around the duck and everything asked of him: the floor (how tall the stones get, 0 for flat), the speeds asked for, the reward weights, and extras that happen to him. The extras are `rocks` (a stone ball thrown at him: its mass in kg, how often and how fast), `backpack` (a box on his back: its mass in kg), `speed_ramp` and `speed_balance` (both below). The exam follows the world. The world files fall into a few families, and each file's `description` and `notes` say what it is for:
  - `flat_walking`, `stones_up_to_1cm`, `stones_up_to_3cm` and `stones_up_to_4cm`: walking at 0.2 to 0.7 m/s, on the flat floor or on cobblestones (Ducks 1 to 3.1)
  - `flat_running` and `flat_running_up_to_2ms`: running at up to 1.5 or 2 m/s (Ducks 3.2 and 3.3)
  - names with `end_stops` or `free_energy`: Duck 4's force motor worlds, with an end stop cost and, for `free_energy`, no energy cost
  - `flat_running_up_to_3ms_...` up to `flat_running_up_to_9_5ms_balanced`: the running worlds of Duck 4.1 and 4.2, each raising the top speed a little
- **A body** (`bodies/<name>.json`) is the duck himself, written as changes from the standard duck in `duck/assets/duck.xml`: the kind of motors (`motor_type`: `position`, the standard, pulls each joint toward the angle the brain asks for like a spring; `force` pushes with the force the brain asks for, up to the force limit, and is loose at 0, so `motor_stiffness` does not apply), motor strength (`motor_force_limits`) and stiffness (`motor_stiffness`) by group (`neck`, `hips`, `knees`, `ankles`, `toes`) or motor name, part masses (`part_masses`, by part such as `torso` or `left_thigh`), the feet's grip (`foot_friction`) and the reflex speed (`decisions_per_second`: how often the brain decides, 50 as standard; it must divide the 200 physics steps a second evenly, and Duck 4.2's `force_motors_fast_reflexes` uses 100). Training adjusts PPO's look-ahead to the decision rate by itself, so the brain plans the same number of seconds ahead. `standard` changes nothing. Every body has the same 12 motors and senses, so every brain loads into every body, though a brain trained with position motors means nothing with force motors.

A world's reward may also have `end_stops` (left out means 0): a cost per step for each joint resting on its end stop, rising from 0 in the last 5% of the joint's range to the full weight at the stop (`flat_walking_end_stops` uses 0.05, the Duck 4.1 and 4.2 running worlds 0.2). It is for force motor ducks, which otherwise learn to lean on their joint stops, since a stop holds them up for free.

Two extras change how speeds are asked for and counted, for running at many speeds:

- **`speed_ramp`** (`{"start": 1.0, "per_second": 2.0}`): a sprinter's start. A fast attempt does not ask for its full speed from a standstill: the asked speed starts at `start` m/s and rises by `per_second` every second until it reaches the attempt's target. Slow targets are asked for from the start.
- **`speed_balance`** (`{"slowest": 1.0}`): every point of an attempt is divided by its target speed, but never by less than `slowest`. Without it a sprint earns about 15 times the points of a slow walk, so training slowly forgets how to walk. Within one attempt every point shares the same divisor, so the best way to move at each speed does not change. Exam scores in these worlds are on their own, smaller scale.

Two examples:

```json
{"name": "stones_up_to_2cm_with_rocks", "description": "Cobblestones up to 2 cm and a 100 g rock every 2 s",
 "floor": {"tallest_stones": 0.02}, "target_speed_range": [0.2, 0.7],
 "reward": {"forward": 3.0, "alive": 0.2, "energy": 1.5, "sideways": 0.5},
 "extras": {"rocks": {"mass": 0.1}}, "notes": ""}
```

```json
{"name": "strong_legs", "description": "Hip and knee motors twice as strong",
 "motor_force_limits": {"hips": 8, "knees": 8}, "notes": ""}
```

A duck names its world and body and keeps **frozen copies** of both in its `duck.json`, and every run keeps its own in `run_settings.json`. Those copies are what training and the tools use, so editing a world or body file later never changes an old duck or a running run. To change a duck's world, make a new duck (or a new run with a note, as Duck 3.1's second run did).

Every tool uses the folder's own world and body; `--world NAME` and `--body NAME` try others, for example Duck 3.1's brain in a stronger body: `.venv/Scripts/python -m duck.evaluate duck_catalogue/duck_03_1/brain --roughness 0.03 --body ten_times_stronger`. A run from before worlds has no settings, so the tools ask for `--world`.

## Making a new duck

A duck is a training recipe (the rules, the brain and the settings), not a single brain. A new duck starts only when the recipe changes; training longer is the same duck. The catalogue in `duck_catalogue/` holds every duck: its story, its frozen recipe, its best brain and its card. `duck_catalogue/README.md` lists them all.

1. **Pick or make its world and body** (copy a similar file in `worlds/` or `bodies/`, give it a new `name` matching its file name, and change what you need; a wrong key is refused with a message naming it), and change the code only if the brain or the training settings change; commit it (the recipe records the code version).
2. **Start the duck** in the catalogue, which freezes the current recipe and copies of its world and body (the body defaults to `standard`):

   `.venv/Scripts/python -m duck.catalogue new duck_catalogue/duck_05 --name "Duck 5" --world stones_up_to_4cm --body ten_times_stronger`

3. **Write its story** in `duck_catalogue/duck_05/duck.json`: the summary, what changed, why, and where it starts from.
4. **Train it**, from zero or from another duck's brain (see Training). Runs of a duck go in `runs/duck_05/<run name>/`, with the training output saved as `train.log` inside the run folder.
5. **Follow it** on the dashboard, which training opens by itself (see Watching and judging).
6. **Keep its best brain**: this measures the brain in the run's world and body (exam, walking test and gait on both floors), copies it into the catalogue only if its exam beats the kept one, makes its film and rewrites the cards. If the kept brain was examined in another world, it takes this world's exam first, so the comparison is fair:

   `.venv/Scripts/python -m duck.catalogue keep duck_catalogue/duck_05 runs/duck_05/from_duck_03_1/best`

7. **Finish the story**: add the run and what happened to `duck.json`, then rewrite the cards:

   `.venv/Scripts/python -m duck.catalogue cards`

Each kept duck has a 16 second film next to its card (`duck_catalogue/duck_03/duck_03.mp4`, 1280 x 960). Films are not kept in git; make one again from the kept brain with:

`.venv/Scripts/python -m duck.catalogue film duck_catalogue/duck_03`

## Training

Train a new run from zero for 4 million steps:

`.venv/Scripts/python -m duck.train --duck duck_catalogue/duck_05 --run runs/duck_05/from_zero --steps 4000000`

A new run needs `--duck`: it trains in that duck's world and body and saves them as `run_settings.json` in the run folder. Train a new run starting from another duck's kept brain (its brain and sense scaling; the new run counts its steps from 0):

`.venv/Scripts/python -m duck.train --duck duck_catalogue/duck_05 --run runs/duck_05/from_duck_03_1 --steps 4000000 --start-from duck_catalogue/duck_03_1/brain`

A body with much stiffer motors needs a calmer start when training from zero: the same random wobble shakes it far harder, and Duck 3.3's first try learned to throw himself down to save energy. `--start-log-std -3.3` starts the wobble 10 times smaller than the usual -1.0.

With `--start-from`, `--start-log-std` resets the started brain's wobble instead (a wobble reset), keeping all its other weights. A brain that has trained for a long time shrinks its wobble on its own (Duck 4 reached about 0.01) and then only polishes the gait it has; a larger wobble makes him try bigger changes again. `--start-log-std -2.3` sets a spread of 0.1. Without it a started brain keeps its own wobble, and a resumed run always does (`--resume` refuses it).

A jump in wobble can break a trained brain (Duck 4's reset to 0.1 made him fall in every attempt within 250k steps). A minimum wobble that rises slowly is the gentle way: `--min-wobble 0.006 --min-wobble-end 0.02` lifts any motor's wobble below the minimum after every brain update, and the minimum rises in a straight line over `--min-wobble-steps` (default 4,000,000). He can no longer escape randomness by becoming ever more precise, so he has to find a gait that copes with it, and the larger wobble keeps PPO's updates from freezing. Give the same three options again when resuming such a run.

Four more options tune how PPO learns. They are not saved with the run either, so give them again when resuming. These are the settings Duck 4.2's fastest brain trained with (its run 12, in the 0.2 to 8.5 m/s world):

`.venv/Scripts/python -m duck.train --duck duck_catalogue/duck_04_2 --run runs/duck_04_2/run_12_balanced_8_5ms --start-from duck_catalogue/duck_04_2/brain --start-log-std -3.22 --min-wobble 0.03 --target-change 0.03 --horizon-seconds 5 --rollout-steps 2048 --patience 0 --steps 10000000`

- `--target-change` (default 0.01): how much each update should change the brain (see the step size below). A larger one lets the learning rate climb, which a brain with a small wobble needs to learn at all.
- `--min-learning-rate` (default 0.00001): the lowest learning rate the step size rule may use.
- `--horizon-seconds`: how many seconds ahead he values points (normally about 2). There is no fall penalty: a fall just ends the attempt, so its cost is the points he would have earned afterwards. Looking further ahead makes falls cost more.
- `--rollout-steps` (normally 1024): decisions per duck world in each brain update. At 100 decisions a second, 2048 gives each update 20 seconds of running per world instead of 10.

A brain from another body fits too (every brain fits every body); add `"brain_from_body": "<name>"` to the run in `duck.json` and the card says so.

Continue a stopped run (it keeps its own world and body, so `--duck` is not needed). The number of steps is the total for the whole run, so a bigger number trains on past the first goal:

`.venv/Scripts/python -m duck.train --run runs/duck_05/from_zero --steps 6000000 --resume`

Good to know:

- **Stopping is safe.** Ctrl+C, a sleep or a reboot only loses the steps since the last saved brain; `--resume` picks up from there. Training keeps the laptop awake while it runs, so keep it plugged in.
- **A used run folder is refused** for a new run: use `--resume`, or pick a new folder name.
- **Saved brains** land in `<run>/snapshots/` once every million steps (change with `--snapshot-every`), and the best brain by exam in `<run>/best/`, replacing the previous best. `<run>/best` works like a run folder in every tool. Step counts land on rollout boundaries, for example 1,007,616 instead of 1,000,000.
- **Training stops by itself** after 8 exams in a row (2 million steps) without a new best. Change that with `--patience`, or turn it off with `--patience 0`. Change how often the exam runs with `--exam-every`.
- **The step size adapts by itself**: after each brain update, if the brain changed more than twice the target amount the learning rate is divided by 1.5, and if it changed less than half the target it is multiplied by 1.5. Without this, Duck 1's updates grew to 50 to 100 times the size PPO is designed for and the duck fell apart.
- **The logs** in the run folder: `exam.csv` (every exam, with its two parts: lower and taller stones, or flat and rough in older runs), `progress.csv` (training score and distance), `training_stats.csv` (PPO's own numbers after each update: how far the brain moved, the wobble, the step size), `train.log` (what training printed).
- **Speed:** with 8 duck worlds side by side, about 1,000 steps per second on the flat floor (Duck 2.1) and about 650 to 750 on the cobblestones, which cost about twice the physics. 4 million steps take about 1.5 to 2 hours. Steps are the brain's decisions, so at 100 decisions a second (Duck 4.2) the same steps cover half the simulated time.

### When the score stops improving

If `duck.progress` says there has been no improvement for an hour:

1. Watch the latest brain first (dashboard, live viewer or video) to see what the duck is actually doing.
2. Then resume with more curiosity, the amount of random experimenting: add `--resume --ent-coef 0.01` to the training command.

The stall clock counts real time, so after resuming a run that was stopped for a while, wait a full hour before trusting the stall message. If more curiosity does not help, the design (`docs/designs/2026-10-28-duck-walker-design.md`) lists what to try next: fix a reward that rewards a bad habit, add training wheels, or go back to an earlier brain. Changing the duck's body comes last.

## Watching and judging

Follow training live in the browser. The training command starts the dashboard by itself, as its own process, for its run folder and step count (add `--no-dashboard` to skip it). If a dashboard is already running it is left alone, and it may still show an older run: close it (or stop its process) and start the right one by hand. The dashboard's messages go to `runs/dashboard.log`. To start it by hand, for example for a finished run (`--steps` should match the training command):

`.venv/Scripts/python -m duck.dashboard runs/duck_05/from_zero --steps 4000000`

It opens http://127.0.0.1:8765/ and refreshes itself: steps trained, time left, distance per attempt, whether the score is still improving, score and distance charts, and a 20 second film of the best brain so far in the run's world and body, on its tallest stones, with its exam score. Buttons slow the film down; a click pauses it. Stopping the dashboard does not affect training, and it keeps running after training ends, so you can still look at the final results.

The other tools take a run folder; the walking test, the live viewer and the video also take `<run>/best` or a duck's `brain` folder:

| What | Command |
|---|---|
| Training chart and the stall check | `.venv/Scripts/python -m duck.progress runs/duck_05/from_zero` |
| The walking test | `.venv/Scripts/python -m duck.evaluate runs/duck_05/from_zero/best` |
| Watch live in a window | `.venv/Scripts/python -m duck.view_snapshot runs/duck_05/from_zero/best` |
| Drive a brain live: a speed slider (up to the top speed the brain trained for, at least 2 m/s) and a Reset button, with a camera that follows the duck. Without a folder it takes the newest brain; on Windows, double-clicking `duck_catalogue/duck_03_2/Drive Duck 3.2.bat` drives Duck 3.2 | `.venv/Scripts/python -m duck.drive runs/duck_05/from_zero/best` |
| A film of the whole run, brain by brain | `.venv/Scripts/python -m duck.video runs/duck_05/from_zero` (saved as `evolution.mp4` in the run folder) |

They use the newest brain in the folder; add `--snapshot` with a step count for another one, for example `--snapshot 1007616`. They use the folder's own world and body (`--world` and `--body` try others; the drive tool always walks on the flat floor and takes only `--body`), and the flat floor unless you add `--roughness` with the stone height in metres, for example `--roughness 0.03`. The live viewer also takes `--speed`, for example `--speed 0.6`.

## Testing a kept duck

### Challenges

Challenges put a duck's kept brain in situations it never trained for. They are tests, not training: the brain does not change. The duck keeps its own body, and each challenge changes his world (its energy weight turns energy points into joules). Run one or more for a duck:

`.venv/Scripts/python -m duck.challenges duck_catalogue/duck_03_1 speed backpack perilous_road rocks`

| Challenge | What it asks |
|---|---|
| `speed` | Walk at one speed from 0.4 up to 1.5 m/s on the flat floor; ducks up to 3.1 trained for 0.2 to 0.7, Duck 3.2 for up to 1.5 |
| `backpack` | Carry a box of 100 to 800 g on its back, on the flat floor at 0.4 m/s |
| `perilous_road` | Walk a road of cobblestones of one height, from 1 up to 8 cm, at 0.4 m/s (30 attempts per height) |
| `rocks` | Keep walking while a stone ball of 25 to 400 g is thrown at its body every 2 seconds |

Each challenge saves a table, for example `duck_catalogue/duck_03_1/challenges/speed/results.csv`: for each value, how many attempts walked the full 20 seconds, how long it stayed up on average, its actual speed and its energy per metre. The same command always gives the same numbers, so ducks can be compared. `challenges/README.md` is rewritten from all of a duck's tables after every run; remarks written by hand go in `challenges/notes.md` and are copied into it.

Add `--films` to also film attempt 1 of every value of the challenges you run, kept in each challenge's own folder with one page per challenge that plays them side by side (for example `challenges/speed/films/index.html`). Films are not kept in git. Add `--film 150` to the rocks challenge to also film all 10 attempts with 150 g rocks (`challenges/rocks/films/round_150g/`), with a page that plays them side by side (`challenges/rocks/films/index.html`, not kept in git). Change the number of attempts with `--attempts`.

### The joints

`docs/duck_joints.html` shows the duck in 3D: drag its legs, feet, toes and neck to see how far each joint turns and how strong each motor is. Its numbers were copied from `duck/assets/duck.xml`, so it needs a new export if the body changes.

## Where things are

| Folder | What is in it | In git |
|---|---|---|
| `duck/` | The code: the duck's world, training, exam, tools | Yes |
| `tests/` | One test file per code file; run them all with `.venv/Scripts/python -m pytest` (about 25 minutes) | Yes |
| `worlds/`, `bodies/` | The world and body files (see Worlds and bodies) | Yes |
| `duck_catalogue/` | One folder per duck: `duck.json` (story, recipe, world and body), `brain/` (its best brain), `results.json`, `card.md`, its film, and `challenges/` with the results of the challenges it took | Yes, except the films |
| `runs/duck_NN/<run>/` | Each duck's training runs: saved brains, `best/`, logs, `run_settings.json` | No |
| `runs/early_experiments/` | The runs from the first day, before the catalogue; its `README.md` explains each one | Only the README |
| `docs/designs/`, `docs/plans/` | The design notes and build plans | Yes |

### Keeping it tidy

A finished run's brains can be slimmed, which empties each brain's optimizer memory (two thirds of its size):

`.venv/Scripts/python -m duck.snapshots slim runs/duck_05`

The brains still load and walk exactly the same; only a run that is still training needs that memory to carry on exactly where it stopped. The catalogue slims the brains it keeps by itself.

## Ideas for later

- **Falling less:** measure the real fall rate per stone height with many more attempts; give the brain a sense of the ground just ahead of its feet; or count a fall as a direct cost.
- **More challenges:** slopes, a slippery floor, wind, tired motors, changing the asked speed during a walk.
- **Pushes in training:** throw rocks during training so the duck learns to catch a shove, which none of the ducks met so far.
- **Obstacles and steering:** going around things needs the duck to turn.
- **Moving wings,** trained on top of the walking brain.
