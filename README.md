# learn_to_walk

A 3D duck called Diego teaches himself to walk, and then to run, in a physics simulation.

The duck has a long body, legs set far back, a bendy neck, a head and beak, folded wings and webbed feet, with 12 motors of limited strength. A small neural network is its brain. It learns by trial and error (reinforcement learning with PPO): it earns points for moving at the speed it is asked for, and nobody tells it how to move its legs. Everything runs on a CPU only Windows laptop, using [MuJoCo](https://mujoco.org/) for the physics and [Stable-Baselines3](https://stable-baselines3.readthedocs.io/) for the learning.

Each version of Diego is a duck in the catalogue, from Duck 1 to the newest, **Duck 4.2**. In Duck 4.2 his brain sets the force of each of his 12 motors directly and makes 100 decisions a second. On a flat floor he walks at 0.4 m/s and runs at 8.4 m/s (about 30 km/h) with no falls in 20 test attempts, and at up to 9.3 m/s with some falls (4 of 20), all with one brain that is told the speed to go at. Earlier versions walk on cobblestones up to 4 cm high, run at up to 1.5 m/s, and cope with a backpack or thrown rocks. `duck_catalogue/README.md` lists every duck, what changed and how it does.

## Setup

You need Python 3.12. Do this once, from the project folder:

1. Make a virtual environment: `py -3.12 -m venv .venv` (on macOS or Linux: `python3.12 -m venv .venv`)
2. Install PyTorch, the CPU version: `.venv/Scripts/python -m pip install torch --index-url https://download.pytorch.org/whl/cpu`
3. Install the other libraries: `.venv/Scripts/python -m pip install -r requirements.txt`
4. Check that everything works: `.venv/Scripts/python -m pytest` (about 25 minutes; `-x` stops at the first failure)

On Windows, type the commands in PowerShell or Git Bash; the old cmd.exe window does not understand the forward slashes. On macOS or Linux, write `.venv/bin/python` wherever these docs say `.venv/Scripts/python`. The project is developed and tested on Windows only; the `.bat` file is Windows only, and on macOS the live viewers need `.venv/bin/mjpython` instead of `python` (a MuJoCo rule for its viewer window).

## Try Diego

Drive the newest Diego (Duck 4.2) live: a 3D window whose camera follows him, and a small window with a speed slider and a Reset button.

`.venv/Scripts/python -m duck.drive duck_catalogue/duck_04_2/brain`

Drag the slider to change his speed. In the 3D window, drag with the left mouse button to turn the camera, scroll to zoom, and press Reset in the small window after a fall. To push him, double-click a body part, then hold Ctrl and drag with the right mouse button.

## The commands you use most

| What | Command |
|---|---|
| Start a duck in the catalogue, in a world with a body | `.venv/Scripts/python -m duck.catalogue new duck_catalogue/duck_05 --name "Duck 5" --world flat_walking --body standard` |
| Train it, starting from another duck's brain | `.venv/Scripts/python -m duck.train --duck duck_catalogue/duck_05 --run runs/duck_05/from_duck_03_1 --steps 4000000 --start-from duck_catalogue/duck_03_1/brain` |
| Follow training in the browser (training opens it by itself) | `.venv/Scripts/python -m duck.dashboard runs/duck_05/from_duck_03_1 --steps 4000000` |
| Keep its best brain in the catalogue | `.venv/Scripts/python -m duck.catalogue keep duck_catalogue/duck_05 runs/duck_05/from_duck_03_1/best` |
| Drive a brain live with a speed slider | `.venv/Scripts/python -m duck.drive duck_catalogue/duck_04_2/brain` |
| Watch a brain walk in a window, on 3 cm stones | `.venv/Scripts/python -m duck.view_snapshot duck_catalogue/duck_03_1/brain --roughness 0.03` |
| Test a kept duck in situations it never trained for | `.venv/Scripts/python -m duck.challenges duck_catalogue/duck_03_1 speed backpack rocks` |

`docs/guide.md` explains all of it: how the duck learns and is scored, worlds and bodies, the exam, making and training a duck, the viewing tools, the challenges and keeping the project tidy.

## Where things are

- `duck/`: the code, and `tests/` its tests (one test file per code file)
- `worlds/` and `bodies/`: small JSON files for the world a duck trains in (floor, speeds, reward, extras) and the duck's body (motors, masses, reflex speed)
- `duck_catalogue/`: one folder per duck with its story, recipe, best brain and card
- `runs/`: training output, not kept in git; `runs/early_experiments/README.md` explains the runs from before the catalogue
- `docs/guide.md`: the full guide; `docs/duck_joints.html`: the duck's joints in 3D, to open in a browser; `docs/designs/` and `docs/plans/`: the design notes and build plans from the first days
- `docs/code_reference.md`: a detailed map of the code, useful to anyone changing it; `CLAUDE.md`: a short overview for working with an AI coding assistant (Claude Code)

## License

No license has been chosen yet, so the usual copyright rules apply.
