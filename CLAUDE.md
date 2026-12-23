# CLAUDE.md

A 3D MuJoCo duck (design B, 12 motors) that learns to walk and run with PPO on a CPU-only Windows laptop.

## Where things are explained
- `README.md`: overview and common commands
- `docs/guide.md`: the full user guide (training, watching, films, challenges)
- `docs/code_reference.md`: how each module works, motor order, reward and fall rules, snapshots. Search it for the module's name before changing that module
- `docs/designs/2026-10-28-duck-walker-design.md`: the original design
- `duck_catalogue/README.md`: every duck and its results; the story of each is in its `duck.json`
- `runs/early_experiments/README.md`: the runs before the catalogue

When a tool or workflow changes, update `docs/guide.md` (and the README table if a common command changes). When a module changes, update `docs/code_reference.md`. Keep this file short.

## Folders
- `duck/`: all the code (environment, training, exam, dashboard, catalogue, challenges)
- `worlds/`: the floor, speeds, reward and extras, one JSON file each
- `bodies/`: changes from the standard duck, one JSON file each
- `duck_catalogue/`: one folder per duck. A duck is a training recipe, not a brain
- `runs/`: training output, git-ignored; new runs go in `runs/duck_NN/<run>/`
- `tests/`: one test file per module

## Commands
Run from the project root with the virtual environment:
- Tests: `.venv/Scripts/python -m pytest tests/test_<module>.py` (only the modules you changed; the full suite is slow)

## Easy to get wrong
- Anything using `SubprocVecEnv` must be under `if __name__ == "__main__":`
- Change a duck's world in both `world` and the frozen `world_settings` of its `duck.json`: training reads the copy
- Repeat `--min-wobble`, `--target-change`, `--min-learning-rate`, `--horizon-seconds` and `--rollout-steps` when resuming: the run's settings file does not record them
- The brain file does carry its rollout size, batch size, gamma and learning rate, so a run made with `--start-from` can inherit them silently
- `card.md` and `duck_catalogue/README.md` are generated: edit `duck.json`, then run `python -m duck.catalogue cards`
- Never slim a run that is still training: resuming needs its optimizer memory

## Code style
Beginner readable: clear names, short single purpose functions, a comment on each section. Python 3.12 only, no TypeScript.

## Owner's rules
- No em or en dashes in any visible text (docs, captions, printed messages, chart labels)
- Commit messages: short, present tense, no prefix, for example `Add duck model`
