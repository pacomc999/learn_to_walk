# CLAUDE.md

Walk Studio: a no-code web app around the learn_to_walk duck. MuJoCo physics, PPO from Stable-Baselines3, a local Python web server (standard library only) and a plain JavaScript page with three.js. Users never see a file; everything is a slider, switch or choice.

## Where things are explained
- `README.md`: the user view
- `docs/code_reference.md`: how each module works, Python and browser. Search it for the module's name before changing that module, and update it afterwards

Keep this file short.

## Folders
- `studio/`: the Python side (creatures, worlds, training, server)
- `studio/web/`: the page, a static site also published on GitHub Pages
- `studio/web/js/engine/`: the same studio running fully in the browser, ported from Python
- `library/`: the user's saved work, git-ignored
- `tests/` (Python) and `tests/js/` (browser engine, checked against Python)

## Easy to get wrong
- Python and the browser engine must give the same answers: change both
- After changing any `Setting`, run `python -m studio.export_web` (it writes `data/catalog.json`)
- WebGPU: never use `tf.addN` (it gives junk and the brain never learns), add pairwise with `tf.add`; never read numbers back per minibatch (`dataSync`)
- The Node tests run on the processor and cannot see WebGPU faults: check new graphics card maths in Chrome
- Libraries are vendored so the studio works offline: no CDN links

## Commands

- Run: `python -m studio` (add `--no-browser`, `--port`)
- Browser version locally: `python -m http.server 8772 --directory studio/web`
- Browser engine tests: `node --test "tests/js/*.test.mjs"` (seconds); after changing the Python side, `python tests/js/make_fixtures.py` first
- Tests: `python -m pytest` (about a minute; `tests/test_train.py` runs tiny real training sessions; `tests/test_importer.py` needs a learn_to_walk folder next to this one or `LEARN_TO_WALK=...`)

## Owner's rules (from learn_to_walk)

- Beginner readable code: clear names, short functions, a comment on each section
- No em or en dashes in any visible text
- Commit messages: short, present tense, no prefix
- Do not run long trainings in the cloud sessions: short smoke tests only
