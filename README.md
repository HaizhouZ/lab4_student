# Lab 4: Task-space catch controller

This implementation provides a complete task-space controller for the lab requirement:

- uses a **3-DOF planar arm** with 2D task control in the $x$-$z$ plane,
- uses **object position/velocity as the command reference**,
- supports **mocap test mode** to drive target from a mocap site,
- predicts short-horizon object motion,
- uses **analytical IK** for the 3R planar chain,
- constrains target tracking to the planar workspace ($y=0$),
- aligns end-effector orientation with mocap target orientation in test mode,
- keeps the end-effector box upward while catching objects,
- exposes gains through CLI so you can tune bounce behavior.

## Files

- `src/lab4/catch_controller.py`: controller logic and MuJoCo loop
- `src/lab4/main.py`: CLI entrypoint
- `rsc/planar3/robot.xml`: planar MuJoCo robot model with `ee_site` and `target_site`
- `rsc/planar3/scene.xml`: scene with 1kg `catch_object`
- `rsc/planar3/robot.urdf`: matching planar URDF model
- `tests/test_controller.py`: lightweight unit tests

`robot.xml` uses direct torque actuators (`<motor ...>`) for joints `joint1` to `joint3`.

## Create Virtual Environment

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

## Install

```bash
python -m pip install -e ".[dev]"
```

## Run

```bash
lab4-catch
```

Interactive viewer mode runs indefinitely until you close the viewer window.

Headless mode:

```bash
lab4-catch --headless
```

Mocap test mode (ignores object trajectory and tracks `target_site`):

```bash
lab4-catch --test-mode
```

Use hidden reference kinematics (if `tests/reference_kinematics.py` exists):

```bash
lab4-catch --use-reference-kinematics
```

If the reference module is not present (for student release), the runtime automatically falls back to the `CatchController` implementation in `src/lab4/catch_controller.py`.

The scene provides a visible 6D target frame body `target_mocap` (RGB axis markers) for mocap mode. The controller reads this frame as the mocap target source.

## Gain tuning tips (to reduce bounce)

- Start with moderate `--kp` (e.g. `250` to `350`) and raise slowly.
- Increase `--kd` until landing is critically damped (less oscillation).
- Increase `--nominal-kp/kd` if joints drift from ik posture.
- (Shell only) Use `--test-mode` to tune task-space gains with deterministic mocap targeting.

## Test

Run all tests:

```bash
pytest -q
```

Run only runtime smoke tests:

```bash
pytest -q -m smoke
```

## Bowl convex decomposition tool

Use this script to decompose `bowl.stl` into convex collision pieces and patch `robot.xml` so MuJoCo uses those pieces for bowl collision:

```bash
python scripts/decompose_bowl.py
```

Optional controls:

```bash
python scripts/decompose_bowl.py --max-pieces 12 --prefix bowl_collision_piece
```

# Export
```bash
source .venv/bin/activate
./release.sh
```