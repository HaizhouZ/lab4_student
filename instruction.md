# Lab 4 Instruction (Student Version)

## Goal
Implement the core kinematics used by the catch controller, then tune gains so the object lands in the bowl without bouncing.

Implement directly in `src/lab4/catch_controller.py`.

Before coding, read the comments in:

- `CatchController.compute_tau_from_ee(...)`
- `CatchController._compute_task_space_tau(...)`

These comments define the expected data flow and variable names used in grading.
![coordinate system](assets/coordinates.png)
## What you must implement
In `CatchController`, implement these functions:

1. `forward_kinematics(self, q)`
   - Input: `q = [yaw, q1, q2, q3]`
   - Output: `(x, y, z, phi)`
   - Use `self.link_lengths` and `self.base_z`.
  - Keep angle wrapping conventions consistent with `_wrap_vec` / `_wrap_angle` usage.

2. `analytical_ik(self, x, y, z, phi)`
   - Input: end-effector pose `(x, y, z, phi)`
   - Output: joint vector `[yaw, q1, q2, q3]`
   - Match the same angle convention used in `forward_kinematics`.
  - Return joint angles in a range that is numerically stable for your Jacobian/controller.

3. `task_jacobian(self, q)`
   - Output shape: `4 x 4`
   - Row order: `[dx, dy, dz, dphi]`
   - Column order: `[dq_yaw, dq1, dq2, dq3]`
  - Verify signs carefully; many bugs come from sign errors in partial derivatives.

4. `_compute_task_space_tau(self, jacobian, pos_err, vel_err, phi_err, phi_vel_err, mass_matrix, nonlinear_effects)`
  - Return: `(tau, qdd_cmd)`
  - This method is called from `compute_tau_from_ee(...)` for task-space control.
  - Use the exact variable names shown below so logic is easy to inspect/debug.

## Controller behavior to complete
Read the TODO in `_compute_task_space_tau(...)` (called by `compute_tau_from_ee(...)`).
Your implementation should use:

- `task_err = [x_err, y_err, z_err, phi_err]`
- `task_rate_err = [vx_err, vy_err, vz_err, phi_vel_err]`
- PD law in task space:
  - `task_acc_cmd = self.gains.kp * task_err + self.gains.kd * task_rate_err`
- Jacobian mapping to joint acceleration:
  - `qdd_cmd = self._solve_for_qdd(jacobian, task_acc_cmd)`
- Inverse dynamics torque:
  - `tau = mass_matrix @ qdd_cmd + nonlinear_effects`
- Return both values from this method:
  - `return tau, qdd_cmd`

Recommended implementation checklist:

1. Create `task_err` with 4 elements in the exact order `[x, y, z, phi]`.
2. Create `task_rate_err` with 4 elements in the exact order `[vx, vy, vz, phi_dot]`.
3. Compute `task_acc_cmd` from PD gains.
4. Convert to joint acceleration `qdd_cmd` with `_solve_for_qdd(...)`.
5. Compute torque with inverse dynamics.
6. Return `(tau, qdd_cmd)`.

Common failure modes:

- Wrong row/column order in `task_jacobian`.
- Using `+task_vel[3]` instead of `-task_vel[3]` for `phi_vel_err`.
- Mixing world-frame and local-frame signs in IK/Jacobian.
- Returning only `tau` instead of `(tau, qdd_cmd)` from `_compute_task_space_tau`.

## Gain tuning requirement (`kp`, `kd`)
Tune gains to reduce bounce after impact.

- Variables to tune in code: `self.gains.kp`, `self.gains.kd`
- CLI flags you can use from `src/lab4/main.py`:
  - `--kp`, `--nominal-kp`
  - `--kd`, `--nominal-kd`

Suggested process:
1. Start with lower `kp`, moderate `kd`.
2. Increase `kp` until tracking is responsive.
3. Increase `kd` until post-contact oscillation is damped.
4. Re-test with different initial object drops.

Practical tuning tip:

- If motion is fast but oscillatory, decrease `kp` or increase `kd`.
- If motion is sluggish and lags, increase `kp` gradually.
- If joints look stable but target tracking is poor, re-check Jacobian signs first.

## Unit tests
The required unit test command is now shown in the notebook
`notebooks/lab4_video_output_demo.ipynb` right before the run-loop cell.

## Instructor reference mode
To run with hidden reference implementation (if `tests/reference_kinematics.py` exists):

```bash
lab4-catch --headless --sim-seconds 1.0 --use-reference-kinematics
```

If `tests/reference_kinematics.py` is not included in a student release, the code automatically falls back to the student implementation in `src/lab4/catch_controller.py`.
