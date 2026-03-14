from __future__ import annotations

import importlib
from dataclasses import dataclass, field
from enum import Enum
from types import MethodType
from typing import Callable, Sequence

import mujoco
import numpy as np
from time import perf_counter


@dataclass
class TaskSpaceGains:
    kp: np.ndarray
    kd: np.ndarray
    id_regularization: float = 1e-4
    nominal_kp: float = 8.0
    nominal_kd: float = 2.0
    nominal_weight: float = 0.0

    @staticmethod
    def from_scalars(kp: float, kd: float) -> "TaskSpaceGains":
        return TaskSpaceGains(
            kp=np.full(4, kp, dtype=float), kd=np.full(4, kd, dtype=float)
        )


@dataclass
class CatchConfig:
    gravity: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, -9.81]))
    min_height: float = -1
    max_height: float = 0.4
    bowl_z_offset: float = 0.02
    high_error_threshold: float = 1.0


class TargetSource(str, Enum):
    OBJECT = "object"
    MOCAP = "mocap"


class CatchController:
    def __init__(
        self,
        q_home: np.ndarray,
        gains: TaskSpaceGains,
        catch_cfg: CatchConfig,
        link_lengths: Sequence[float] = (0.35, 0.30, 0.04),
        base_z: float = 0.18,
    ) -> None:
        self.q_home = q_home.astype(float).copy()
        self.gains = gains
        self.catch_cfg = catch_cfg
        self.link_lengths = np.asarray(link_lengths, dtype=float)
        self.base_z = base_z
        n_joints = self.q_home.shape[0]
        self.q_min = np.full(n_joints, -np.pi, dtype=float)
        self.q_max = np.full(n_joints, np.pi, dtype=float)

    def set_joint_limits(self, q_min: np.ndarray, q_max: np.ndarray) -> None:
        # These limits are read from MuJoCo at runtime and used for validation/safety.
        self.q_min = q_min.astype(float).copy()
        self.q_max = q_max.astype(float).copy()

    def compute_reference(
        self, obj_pos: np.ndarray, obj_vel: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        # Reference generator for object-catching mode.
        # `t` is currently set to zero so students can focus on IK/Jacobian/control first.
        # You may extend this to a positive lookahead as an optional improvement.
        t = 0
        p_des = obj_pos + obj_vel * t + 0.5 * self.catch_cfg.gravity * (t**2)
        p_des[2] = np.clip(
            p_des[2] + self.catch_cfg.bowl_z_offset,
            self.catch_cfg.min_height,
            self.catch_cfg.max_height,
        )

        v_des = np.zeros(3, dtype=float)
        if obj_vel[2] < 0.0:
            v_des[2] = obj_vel[2] + self.catch_cfg.gravity[2] * t
        return p_des, v_des

    def compute_tracking_reference(
        self,
        ee_pos: np.ndarray,
        target_pos: np.ndarray,
        target_vel: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        # In mocap mode we directly track the supplied target pose/velocity.
        _ = ee_pos
        p_des = target_pos.copy()

        v_des = target_vel.copy()
        return p_des, v_des

    @staticmethod
    def _wrap_angle(angle: float) -> float:
        return np.arctan2(np.sin(angle), np.cos(angle))

    def _wrap_vec(self, values: np.ndarray) -> np.ndarray:
        return np.arctan2(np.sin(values), np.cos(values))

    def _reference_from_source(
        self,
        source: TargetSource,
        ee_pos: np.ndarray,
        target_pos: np.ndarray,
        target_vel: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        # Switches reference generation based on task mode.
        if source == TargetSource.MOCAP:
            return self.compute_tracking_reference(ee_pos, target_pos, target_vel)
        return self.compute_reference(target_pos, target_vel)

    def _nominal_qdd(
        self, q_nominal: np.ndarray, q: np.ndarray, dq: np.ndarray
    ) -> np.ndarray:
        q_err_nominal = self._wrap_vec(q_nominal - q)
        return self.gains.nominal_kp * q_err_nominal - self.gains.nominal_kd * dq

    def _task_state(
        self, q: np.ndarray, dq: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, float, np.ndarray]:
        # Returns task-space position/velocity and Jacobian for current joint state.
        x, y, z, phi = self.forward_kinematics(q)
        jacobian = self.task_jacobian(q)
        task_pos = np.array([x, y, z], dtype=float)
        task_vel = jacobian @ dq
        return task_pos, task_vel, phi, jacobian

    def _damped_right_pseudoinverse(
        self, jacobian: np.ndarray, damping: float
    ) -> np.ndarray:
        n_rows = jacobian.shape[0]
        return jacobian.T @ np.linalg.solve(
            jacobian @ jacobian.T + damping * np.eye(n_rows), np.eye(n_rows)
        )

    def _solve_for_qdd(
        self, jacobian: np.ndarray, task_acc_cmd: np.ndarray
    ) -> np.ndarray:
        reg = self.gains.id_regularization
        j_pinv = self._damped_right_pseudoinverse(jacobian, reg)
        qdd_cmd = j_pinv @ task_acc_cmd
        return qdd_cmd

    def forward_kinematics(self, q: np.ndarray) -> tuple[float, float, float, float]:
        yaw, q1, q2, q3 = q
        l1, l2, l3 = self.link_lengths

        # Mapping: q1=0 is DOWN (-90 deg), q1=pi/2 is HORIZONTAL (0 deg)
        t1 = q1 - (np.pi / 2.0)
        t2 = t1 + q2
        t3 = t2 + q3

        # Reach and Height
        r = l1 * np.cos(t1) + l2 * np.cos(t2) + l3 * np.cos(t3)
        z = self.base_z + l1 * np.sin(t1) + l2 * np.sin(t2) + l3 * np.sin(t3)

        x = r * np.cos(yaw)
        y = r * np.sin(yaw)
        phi = t3  # Absolute pitch relative to horizontal

        return x, y, z, phi

    def analytical_ik(self, x: float, y: float, z: float, phi: float) -> np.ndarray:
        l1, l2, l3 = self.link_lengths
        
        yaw = np.arctan2(y, x)
        r_target = np.sqrt(x**2 + y**2)
        
        # Calculate wrist (L2/L3 joint) position
        r_w = r_target - l3 * np.cos(phi)
        z_w = (z - self.base_z) - l3 * np.sin(phi)

        # Law of Cosines for q2 (Elbow-Down)
        dist_sq = r_w**2 + z_w**2
        cos_q2 = (dist_sq - l1**2 - l2**2) / (2 * l1 * l2)
        q2 = np.arccos(np.clip(cos_q2, -1.0, 1.0))

        # Angle from shoulder to wrist
        alpha = np.arctan2(z_w, r_w)
        # Internal angle of triangle at the shoulder
        beta = np.arctan2(l2 * np.sin(q2), l1 + l2 * np.cos(q2))
        
        # In Elbow-Down, Link 1 is tilted FURTHER DOWN than the wrist vector
        t1 = alpha - beta
        
        q1 = t1 + (np.pi / 2.0)
        q3 = phi - t1 - q2 # Because phi = t1 + q2 + q3

        return np.array([yaw, q1, q2, q3])

    def task_jacobian(self, q: np.ndarray) -> np.ndarray:
        """
        student todo: Computes the 4x4 analytic Jacobian for the planar robot.
        Rows: [dx, dy, dz, dphi]
        Cols: [dq_yaw, dq1, dq2, dq3]
        """
        raise NotImplementedError("Student TODO: implement task_jacobian")

    def _compute_task_space_tau(
        self,
        jacobian: np.ndarray,
        pos_err: np.ndarray,
        vel_err: np.ndarray,
        phi_err: float,
        phi_vel_err: float,
        mass_matrix: np.ndarray,
        nonlinear_effects: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        student todo: implement task-space PD control and inverse-dynamics mapping.
        expected sequence:
        1) build task-space position/orientation error vector
        2) build task-space velocity error vector
        3) PD law in task-space to get desired task acceleration
        4) map task acceleration to joint acceleration using `_solve_for_qdd`
        5) inverse dynamics: tau = M(q) @ qdd + bias
        return (tau, qdd_cmd).
        """
        return np.zeros(4), np.zeros(4)

    def compute_tau_from_ee(
        self,
        q: np.ndarray,
        dq: np.ndarray,
        ee_pos: np.ndarray,
        target_pos: np.ndarray,
        target_vel: np.ndarray,
        source: TargetSource,
        target_phi: float,
        mass_matrix: np.ndarray | None = None,
        nonlinear_effects: np.ndarray | None = None,
    ) -> tuple[np.ndarray, TargetSource]:
        # 1) Build task reference from current source (object or mocap).
        p_des, v_des = self._reference_from_source(
            source, ee_pos, target_pos, target_vel
        )
        # 2) Compute nominal IK target used by high-error fallback controller.
        q_nominal = self.analytical_ik(
            x=p_des[0], y=p_des[1], z=p_des[2], phi=target_phi
        )

        # 3) Read current task-space state and Jacobian from joint state.
        task_pos, task_vel, phi, jacobian = self._task_state(q, dq)

        pos_des = np.array([p_des[0], p_des[1], p_des[2]], dtype=float)
        vel_des = np.array([v_des[0], v_des[1], v_des[2]], dtype=float)

        pos_err = pos_des - task_pos
        phi_err = self._wrap_angle(target_phi - phi)
        vel_err = vel_des - task_vel[:3]
        phi_vel_err = -task_vel[3]

        high_error = (
            np.max(np.abs(self._wrap_vec(q_nominal - q)))
            > self.catch_cfg.high_error_threshold
        )
        # Fallback: if tracking error is large, use joint-space stabilizing acceleration.
        # This prevents unstable behavior while the task controller tries to recover.
        if high_error:
            qdd_cmd = self._nominal_qdd(q_nominal, q, dq)
            self.qcc_cmd = qdd_cmd

            if mass_matrix is None or nonlinear_effects is None:
                return qdd_cmd, source

            return mass_matrix @ qdd_cmd + nonlinear_effects, source

        if mass_matrix is None or nonlinear_effects is None:
            raise ValueError(
                "mass_matrix and nonlinear_effects are required for task-space inverse dynamics"
            )

        # Main branch: student-implemented task-space PD + inverse dynamics.
        tau, qdd_cmd = self._compute_task_space_tau(
            jacobian=jacobian,
            pos_err=pos_err,
            vel_err=vel_err,
            phi_err=phi_err,
            phi_vel_err=phi_vel_err,
            mass_matrix=mass_matrix,
            nonlinear_effects=nonlinear_effects,
        )
        self.qcc_cmd = qdd_cmd

        return tau, source


def _joint_qpos_idx(model: mujoco.MjModel, joint_name: str) -> int:
    jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
    if jid < 0:
        raise ValueError(f"Joint '{joint_name}' not found in MuJoCo model")
    return int(model.jnt_qposadr[jid])


def _joint_qvel_idx(model: mujoco.MjModel, joint_name: str) -> int:
    jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
    if jid < 0:
        raise ValueError(f"Joint '{joint_name}' not found in MuJoCo model")
    return int(model.jnt_dofadr[jid])


def _joint_limits(
    model: mujoco.MjModel, joint_names: Sequence[str]
) -> tuple[np.ndarray, np.ndarray]:
    q_min = np.empty(len(joint_names), dtype=float)
    q_max = np.empty(len(joint_names), dtype=float)
    for index, name in enumerate(joint_names):
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        if jid < 0:
            raise ValueError(f"Joint '{name}' not found in MuJoCo model")
        if model.jnt_limited[jid]:
            q_min[index] = model.jnt_range[jid, 0]
            q_max[index] = model.jnt_range[jid, 1]
        else:
            q_min[index] = -np.pi
            q_max[index] = np.pi
    return q_min, q_max


def _actuator_ids(
    model: mujoco.MjModel,
    actuator_names: Sequence[str] | None,
    joint_names: Sequence[str],
    nj: int,
) -> np.ndarray:
    if actuator_names:
        ids = []
        for name in actuator_names:
            aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
            if aid < 0:
                raise ValueError(f"Actuator '{name}' not found in MuJoCo model")
            ids.append(aid)
        return np.array(ids, dtype=int)

    named_ids: list[int] = []
    all_found = True
    for joint_name in joint_names:
        aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, joint_name)
        if aid < 0:
            all_found = False
            break
        named_ids.append(int(aid))
    if all_found and len(named_ids) == nj:
        return np.array(named_ids, dtype=int)

    if model.nu < nj:
        raise ValueError(
            "Model has fewer actuators than controlled joints; pass --actuator-names"
        )
    return np.arange(nj, dtype=int)


def _maybe_body_id(model: mujoco.MjModel, body_name: str | None) -> int | None:
    if not body_name:
        return None
    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
    return int(bid) if bid >= 0 else None


def _site_id(model: mujoco.MjModel, site_name: str) -> int:
    sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, site_name)
    if sid < 0:
        raise ValueError(f"Site '{site_name}' not found in MuJoCo model")
    return int(sid)


def _body_rotation(mj_data: mujoco.MjData, body_id: int) -> np.ndarray:
    return np.asarray(mj_data.xmat[body_id], dtype=float).reshape(3, 3)


def _site_rotation(mj_data: mujoco.MjData, site_id: int) -> np.ndarray:
    return np.asarray(mj_data.site_xmat[site_id], dtype=float).reshape(3, 3)


def _planar_phi_from_rotation(rotation: np.ndarray) -> float:
    x_axis = rotation[:, 0]
    return float(np.arctan2(-x_axis[2], x_axis[0]))


def run_catch_loop(
    mj_model: mujoco.MjModel,
    mj_data: mujoco.MjData,
    controller: CatchController,
    joint_names: Sequence[str],
    ee_site_name: str,
    source: TargetSource = TargetSource.OBJECT,
    object_body_name: str | None = None,
    mocap_body_name: str = "target_mocap",
    mocap_site_name: str = "target_site",
    actuator_names: Sequence[str] | None = None,
    sim_seconds: float | None = 8.0,
    realtime_viewer=None,
    step_callback: Callable[[mujoco.MjModel, mujoco.MjData, int], None] | None = None,
) -> None:
    """
    Main MuJoCo control loop.

    `step_callback` is an optional hook used by notebook/demo tooling to capture
    per-step data (e.g., rendered frames) without duplicating loop logic.
    """
    ee_site_id = _site_id(mj_model, ee_site_name)
    q_idx = np.array(
        [_joint_qpos_idx(mj_model, name) for name in joint_names], dtype=int
    )
    dq_idx = np.array(
        [_joint_qvel_idx(mj_model, name) for name in joint_names], dtype=int
    )
    controller.set_joint_limits(*_joint_limits(mj_model, joint_names))
    object_v_id = _joint_qvel_idx(
        mj_model, "catch_object_joint"
    )  # any object velocity joint will do
    act_ids = _actuator_ids(mj_model, actuator_names, joint_names, len(joint_names))
    object_body_id = _maybe_body_id(mj_model, object_body_name)
    mocap_body_id = _maybe_body_id(mj_model, mocap_body_name)
    mocap_site_id = mujoco.mj_name2id(
        mj_model, mujoco.mjtObj.mjOBJ_SITE, mocap_site_name
    )

    # set initial position to home
    for idx, q_val in zip(q_idx, controller.q_home):
        mj_data.qpos[idx] = q_val
    mujoco.mj_forward(mj_model, mj_data)

    if mocap_site_id < 0:
        mocap_site_id = None

    if mocap_body_id is None and mocap_site_id is None:
        raise ValueError(
            f"Neither mocap body '{mocap_body_name}' nor mocap site '{mocap_site_name}' exists in model"
        )

    active_source = source
    if active_source == TargetSource.OBJECT and object_body_id is None:
        active_source = TargetSource.MOCAP

    run_forever = realtime_viewer is not None and (
        sim_seconds is None or sim_seconds <= 0
    )
    n_steps = None if run_forever else int(sim_seconds / mj_model.opt.timestep)
    target_pos = None
    step_index = 0
    while True:
        if realtime_viewer is not None and not realtime_viewer.is_running():
            break
        if n_steps is not None and step_index >= n_steps:
            break
        start = perf_counter()
        q = mj_data.qpos[q_idx].copy()
        dq = mj_data.qvel[dq_idx].copy()
        ee_pos = mj_data.site_xpos[ee_site_id].copy()

        if active_source == TargetSource.OBJECT and object_body_id is not None:
            target_pos = mj_data.xpos[object_body_id].copy()
            if mj_data.xpos[object_body_id][2] < controller.catch_cfg.min_height:
                print("Error: Object has fallen below minimum height")
                break  
            # Ball body velocity in world frame (cvel = [wx, wy, wz, vx, vy, vz])
            target_vel = mj_data.qvel[object_v_id : object_v_id + 3].copy()
            target_phi = 0.0
        else:
            if mocap_body_id is not None:
                target_pos = mj_data.xpos[mocap_body_id].copy()
                target_rot = _body_rotation(mj_data, mocap_body_id)
            else:
                target_pos = mj_data.site_xpos[mocap_site_id].copy()
                target_rot = _site_rotation(mj_data, mocap_site_id)
            target_phi = _planar_phi_from_rotation(target_rot)
            target_vel = np.zeros(3, dtype=float)

        mujoco.mj_forward(mj_model, mj_data)
        full_mass = np.zeros((mj_model.nv, mj_model.nv), dtype=float)
        mujoco.mj_fullM(mj_model, full_mass, mj_data.qM)
        mass_matrix = full_mass[np.ix_(dq_idx, dq_idx)]
        nonlinear_effects = mj_data.qfrc_bias[dq_idx].copy()

        tau, active_source = controller.compute_tau_from_ee(
            q=q,
            dq=dq,
            ee_pos=ee_pos,
            target_pos=target_pos,
            target_vel=target_vel,
            source=active_source,
            target_phi=target_phi,
            mass_matrix=mass_matrix,
            nonlinear_effects=nonlinear_effects,
        )

        if mj_model.actuator_ctrllimited.any():
            low = mj_model.actuator_ctrlrange[act_ids, 0]
            high = mj_model.actuator_ctrlrange[act_ids, 1]
            tau = np.clip(tau, low, high)

        mj_data.ctrl[act_ids] = tau
        mujoco.mj_step(mj_model, mj_data)
        step_index += 1

        if step_callback is not None:
            # Callback runs after physics step so captures post-step state.
            step_callback(mj_model, mj_data, step_index)

        if realtime_viewer is not None and realtime_viewer.is_running():
            realtime_viewer.sync()
        while perf_counter() - start < mj_model.opt.timestep:
            pass
