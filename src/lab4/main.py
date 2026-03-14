from __future__ import annotations

import argparse
import logging
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np

from .catch_controller import (
    CatchConfig,
    CatchController,
    TargetSource,
    TaskSpaceGains,
    enable_reference_kinematics_if_available,
    run_catch_loop,
)


logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Lab 4 task-space object catching controller")
    parser.add_argument("--joint-names", nargs="+", default=["base_yaw", "joint1", "joint2", "joint3"])
    parser.add_argument("--object-body", default="catch_object", help="MuJoCo body name of the falling object")
    parser.add_argument("--ee-site", default="ee_site", help="MuJoCo end-effector site name")
    parser.add_argument("--mocap-body", default="target_mocap", help="MuJoCo mocap body name (6D target frame)")
    parser.add_argument("--mocap-site", default="target_site", help="MuJoCo mocap target site name")
    parser.add_argument("--actuator-names", nargs="+", default=None, help="Optional actuator names, same order as joints")
    parser.add_argument("--sim-seconds", type=float, default=8.0)
    parser.add_argument("--kp", type=float, default=0.0)
    parser.add_argument("--kd", type=float, default=0.0)
    parser.add_argument("--nominal-kp", type=float, default=100.0)
    parser.add_argument("--nominal-kd", type=float, default=10.0)
    parser.add_argument("--nominal-weight", type=float, default=0.0)
    parser.add_argument("--bowl-offset", type=float, default=0.02)
    parser.add_argument("--high-error-threshold", type=float, default=1.5)
    parser.add_argument(
        "--use-reference-kinematics",
        action="store_true",
        help="Use tests/reference_kinematics.py if present; fallback to CatchController student implementation if missing",
    )
    parser.add_argument("--test-mode", action="store_true", help="Use mocap site target instead of object state")
    parser.add_argument("--headless", action="store_true")
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
    args = parse_args()
    repo_root = Path(__file__).resolve().parents[2]
    scene_path = repo_root / "rsc" / "planar3" / "scene.xml"
    urdf_path = repo_root / "rsc" / "planar3" / "robot.urdf"
    mj_model = mujoco.MjModel.from_xml_path(str(scene_path))
    mj_data = mujoco.MjData(mj_model)
    q_home = np.array([0.0, 0.9, 0.6, -0.6])

    gains = TaskSpaceGains.from_scalars(args.kp , args.kd)
    gains.nominal_kp = args.nominal_kp
    gains.nominal_kd = args.nominal_kd
    gains.nominal_weight = args.nominal_weight

    catch_cfg = CatchConfig(
        bowl_z_offset=args.bowl_offset,
        high_error_threshold=args.high_error_threshold,
    )

    if args.test_mode:
        catch_cfg.gravity = np.zeros(3, dtype=float)

    controller = CatchController(
        q_home=q_home,
        gains=gains,
        catch_cfg=catch_cfg,
    )
    using_reference = enable_reference_kinematics_if_available(
        controller, args.use_reference_kinematics
    )
    if args.use_reference_kinematics and using_reference:
        logger.info("Reference kinematics enabled from tests/reference_kinematics.py")
    elif args.use_reference_kinematics:
        logger.warning(
            "Reference kinematics requested but unavailable; using CatchController implementation"
        )

    source = TargetSource.MOCAP if args.test_mode else TargetSource.OBJECT
    effective_sim_seconds = args.sim_seconds if args.headless else None
    runtime_desc = f"{args.sim_seconds:.2f}s" if args.headless else "infinite (until viewer closes)"

    logger.info(
        "Starting lab4 runtime | mode=%s | scene=%s | urdf=%s | joints=%s | object=%s | ee_site=%s | mocap_body=%s | mocap_site=%s | runtime=%s",
        source.value,
        scene_path,
        urdf_path,
        args.joint_names,
        args.object_body,
        args.ee_site,
        args.mocap_body,
        args.mocap_site,
        runtime_desc,
    )

    if args.headless:
        run_catch_loop(
            mj_model=mj_model,
            mj_data=mj_data,
            controller=controller,
            joint_names=args.joint_names,
            ee_site_name=args.ee_site,
            source=source,
            object_body_name=args.object_body,
            mocap_body_name=args.mocap_body,
            mocap_site_name=args.mocap_site,
            actuator_names=args.actuator_names,
            sim_seconds=args.sim_seconds,
        )
        return

    with mujoco.viewer.launch_passive(mj_model, mj_data) as viewer:
        run_catch_loop(
            mj_model=mj_model,
            mj_data=mj_data,
            controller=controller,
            joint_names=args.joint_names,
            ee_site_name=args.ee_site,
            source=source,
            object_body_name=args.object_body,
            mocap_body_name=args.mocap_body,
            mocap_site_name=args.mocap_site,
            actuator_names=args.actuator_names,
            sim_seconds=effective_sim_seconds,
            realtime_viewer=viewer,
        )


if __name__ == "__main__":
    main()
