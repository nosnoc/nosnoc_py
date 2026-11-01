"""
Load the Crazyflie URDF as a free-flying UrdfRobotModel.
this only wraps the URDF layer and points at the local mesh assets.
"""
from __future__ import annotations

import sys
from pathlib import Path

LOCAL_PATH = Path(__file__).resolve().parent          # .../pure_drone/helpful_code
PURE_DRONE_PATH = LOCAL_PATH.parent                   # .../pure_drone
ASSETS_PATH = PURE_DRONE_PATH / "assets"
DEFAULT_URDF = ASSETS_PATH / "cf2x.urdf"

# Reuse the existing urdf_layer without modifying it.
# helpful_code/ -> pure_drone/ -> drone_3D/ -> christie_examples/ -> repo root
sys.path.append(str(PURE_DRONE_PATH.parent.parent.parent / "urdf_layer"))

from urdf_robot_model import UrdfRobotModel  # noqa: E402


def load_drone(urdf_path: Path | str | None = None) -> UrdfRobotModel:
    """
    Load ``cf2x.urdf`` with a free-flying root (xyz + quaternion).

    The URDF itself has no floating joint; ``free_flyer=True`` prepends
    Pinocchio's ``JointModelFreeFlyer``.
    """
    path = Path(urdf_path) if urdf_path is not None else DEFAULT_URDF
    path = path.resolve()
    if not path.is_file():
        raise FileNotFoundError(f"URDF not found: {path}")
    return UrdfRobotModel(path, free_flyer=True)


def print_model_summary(robot: UrdfRobotModel) -> None:
    """Print dimensions and neutral free-flyer configuration."""
    print(f"URDF:      {robot.urdf_path}")
    print(f"n_q, n_v:  {robot.n_q}, {robot.n_v}")
    print(f"q names:   {robot.q_names}")
    print(f"v names:   {robot.v_names}")
    print(f"q_neutral: {robot.q_neutral}")
    print(f"q: {robot.q}")
    print(f"v: {robot.v}")

    print("\nJoint limits:")
    print(f"  lower position: {robot.lower_position_limits}")
    print(f"  upper position: {robot.upper_position_limits}")
    print(f"  velocity:       {robot.velocity_limits}")
    print(f"  effort:         {robot.effort_limits}")

if __name__ == "__main__":
    drone = load_drone()
    print_model_summary(drone)
