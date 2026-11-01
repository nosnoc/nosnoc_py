"""
Meshcat visualization of ``spinner_friction.urdf`` (no control).

Visual geometries are inline primitives (spheres / cylinders), so they load
without external mesh packages. Uses ``UrdfRobotModel`` for neutral config /
DoF count and the same Meshcat display pattern as ``urdf_layer/view_urdf.py``.

Run::

    python visualize_urdf.py

Open the printed Meshcat URL. Ctrl+C to stop the demo motion.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pinocchio as pin
from pinocchio.visualize import MeshcatVisualizer

HERE = Path(__file__).resolve().parent
DEFAULT_URDF = HERE / "spinner_friction.urdf"
URDF_LAYER = HERE.parents[1] / "urdf_layer"
sys.path.insert(0, str(URDF_LAYER))

from urdf_robot_model import UrdfRobotModel  # noqa: E402


class SpinnerViewer:
    """Display the finger-spinner using URDF visual primitives."""

    def __init__(self, urdf_path: str | Path | None = None) -> None:
        urdf_path = Path(urdf_path) if urdf_path is not None else DEFAULT_URDF
        urdf_path = urdf_path.resolve()
        if not urdf_path.is_file():
            raise FileNotFoundError(f"URDF not found: {urdf_path}")

        self.robot = UrdfRobotModel(urdf_path, free_flyer=False)
        self.model = self.robot.pinocchio_model
        package_dirs = str(urdf_path.parent)

        self.visual_model = pin.buildGeomFromUrdf(
            self.model,
            str(urdf_path),
            pin.GeometryType.VISUAL,
            package_dirs=package_dirs,
        )
        self.collision_model = pin.buildGeomFromUrdf(
            self.model,
            str(urdf_path),
            pin.GeometryType.COLLISION,
            package_dirs=package_dirs,
        )
        print(
            f"Visual geoms: {len(self.visual_model.geometryObjects)}  |  "
            f"Collision geoms: {len(self.collision_model.geometryObjects)}"
        )

        self.visualizer = MeshcatVisualizer(
            self.model, self.collision_model, self.visual_model,
        )
        self.visualizer.initViewer(open=False)
        self.visualizer.viewerRootNodeName = "pinocchio"
        self.visualizer.viewerVisualGroupName = "pinocchio/visuals"

        for geometry in self.visual_model.geometryObjects:
            self.visualizer.loadViewerGeometryObject(
                geometry, pin.GeometryType.VISUAL,
            )

        self.data = self.model.createData()
        self.visual_data = self.visual_model.createData()
        self.display(self.robot.q_neutral)

        print(f"Robot: {self.robot}")
        print(f"q_names: {self.robot.q_names}")
        print(f"Displaying: {urdf_path}")
        print(f"Open this URL: {self.visualizer.viewer.url()}")

    def display(self, q: np.ndarray | list[float]) -> None:
        q = np.asarray(q, dtype=float).reshape(-1)
        if q.shape != (self.model.nq,) or not np.all(np.isfinite(q)):
            raise ValueError(
                f"Expected {self.model.nq} finite configuration values, got {q.shape}."
            )

        pin.forwardKinematics(self.model, self.data, q)
        pin.updateGeometryPlacements(
            self.model, self.data, self.visual_model, self.visual_data,
        )
        for geometry_id, geometry in enumerate(self.visual_model.geometryObjects):
            node_name = self.visualizer.getViewerNodeName(
                geometry, pin.GeometryType.VISUAL,
            )
            world_transform = np.array(
                self.visual_data.oMg[geometry_id].homogeneous,
                dtype=float,
                copy=True,
            )
            world_transform[:3, :3] *= np.asarray(geometry.meshScale, dtype=float)
            self.visualizer.viewer[node_name].set_transform(world_transform)

    def play(self, q_traj: np.ndarray, dt: float) -> None:
        """Play trajectory of shape ``(nq, frames)`` once."""
        q_traj = np.asarray(q_traj, dtype=float)
        if (
            q_traj.ndim != 2
            or q_traj.shape[0] != self.model.nq
            or q_traj.shape[1] == 0
            or not np.all(np.isfinite(q_traj))
        ):
            raise ValueError(
                f"Expected finite trajectory of shape ({self.model.nq}, frames)."
            )
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError("dt must be finite and > 0.")

        start = time.perf_counter()
        for k in range(q_traj.shape[1]):
            delay = start + k * dt - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
            self.display(q_traj[:, k])

    def close(self) -> None:
        window = self.visualizer.viewer.window
        if callable(getattr(window, "close", None)):
            window.close()
        else:
            window.zmq_socket.close(linger=0)
            if window.server_proc is not None:
                window.server_proc.terminate()
                window.server_proc.wait()


def _demo_trajectory(
    robot: UrdfRobotModel,
    duration: float = 6.0,
    dt: float = 0.03,
) -> tuple[np.ndarray, float]:
    """
    Smooth finger + free spinner motion (demo only, not a controller).

    Continuous joints are unbounded, so we use a mild sinusoidal sweep.
    """
    t = np.arange(0.0, duration, dt)
    nq = robot.n_q
    q_traj = np.zeros((nq, t.size))

    # Prefer named joints if present; else fall back by index.
    name_to_idx = {name: i for i, name in enumerate(robot.q_names)}

    def set_joint(name: str, values: np.ndarray) -> None:
        if name in name_to_idx:
            q_traj[name_to_idx[name], :] = values

    set_joint("theta_one", 0.6 * np.sin(2.0 * np.pi * t / duration))
    set_joint("theta_two", 0.9 * np.sin(2.0 * np.pi * t / duration + 0.7))
    # Passive spinner free-spins faster for visual clarity.
    set_joint("theta_three", 2.0 * np.pi * t / duration)

    return q_traj, dt


def main() -> None:
    viewer = SpinnerViewer(DEFAULT_URDF)
    q_traj, dt = _demo_trajectory(viewer.robot)

    print("Playing finger + spinner demo motion.")
    print("Open the URL above; press Ctrl+C to stop.")
    try:
        while True:
            viewer.play(q_traj, dt)
            time.sleep(dt)
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        viewer.close()


if __name__ == "__main__":
    main()
