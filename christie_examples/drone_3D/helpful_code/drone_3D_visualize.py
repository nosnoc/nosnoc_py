"""
Meshcat visualization for the free-flying Crazyflie.

Run alone (neutral pose)::

    python -m helpful_code.drone_3D_visualize

Or from this folder::

    python drone_3D_visualize.py

Or call ``DroneViewer.play`` from the OCP runner to replay a solved trajectory.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pinocchio as pin
from pinocchio.visualize import MeshcatVisualizer

HELPFUL_PATH = Path(__file__).resolve().parent
DRONE_3D_PATH = HELPFUL_PATH.parent
sys.path.insert(0, str(DRONE_3D_PATH))

try:
    import meshcat.geometry as g
    import meshcat.transformations as tf
except ImportError:  # meshcat is normally pulled in by pinocchio.visualize
    g = None
    tf = None

from drone_3D_model import DEFAULT_URDF, load_drone  # noqa: E402


def print_model_summary(robot) -> None:
    print(f"URDF:      {robot.urdf_path}")
    print(f"n_q, n_v:  {robot.n_q}, {robot.n_v}")
    print(f"q names:   {robot.q_names}")
    print(f"v names:   {robot.v_names}")
    print(f"q_neutral: {robot.q_neutral}")


class DroneViewer:
    """Display free-flyer configurations / trajectories of the Crazyflie in Meshcat."""

    def __init__(self, robot=None) -> None:
        self.robot = robot if robot is not None else load_drone()
        self.model = self.robot.pinocchio_model
        urdf_path = self.robot.urdf_path
        package_dir = str(urdf_path.parent)

        self.visual_model = pin.buildGeomFromUrdf(
            self.model, str(urdf_path), pin.GeometryType.VISUAL,
            package_dirs=package_dir,
        )
        collision_model = pin.buildGeomFromUrdf(
            self.model, str(urdf_path), pin.GeometryType.COLLISION,
            package_dirs=package_dir,
        )

        self.visualizer = MeshcatVisualizer(
            self.model, collision_model, self.visual_model,
        )
        # Auto-open can stall on some Windows setups; print the URL instead.
        self.visualizer.initViewer(open=False)
        self.visualizer.viewerRootNodeName = "pinocchio"
        self.visualizer.viewerVisualGroupName = "pinocchio/visuals"

        # Same Meshcat loading path as urdf_layer/view_urdf.py (avoids
        # mesh-scale issues with loadViewerModel on this Pinocchio build).
        for geometry in self.visual_model.geometryObjects:
            self.visualizer.loadViewerGeometryObject(
                geometry, pin.GeometryType.VISUAL,
            )

        self.data = self.model.createData()
        self.visual_data = self.visual_model.createData()
        self.display(self.robot.q_neutral)

        print(f"Mesh: {DEFAULT_URDF.parent / 'cf2.dae'}")
        print(f"Open this URL: {self.visualizer.viewer.url()}")

    def display(self, q: np.ndarray | list[float]) -> None:
        """Show one free-flyer configuration ``q`` of length ``n_q``."""
        q = np.asarray(q, dtype=float).reshape(-1)
        if q.shape != (self.model.nq,) or not np.all(np.isfinite(q)):
            raise ValueError(
                f"Expected {self.model.nq} finite configuration values, "
                f"got shape {q.shape}."
            )

        # The OCP does not keep ||quat|| = 1 exactly (see _normalize_quaternion).
        q = q.copy()
        q[3:7] /= np.linalg.norm(q[3:7])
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
                dtype=float, copy=True,
            )
            world_transform[:3, :3] *= np.asarray(geometry.meshScale, dtype=float)
            self.visualizer.viewer[node_name].set_transform(world_transform)

    def show_target(self, q_final: np.ndarray, radius: float = 0.04) -> None:
        """Mark the target world position with a small sphere (if meshcat is available)."""
        if g is None or tf is None:
            return
        q_final = np.asarray(q_final, dtype=float).reshape(-1)
        self.visualizer.viewer["target"].set_object(
            g.Sphere(radius), g.MeshLambertMaterial(color=0x00aa00),
        )
        self.visualizer.viewer["target"].set_transform(
            tf.translation_matrix(q_final[0:3]),
        )

    def play(
        self,
        q_traj: np.ndarray,
        dt: float | np.ndarray,
        *,
        loop: bool = False,
        realtime: bool = True,
    ) -> None:
        """
        Replay a configuration trajectory.

        Parameters
        ----------
        q_traj :
            Shape ``(n_frames, n_q)`` or ``(n_q, n_frames)``.
        dt :
            Scalar sample period, or per-interval delays of length ``n_frames-1``.
        """
        q_traj = np.asarray(q_traj, dtype=float)
        if q_traj.ndim != 2:
            raise ValueError("q_traj must be 2-D.")
        if q_traj.shape[1] == self.model.nq:
            frames = q_traj
        elif q_traj.shape[0] == self.model.nq:
            frames = q_traj.T
        else:
            raise ValueError(
                f"Expected one axis of length n_q={self.model.nq}, got {q_traj.shape}."
            )
        if frames.shape[0] < 1 or not np.all(np.isfinite(frames)):
            raise ValueError("q_traj must contain at least one finite frame.")

        if np.isscalar(dt):
            delays = np.full(max(frames.shape[0] - 1, 0), float(dt))
        else:
            delays = np.asarray(dt, dtype=float).reshape(-1)
            if delays.shape[0] != frames.shape[0] - 1:
                raise ValueError(
                    f"dt array length must be n_frames-1={frames.shape[0] - 1}, "
                    f"got {delays.shape[0]}."
                )

        def _once() -> None:
            start = time.perf_counter()
            elapsed = 0.0
            for k in range(frames.shape[0]):
                if realtime and k > 0:
                    elapsed += delays[k - 1]
                    sleep = start + elapsed - time.perf_counter()
                    if sleep > 0:
                        time.sleep(sleep)
                self.display(frames[k])

        try:
            while True:
                _once()
                if not loop:
                    break
        except KeyboardInterrupt:
            print("\nStopped Meshcat playback.")

    def close(self) -> None:
        window = self.visualizer.viewer.window
        if callable(getattr(window, "close", None)):
            window.close()
        else:
            window.zmq_socket.close(linger=0)
            if window.server_proc is not None:
                window.server_proc.terminate()
                window.server_proc.wait()


def main() -> None:
    robot = load_drone()
    print_model_summary(robot)
    print("-" * 60)

    viewer = DroneViewer(robot)
    try:
        input("Drone shown at neutral pose. Press Enter to close...")
    except KeyboardInterrupt:
        print()
    finally:
        viewer.close()


if __name__ == "__main__":
    main()
