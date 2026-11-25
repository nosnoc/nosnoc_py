"""
Meshcat visualization of the Allegro hand URDF (no control).

Visual meshes in the URDF point at ``package://drake/...`` and are usually
missing locally. This viewer therefore displays the **collision boxes** from
the URDF (which are inline primitives and always load).

Uses ``UrdfRobotModel`` for the neutral configuration / DoF count, and the
same Meshcat display pattern as ``urdf_layer/view_urdf.py``.

Run::

    python visualize_urdf.py

Open the printed Meshcat URL in a browser. Ctrl+C to stop the finger sweep.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pinocchio as pin
from pinocchio.visualize import MeshcatVisualizer

HERE = Path(__file__).resolve().parent
DEFAULT_URDF = HERE / "allegro_hand_description_right.urdf"
URDF_LAYER = HERE.parents[1] / "urdf_layer"
sys.path.insert(0, str(URDF_LAYER))

from urdf_robot_model import UrdfRobotModel  # noqa: E402


class HandViewer:
    """
    Display the Allegro hand using collision geometry as visuals.

    Parameters
    ----------
    urdf_path
        Path to the hand URDF.
    use_collision_as_visual
        If True (default), draw URDF collision boxes. Set False only if you
        have resolved visual meshes (e.g. a local Drake mesh package).
    """

    def __init__(
        self,
        urdf_path: str | Path | None = None,
        *,
        use_collision_as_visual: bool = True,
    ) -> None:
        urdf_path = Path(urdf_path) if urdf_path is not None else DEFAULT_URDF
        urdf_path = urdf_path.resolve()
        if not urdf_path.is_file():
            raise FileNotFoundError(f"URDF not found: {urdf_path}")

        self.robot = UrdfRobotModel(urdf_path, free_flyer=False)
        self.model = self.robot.pinocchio_model
        package_dirs = str(urdf_path.parent)

        if use_collision_as_visual:
            # Inline boxes load without Drake package meshes.
            geom = pin.buildGeomFromUrdf(
                self.model,
                str(urdf_path),
                pin.GeometryType.COLLISION,
                package_dirs=package_dirs,
            )
            self.visual_model = geom
            self.collision_model = geom
            print(
                f"Using {len(geom.geometryObjects)} collision geometries as visuals "
                "(Drake package meshes not required)."
            )
        else:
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

        self.visualizer = MeshcatVisualizer(
            self.model, self.collision_model, self.visual_model,
        )
        # Automatic browser launch can interrupt loading on Windows.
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
        print(f"Displaying: {urdf_path}")
        print(f"Open this URL: {self.visualizer.viewer.url()}")

    def display(self, q: np.ndarray | list[float]) -> None:
        """Show one Pinocchio configuration."""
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
        """
        Play a trajectory once.

        ``q_traj`` has shape ``(nq, frames)``.
        """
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


def _finger_sweep_trajectory(
    robot: UrdfRobotModel,
    duration: float = 6.0,
    dt: float = 0.03,
) -> tuple[np.ndarray, float]:
    """
    Smooth open/close motion inside joint limits (demo only, not a controller).

    Returns ``(q_traj, dt)`` with ``q_traj.shape == (nq, frames)``.
    """
    t = np.arange(0.0, duration, dt)
    nq = robot.n_q
    q0 = robot.q_neutral.copy()
    lo = robot.lower_position_limits
    hi = robot.upper_position_limits

    q_traj = np.tile(q0.reshape(-1, 1), (1, t.size))
    phase = 0.5 * (1.0 - np.cos(2.0 * np.pi * t / duration))  # 0 -> 1 -> 0

    for i in range(nq):
        # Stay inside a safe fraction of the URDF range.
        a = lo[i] if np.isfinite(lo[i]) else -0.5
        b = hi[i] if np.isfinite(hi[i]) else 0.5
        # Pinocchio neutral can sit outside URDF limits (e.g. thumb joint_12).
        q_start = float(np.clip(q0[i], a, b))
        mid = 0.5 * (a + b)
        amp = 0.35 * (b - a)
        target = mid + amp
        q_traj[i, :] = q_start + (target - q_start) * phase

    return q_traj, dt


def main() -> None:
    viewer = HandViewer(DEFAULT_URDF, use_collision_as_visual=True)
    q_traj, dt = _finger_sweep_trajectory(viewer.robot)

    print("Playing a gentle finger sweep (collision-box visuals).")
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
