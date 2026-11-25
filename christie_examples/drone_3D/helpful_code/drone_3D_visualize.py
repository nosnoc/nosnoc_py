"""
Meshcat visualization for the free-flying Crazyflie (+ optional box and cable).

Replay a saved OCP solution (default ``results/drone_ocp_solution.npz``)::

    python helpful_code/drone_3D_visualize.py

Or from the package::

    python -m helpful_code.drone_3D_visualize

Or call ``DroneViewer.play`` from the OCP runner after a solve.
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

NQ_DRONE = 7
NQ_DRONE_BOX = 10


def print_model_summary(robot) -> None:
    print(f"URDF:      {robot.urdf_path}")
    print(f"n_q, n_v:  {robot.n_q}, {robot.n_v}")
    print(f"q names:   {robot.q_names}")
    print(f"v names:   {robot.v_names}")
    print(f"q_neutral: {robot.q_neutral}")


class DroneViewer:
    """
    Display Crazyflie free-flyer configurations in Meshcat.

    Configurations may be drone-only (length 7) or drone+box (length 10 =
    ``[xyz, quat, box_xyz]``). When length 10, a box marker and cable line are
    updated every frame (the box is a point mass in the OCP, so the cube is
    only an illustrative marker).
    """

    def __init__(
        self,
        robot=None,
        *,
        show_box: bool = True,
        show_cable: bool = True,
        box_size: float = 0.08,
    ) -> None:
        self.robot = robot if robot is not None else load_drone()
        self.model = self.robot.pinocchio_model
        self.show_box = show_box and g is not None
        self.show_cable = show_cable and g is not None
        self.box_size = float(box_size)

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
        self.viewer = self.visualizer.viewer

        # Same Meshcat loading path as urdf_layer/view_urdf.py (avoids
        # mesh-scale issues with loadViewerModel on this Pinocchio build).
        for geometry in self.visual_model.geometryObjects:
            self.visualizer.loadViewerGeometryObject(
                geometry, pin.GeometryType.VISUAL,
            )

        self.data = self.model.createData()
        self.visual_data = self.visual_model.createData()

        if self.show_box:
            s = self.box_size
            self.viewer["box"].set_object(
                g.Box([s, s, s]),
                g.MeshLambertMaterial(color=0xcc6600),
            )
        if self.show_cable:
            # Placeholder; geometry is replaced every frame in `_update_cable`.
            self.viewer["cable"].set_object(
                g.LineSegments(
                    g.PointsGeometry(np.zeros((3, 2))),
                    g.LineBasicMaterial(color=0x808080, linewidth=2),
                )
            )

        # Neutral drone pose; box/cable off until a full state is displayed.
        self.display(self.robot.q_neutral)

        print(f"Mesh: {DEFAULT_URDF.parent / 'cf2.dae'}")
        print(f"Open this URL: {self.visualizer.viewer.url()}")

    def _display_drone(self, q_drone: np.ndarray) -> None:
        q = np.asarray(q_drone, dtype=float).reshape(-1).copy()
        if q.shape != (self.model.nq,) or not np.all(np.isfinite(q)):
            raise ValueError(
                f"Expected {self.model.nq} finite drone configuration values, "
                f"got shape {q.shape}."
            )
        # The OCP does not keep ||quat|| = 1 exactly (see _normalize_quaternion).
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
            self.viewer[node_name].set_transform(world_transform)

    def _update_box(self, box_pos: np.ndarray) -> None:
        if not self.show_box:
            return
        T = np.eye(4)
        T[0:3, 3] = np.asarray(box_pos, dtype=float).reshape(3)
        self.viewer["box"].set_transform(T)

    def _update_cable(self, drone_pos: np.ndarray, box_pos: np.ndarray) -> None:
        if not self.show_cable:
            return
        # Endpoints move independently → rebuild the line geometry each frame.
        vertices = np.column_stack(
            [np.asarray(drone_pos, dtype=float).reshape(3),
             np.asarray(box_pos, dtype=float).reshape(3)]
        )  # (3, 2)
        self.viewer["cable"].set_object(
            g.LineSegments(
                g.PointsGeometry(vertices),
                g.LineBasicMaterial(color=0x808080, linewidth=2),
            )
        )

    def display(self, q: np.ndarray | list[float]) -> None:
        """
        Show one configuration.

        ``q`` may be length 7 (drone only) or 10 (drone + box xyz).
        """
        q = np.asarray(q, dtype=float).reshape(-1)
        if q.size == NQ_DRONE_BOX:
            self._display_drone(q[0:7])
            self._update_box(q[7:10])
            self._update_cable(q[0:3], q[7:10])
        elif q.size == NQ_DRONE:
            self._display_drone(q)
        else:
            raise ValueError(
                f"Expected configuration length {NQ_DRONE} (drone) or "
                f"{NQ_DRONE_BOX} (drone+box), got {q.size}."
            )

    def show_target(self, q_final: np.ndarray, radius: float = 0.04) -> None:
        """Mark drone (and box, if present) target positions."""
        if g is None or tf is None:
            return
        q_final = np.asarray(q_final, dtype=float).reshape(-1)
        self.viewer["target_drone"].set_object(
            g.Sphere(radius), g.MeshLambertMaterial(color=0x00aa00),
        )
        self.viewer["target_drone"].set_transform(
            tf.translation_matrix(q_final[0:3]),
        )
        if q_final.size >= NQ_DRONE_BOX:
            self.viewer["target_box"].set_object(
                g.Sphere(radius * 0.8), g.MeshLambertMaterial(color=0xff8800),
            )
            self.viewer["target_box"].set_transform(
                tf.translation_matrix(q_final[7:10]),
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
            Shape ``(n_frames, n_q)`` or ``(n_q, n_frames)`` with
            ``n_q`` in ``{7, 10}``.
        dt :
            Scalar sample period, or per-interval delays of length ``n_frames-1``.
        """
        q_traj = np.asarray(q_traj, dtype=float)
        if q_traj.ndim != 2:
            raise ValueError("q_traj must be 2-D.")

        if q_traj.shape[1] in (NQ_DRONE, NQ_DRONE_BOX):
            frames = q_traj
        elif q_traj.shape[0] in (NQ_DRONE, NQ_DRONE_BOX):
            frames = q_traj.T
        else:
            raise ValueError(
                f"Expected one axis of length {NQ_DRONE} or {NQ_DRONE_BOX}, "
                f"got {q_traj.shape}."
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


def main(sol_path: Path | str | None = None) -> None:
    """
    Load a saved OCP solution and replay it in Meshcat (drone + box + cable),
    the same way ``run_drone_3d_example`` does after a solve.
    """
    from drone_3D_solution import DEFAULT_SOLUTION_PATH, load_solution

    path = Path(sol_path) if sol_path is not None else DEFAULT_SOLUTION_PATH
    if not path.is_file():
        raise FileNotFoundError(
            f"No saved solution at {path}. Run run_drone_3d_example.py first."
        )

    sol = load_solution(path)
    x = np.asarray(sol["x"], dtype=float)
    t = np.asarray(sol["t"], dtype=float)
    q_final = np.asarray(sol["q_final"], dtype=float).reshape(-1)

    # Configuration slice: drone(7) or drone+box(10).
    nq = q_final.size if q_final.size in (NQ_DRONE, NQ_DRONE_BOX) else NQ_DRONE_BOX
    if x.shape[1] < nq:
        nq = NQ_DRONE if x.shape[1] >= NQ_DRONE else x.shape[1]
    q_traj = x[:, :nq]

    dt = np.diff(t) if t.size > 1 else np.array([float(sol.get("sampling_time", 0.1))])

    robot = load_drone()
    print_model_summary(robot)
    print("-" * 60)
    print(f"Loaded {path}")
    print(f"  frames: {q_traj.shape[0]}, nq: {nq}, T: {t[-1] - t[0]:.2f} s")
    if "objective" in sol:
        print(f"  objective: {float(np.asarray(sol['objective']).item()):.4f}")
    print("-" * 60)

    viewer = DroneViewer(robot, show_box=(nq >= NQ_DRONE_BOX), show_cable=(nq >= NQ_DRONE_BOX))
    viewer.show_target(q_final)
    print("Replaying saved OCP trajectory (Ctrl+C to stop)...")
    try:
        viewer.play(q_traj, dt, loop=False, realtime=True)
        try:
            again = input("Replay in a loop? [y/N] ").strip().lower()
        except EOFError:
            again = ""
        if again in ("y", "yes"):
            viewer.play(q_traj, dt, loop=True, realtime=True)
    except KeyboardInterrupt:
        print("\nStopped Meshcat playback.")
    finally:
        try:
            input("Press Enter to close Meshcat...")
        except (EOFError, KeyboardInterrupt):
            print()
        viewer.close()


if __name__ == "__main__":
    main()
