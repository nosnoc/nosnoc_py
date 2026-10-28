"""
Meshcat visualization for the free-flying Crazyflie.

Run:
    python drone_visualize.py

Opens a Meshcat URL and shows the drone at its neutral pose (identity
quaternion at the origin). Press Enter in the terminal to close.
"""
from __future__ import annotations

import numpy as np
import pinocchio as pin
from pinocchio.visualize import MeshcatVisualizer

from drone_3D_model import DEFAULT_URDF, load_drone, print_model_summary


class DroneViewer:
    """Display free-flyer configurations of the Crazyflie in Meshcat."""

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
