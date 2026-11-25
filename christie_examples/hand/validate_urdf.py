"""
Validate / inspect the Allegro hand URDF through ``UrdfRobotModel``.

Prints joint metadata, coordinate maps, limits, mass matrix / kinematic map
at the neutral configuration, and a raw XML inventory (links, meshes, inertias).
Also runs the same sanity checks used in ``urdf_layer/main.py``.

No control — import + print only.

Run (from this folder, with Pinocchio available)::

    python validate_urdf.py
"""
from __future__ import annotations

import sys
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

import numpy as np
import pinocchio as pin

HERE = Path(__file__).resolve().parent
DEFAULT_URDF = HERE / "allegro_hand_description_right.urdf"
URDF_LAYER = HERE.parents[1] / "urdf_layer"
sys.path.insert(0, str(URDF_LAYER))

from urdf_robot_model import UrdfRobotModel  # noqa: E402


def _as_numpy(value) -> np.ndarray:
    return np.array(value, dtype=float).reshape(
        value.shape if hasattr(value, "shape") else -1
    )


def _check(condition: bool, message: str) -> None:
    status = "OK" if condition else "FAIL"
    print(f"  [{status}] {message}")
    if not condition:
        raise AssertionError(message)


def _fmt_limit(value: float) -> str:
    if not np.isfinite(value):
        return "inf" if value > 0 else "-inf"
    return f"{value:.6g}"


def print_xml_inventory(urdf_path: Path) -> None:
    """Summarize the raw URDF XML (independent of Pinocchio rewriting)."""
    root = ET.parse(urdf_path).getroot()
    print("\n" + "-" * 72)
    print("RAW URDF XML INVENTORY")
    print("-" * 72)
    print(f"robot name: {root.get('name')!r}")

    links = root.findall("link")
    joints = root.findall("joint")
    transmissions = root.findall("transmission")
    print(f"links:         {len(links)}")
    print(f"joints:        {len(joints)}")
    print(f"transmissions: {len(transmissions)}")

    type_counts = Counter(j.get("type") for j in joints)
    print("joint type counts:")
    for jtype, count in sorted(type_counts.items(), key=lambda kv: (kv[0] or "")):
        print(f"  {jtype}: {count}")

    print("\nLinks (mass / inertia present / visual mesh / collision geom):")
    missing_meshes: list[str] = []
    for link in links:
        name = link.get("name")
        inertial = link.find("inertial")
        mass = None
        if inertial is not None:
            mass_el = inertial.find("mass")
            if mass_el is not None and mass_el.get("value") is not None:
                mass = float(mass_el.get("value"))
        has_inertia = (
            inertial is not None and inertial.find("inertia") is not None
        )
        visuals = link.findall("visual")
        collisions = link.findall("collision")
        mesh_names = []
        for visual in visuals:
            geom = visual.find("geometry")
            if geom is None:
                continue
            mesh = geom.find("mesh")
            if mesh is not None and mesh.get("filename"):
                mesh_names.append(mesh.get("filename"))
        for mesh_name in mesh_names:
            # package:// paths are not local files; flag them as unresolved here.
            if mesh_name.startswith("package://") or not Path(mesh_name).is_file():
                missing_meshes.append(f"{name}: {mesh_name}")
        mass_s = f"{mass:.4g}" if mass is not None else "-"
        print(
            f"  {name:20s}  mass={mass_s:>8s}  inertia={'Y' if has_inertia else 'N'}  "
            f"visuals={len(visuals)}  collisions={len(collisions)}  "
            f"meshes={len(mesh_names)}"
        )

    print("\nJoints (name, type, parent -> child, axis, URDF limits):")
    for joint in joints:
        name = joint.get("name")
        jtype = joint.get("type")
        parent = joint.find("parent")
        child = joint.find("child")
        parent_name = parent.get("link") if parent is not None else "?"
        child_name = child.get("link") if child is not None else "?"
        axis_el = joint.find("axis")
        axis = axis_el.get("xyz") if axis_el is not None else "-"
        lim = joint.find("limit")
        if lim is not None:
            lim_s = (
                f"lo={lim.get('lower')} hi={lim.get('upper')} "
                f"vel={lim.get('velocity')} eff={lim.get('effort')}"
            )
        else:
            lim_s = "(no <limit>)"
        print(
            f"  {name:16s}  {jtype:10s}  {parent_name} -> {child_name}  "
            f"axis=[{axis}]  {lim_s}"
        )

    if transmissions:
        print("\nTransmissions:")
        for tr in transmissions:
            j = tr.find("joint")
            a = tr.find("actuator")
            print(
                f"  {tr.get('name')}: joint={j.get('name') if j is not None else '?'}  "
                f"actuator={a.get('name') if a is not None else '?'}"
            )

    print("\nVisual mesh paths:")
    if missing_meshes:
        print(
            f"  {len(missing_meshes)} mesh reference(s) - not resolved on disk "
            "(typical for package://drake/...). Visualization will use collision boxes."
        )
        for entry in missing_meshes[:8]:
            print(f"    {entry}")
        if len(missing_meshes) > 8:
            print(f"    ... ({len(missing_meshes) - 8} more)")
    else:
        print("  all mesh filenames look locally resolvable")


def print_pinocchio_frames(robot: UrdfRobotModel) -> None:
    model = robot.pinocchio_model
    print("\nPinocchio frames (name, type, parent joint):")
    for frame_id, frame in enumerate(model.frames):
        parent_name = (
            model.names[frame.parentJoint]
            if frame.parentJoint < len(model.names)
            else str(frame.parentJoint)
        )
        print(
            f"  [{frame_id:3d}] {frame.name:24s}  type={frame.type!s}  "
            f"parent_joint={parent_name}"
        )


def inspect_robot(label: str, robot: UrdfRobotModel) -> None:
    print("\n" + "=" * 72)
    print(label)
    print("=" * 72)

    print(robot)
    print(f"urdf_path:   {robot.urdf_path}")
    print(f"free_flyer:  {robot.free_flyer}")
    print(f"n_q:         {robot.n_q}")
    print(f"n_v:         {robot.n_v}")
    print(f"njoints:     {robot.pinocchio_model.njoints} (incl. universe)")
    print(f"nbodies:     {robot.pinocchio_model.nbodies}")
    print(f"nframes:     {robot.pinocchio_model.nframes}")
    print(f"q shape:     {robot.q.shape}")
    print(f"v shape:     {robot.v.shape}")
    print(f"x shape:     {robot.x.shape}")
    print(f"N shape:     {robot.N.shape}")
    print(f"M shape:     {robot.M.shape}")
    print(f"unit_constraint_slices: {robot.unit_constraint_slices}")
    print(f"continuous_joint_names: {robot.continuous_joint_names}")

    print("\nCoordinate mapping (q):")
    for index, name in enumerate(robot.q_names):
        lo = robot.lower_position_limits[index]
        hi = robot.upper_position_limits[index]
        print(
            f"  q[{index:2d}] -> {name:16s}  "
            f"[{_fmt_limit(lo)}, {_fmt_limit(hi)}]"
        )

    print("\nCoordinate mapping (v):")
    for index, name in enumerate(robot.v_names):
        vel = robot.velocity_limits[index]
        eff = robot.effort_limits[index]
        print(
            f"  v[{index:2d}] -> {name:16s}  "
            f"abs(v)<={_fmt_limit(vel)}  abs(tau)<={_fmt_limit(eff)}"
        )

    print("\nJoint types (original URDF, incl. fixed):")
    for joint_name, joint_type in robot.joint_types.items():
        print(f"  {joint_name}: {joint_type}")

    print("\nOriginal URDF <limit> tags (pre-rewrite):")
    for joint_name, lims in robot._original_joint_limits.items():
        print(
            f"  {joint_name:16s}  lo={lims['lower']}  hi={lims['upper']}  "
            f"vel={lims['velocity']}  effort={lims['effort']}"
        )

    print("\nCLS state bounds x=[q,v] (first/last few):")
    print(f"  lbx[:4]={robot.lbx[:4]} ... lbx[-4:]={robot.lbx[-4:]}")
    print(f"  ubx[:4]={robot.ubx[:4]} ... ubx[-4:]={robot.ubx[-4:]}")

    q_neutral = robot.q_neutral
    print("\nq_neutral:")
    print(q_neutral)

    N_neutral = _as_numpy(robot.N_fun(q_neutral))
    M_neutral = _as_numpy(robot.M_fun(q_neutral))
    print(f"\nN(q_neutral) diagonal (expect ~1 for Euclidean): {np.diag(N_neutral)}")
    print(f"M(q_neutral) diagonal: {np.diag(M_neutral)}")
    # Note: np.linalg.eigvalsh can hard-crash in some Pinocchio/OpenBLAS Windows
    # builds; report diagonal positivity instead.
    print(
        f"M(q_neutral) diag min/max: "
        f"{float(np.min(np.diag(M_neutral))):.6e} / "
        f"{float(np.max(np.diag(M_neutral))):.6e}"
    )

    if robot.g_unit_norm.numel() > 0:
        g_neutral = _as_numpy(robot.g_unit_norm_fun(q_neutral)).reshape(-1)
        print("\ng_unit_norm(q_neutral):")
        print(g_neutral)
    else:
        g_neutral = np.zeros(0)
        print("\ng_unit_norm: (none — Euclidean model)")

    print_pinocchio_frames(robot)

    print("\nSanity checks:")
    _check(robot.N.shape == (robot.n_q, robot.n_v), f"N.shape == ({robot.n_q}, {robot.n_v})")
    _check(robot.M.shape == (robot.n_v, robot.n_v), f"M.shape == ({robot.n_v}, {robot.n_v})")
    _check(
        robot.x.shape == (robot.n_q + robot.n_v, 1),
        f"x.shape == ({robot.n_q + robot.n_v}, 1)",
    )
    _check(np.allclose(M_neutral, M_neutral.T, atol=1e-10), "M(q_neutral) is symmetric")
    _check(
        len(robot.lbx) == robot.n_q + robot.n_v
        and len(robot.ubx) == robot.n_q + robot.n_v,
        "lbx/ubx have length n_q + n_v",
    )
    finite_pos = np.isfinite(robot.lower_position_limits) & np.isfinite(
        robot.upper_position_limits
    )
    _check(
        np.all(
            robot.lower_position_limits[finite_pos]
            <= robot.upper_position_limits[finite_pos]
        ),
        "lower_position_limits <= upper_position_limits (where finite)",
    )

    for start, stop in robot.unit_constraint_slices:
        norm = np.linalg.norm(q_neutral[start:stop])
        _check(
            np.isclose(norm, 1.0, atol=1e-10),
            f"norm(q[{start}:{stop}]) == 1 at neutral (got {norm})",
        )

    if robot.g_unit_norm.numel() > 0:
        _check(np.allclose(g_neutral, 0.0, atol=1e-10), "g_unit_norm(q_neutral) ~= 0")

    if robot.n_q == robot.n_v and not robot.unit_constraint_slices:
        _check(
            np.allclose(N_neutral, np.eye(robot.n_q), atol=1e-10),
            "N(q_neutral) ~= I for Euclidean n_q == n_v model",
        )

    rng = np.random.default_rng(0)
    v_sample = rng.normal(size=robot.n_v)
    eps = 1e-7
    q_plus = np.asarray(
        pin.integrate(robot.pinocchio_model, q_neutral, eps * v_sample),
        dtype=float,
    ).reshape(-1)
    fd = (q_plus - q_neutral) / eps
    Nv = N_neutral @ v_sample
    _check(
        np.allclose(fd, Nv, atol=1e-5, rtol=1e-4),
        "finite-difference integrate matches N(q) v",
    )


def main() -> None:
    urdf_path = DEFAULT_URDF
    if not urdf_path.is_file():
        raise FileNotFoundError(f"URDF not found: {urdf_path}")

    print_xml_inventory(urdf_path)

    robot = UrdfRobotModel(urdf_path, free_flyer=False)
    inspect_robot(f"UrdfRobotModel import: {urdf_path.name}", robot)

    print("\n" + "=" * 72)
    print("Validation finished.")
    print("=" * 72)


if __name__ == "__main__":
    main()
