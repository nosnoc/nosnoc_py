"""
Validate / inspect ``spinner_friction.urdf`` through ``UrdfRobotModel``.

Prints joint metadata, coordinate maps, limits, mass / kinematic maps at
neutral, XML inventory, and the same sanity checks as ``urdf_layer/main.py``.

No control -- import + print only.

Run::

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
DEFAULT_URDF = HERE / "spinner_friction.urdf"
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


def _geom_summary(geometry_el: ET.Element | None) -> str:
    if geometry_el is None:
        return "-"
    for tag in ("sphere", "cylinder", "box", "capsule", "mesh"):
        child = geometry_el.find(tag)
        if child is None:
            continue
        if tag == "sphere":
            return f"sphere(r={child.get('radius')})"
        if tag == "cylinder":
            return f"cylinder(L={child.get('length')}, r={child.get('radius')})"
        if tag == "box":
            return f"box({child.get('size')})"
        if tag == "capsule":
            return f"capsule(L={child.get('length')}, r={child.get('radius')})"
        if tag == "mesh":
            return f"mesh({child.get('filename')})"
    return "(empty geometry)"


def print_xml_inventory(urdf_path: Path) -> None:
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

    print("\nLinks (mass / visuals / collisions):")
    for link in links:
        name = link.get("name")
        inertial = link.find("inertial")
        mass = None
        if inertial is not None:
            mass_el = inertial.find("mass")
            if mass_el is not None and mass_el.get("value") is not None:
                mass = float(mass_el.get("value"))
        has_inertia = inertial is not None and inertial.find("inertia") is not None
        visuals = link.findall("visual")
        collisions = link.findall("collision")
        mass_s = f"{mass:.4g}" if mass is not None else "-"
        print(
            f"  {name:16s}  mass={mass_s:>8s}  inertia={'Y' if has_inertia else 'N'}  "
            f"visuals={len(visuals)}  collisions={len(collisions)}"
        )
        for i, visual in enumerate(visuals):
            print(f"      visual[{i}]: {_geom_summary(visual.find('geometry'))}")
        for i, coll in enumerate(collisions):
            print(f"      collision[{i}]: {_geom_summary(coll.find('geometry'))}")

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
        dyn = joint.find("dynamics")
        lim_s = (
            f"lo={lim.get('lower')} hi={lim.get('upper')} "
            f"vel={lim.get('velocity')} eff={lim.get('effort')}"
            if lim is not None
            else "(no <limit>)"
        )
        damp = dyn.get("damping") if dyn is not None else "-"
        print(
            f"  {name:16s}  {jtype:10s}  {parent_name} -> {child_name}  "
            f"axis=[{axis}]  damping={damp}  {lim_s}"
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
        print("\ng_unit_norm: (none -- Euclidean model; continuous joints rewritten)")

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
    _check(
        set(robot.continuous_joint_names) == {"theta_one", "theta_two", "theta_three"},
        "three continuous joints rewritten (theta_one/two/three)",
    )
    # Continuous joints intentionally get huge artificial position bounds.
    for name in robot.continuous_joint_names:
        idx = robot.q_names.index(name)
        _check(
            abs(robot.lower_position_limits[idx]) > 1e50
            and abs(robot.upper_position_limits[idx]) > 1e50,
            f"{name} position limits left effectively unbounded after rewrite",
        )

    finite_pos = np.isfinite(robot.lower_position_limits) & np.isfinite(
        robot.upper_position_limits
    )
    if np.any(finite_pos):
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
