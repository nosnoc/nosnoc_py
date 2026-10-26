"""
Open-loop replay of a saved disc-obstacle OCP solution with nosnoc's Integrator.

Loads ``u`` (and ``x0``) from a ``.npz`` written by ``disc_obstacle.save_solution``,
re-simulates the same CLS model forward in time, and writes a new ``.npz`` under
``results/`` in the same format so ``compare_solutions.py`` can compare
OCP vs simulation (or two simulations).

Examples:
  python integrator.py
  python integrator.py results/ocp_solution.npz
  python integrator.py results/ocp_solution_fesd_true.npz --fesd -M 4
  python integrator.py results/ocp_solution.npz -o results/sim_from_nofesd.npz
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

import nosnoc

from disc_obstacle import (
    RESULTS_DIR,
    DEFAULT_SOLUTION_PATH,
    get_disc_model,
    load_solution,
    Q_DIAG,
    R_DIAG,
    Q_TERMINAL_SCALE,
)

# Default: finer than the OCP's N_FE=2 finite elements per control interval.
DEFAULT_M = 2


def _default_out_path(in_path: Path, use_fesd: bool, M: int) -> Path:
    tag = "fesd" if use_fesd else "fixed"
    return RESULTS_DIR / f"sim_{in_path.stem}_{tag}_M{M}.npz"


def _recompute_tracking_cost(x: np.ndarray, u: np.ndarray, x_ref: np.ndarray) -> float:
    """Rough stage+terminal tracking cost on the saved grids (for logging / compare table)."""
    Q = np.diag(Q_DIAG)
    R = np.diag(R_DIAG)
    # Average running cost over control intervals using left state samples when possible.
    n_u = u.shape[0]
    # Use uniformly spaced indices into x if lengths differ (CLS duplicates times).
    idx = np.linspace(0, len(x) - 1, n_u, dtype=int)
    cost = 0.0
    for k, i in enumerate(idx):
        dx = x[i] - x_ref
        cost += float(dx @ Q @ dx + u[k] @ R @ u[k])
    dxT = x[-1] - x_ref
    cost += float(Q_TERMINAL_SCALE * (dxT @ Q @ dxT))
    return cost


def integrate_solution(
    sol_path=None,
    *,
    out_path=None,
    use_fesd: bool = True,
    M: int = DEFAULT_M,
    n_s: int = 2,
    complementarity_tol: float = 1e-6,
    N_homotopy: int = 15,
    print_level: int = 0,
):
    """
    Load an OCP ``.npz``, replay ``u`` with ``nosnoc.Integrator``, save the sim ``.npz``.

    Parameters
    ----------
    sol_path :
        Path to a saved OCP solution (default: ``results/ocp_solution.npz``).
    out_path :
        Where to write the simulation result. Default:
        ``results/sim_<stem>_fesd|fixed_M<M>.npz``.
    use_fesd :
        If True, Integrator uses FESD (recommended validation setting).
    M :
        Finite elements per control interval (``N_finite_elements``). Larger = finer replay.
    """
    sol_path = Path(sol_path) if sol_path is not None else DEFAULT_SOLUTION_PATH
    out_path = Path(out_path) if out_path is not None else _default_out_path(sol_path, use_fesd, M)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    sol = load_solution(sol_path)
    try:
        u = np.asarray(sol["u"], dtype=float)
        x0 = np.asarray(sol["X0"], dtype=float)
        x_ref = np.asarray(sol["X_REF"], dtype=float)
        T = float(sol["T"])
        N_stages = int(sol["N_stages"])
        if u.shape[0] != N_stages:
            raise ValueError(
                f"u has {u.shape[0]} rows but N_stages={N_stages}; cannot replay."
            )
        meta = {
            "R1": float(sol["R1"]),
            "R2": float(sol["R2"]),
            "R_OB": float(sol["R_OB"]),
            "Q_OB": np.asarray(sol["Q_OB"], dtype=float),
            "source_objective": float(sol["objective"]),
            "source_use_fesd": int(sol["use_fesd"]) if "use_fesd" in sol.files else -1,
            "t_u_ocp": np.asarray(sol["t_u"], dtype=float),
            "x_ocp": np.asarray(sol["x"], dtype=float),
            "t_ocp": np.asarray(sol["t"], dtype=float),
        }
    finally:
        sol.close()

    print(f"Replaying {sol_path.name}: N_stages={N_stages}, T={T}, "
          f"Integrator use_fesd={use_fesd}, M={M}")

    model = get_disc_model()

    opts = nosnoc.Options(
        N_stages=1,
        N_finite_elements=M,
        n_s=n_s,
        rk_scheme=nosnoc.RKScheme.RADAU_IIA,
        use_fesd=use_fesd,
        cls_discretization=nosnoc.ClsDiscretization.FESD_J,
        cross_comp_mode=nosnoc.CrossComplementarityMode.FE_FE,
        no_initial_impacts=True,
        T=T / N_stages,  # overwritten by Integrator from T_sim/N_sim
        print_level=print_level,
    )
    if use_fesd:
        opts.step_equilibration = nosnoc.StepEquilibrationMode.L2_RELAXED_SCALED

    solver_opts = nosnoc.mpccsol.plugins.reg_homotopy.RegHomotopyOptions()
    solver_opts.homotopy_update_slope = 0.2
    solver_opts.complementarity_tol = complementarity_tol
    solver_opts.N_homotopy = N_homotopy
    solver_opts.print_level = print_level

    integrator_opts = nosnoc.FESDIntegratorOptions(
        T_sim=T,
        N_sim=N_stages,
        solver_opts=solver_opts,
        print_level=print_level,
    )

    integrator = nosnoc.Integrator(model, opts, integrator_opts)
    t0 = time.perf_counter()
    t_sim, x_sim, t_full, x_full = integrator.simulate(x0, u=u)
    wall = time.perf_counter() - t0

    # Control grid: same breakpoints as the OCP (one u per stage).
    t_u = meta["t_u_ocp"]
    if len(t_u) != N_stages + 1:
        t_u = np.linspace(0.0, T, N_stages + 1)

    objective = _recompute_tracking_cost(x_sim, u, x_ref)

    payload = {
        "x": np.asarray(x_sim, dtype=float),
        "u": u,
        "t": np.asarray(t_sim, dtype=float),
        "t_u": np.asarray(t_u, dtype=float),
        "x_full": np.asarray(x_full, dtype=float),
        "objective": float(objective),
        "T": T,
        "N_stages": N_stages,
        "N_FE": int(M),
        "n_s": int(n_s),
        "use_fesd": int(bool(use_fesd)),
        "X0": x0,
        "X_REF": x_ref,
        "R1": meta["R1"],
        "R2": meta["R2"],
        "R_OB": meta["R_OB"],
        "Q_OB": meta["Q_OB"],
        "converged": 1,  # completed simulate; per-step fails would have warned
        "wall_time_total": float(wall),
        "is_simulation": 1,
        "source_ocp": np.array(str(sol_path.resolve())),
        "source_objective": meta["source_objective"],
        "source_use_fesd": meta["source_use_fesd"],
        "M": int(M),
        # Keep OCP trajectory alongside for quick residual checks without a second file.
        "x_ocp": meta["x_ocp"],
        "t_ocp": meta["t_ocp"],
    }

    for field in ("lambda_normal", "Lambda_normal", "y_gap"):
        val = integrator.get(field)
        if val is not None:
            payload[field] = np.asarray(val, dtype=float)
    if use_fesd:
        h = integrator.get("h")
        if h is not None:
            payload["h"] = np.asarray(h, dtype=float)

    np.savez_compressed(out_path, **payload)

    # Quick fidelity print vs the OCP trajectory (interpolated).
    t_ocp, x_ocp = meta["t_ocp"], meta["x_ocp"]
    keep = np.ones(t_ocp.shape, dtype=bool)
    keep[1:] &= np.diff(t_ocp) > 1e-14
    x_ocp_i = np.column_stack(
        [np.interp(t_sim, t_ocp[keep], x_ocp[keep, j]) for j in range(x_ocp.shape[1])]
    )
    dx = x_sim - x_ocp_i
    term_pos = float(np.linalg.norm(x_sim[-1, 0:4] - x_ref[0:4]))
    term_state = float(np.linalg.norm(x_sim[-1] - x_ref))

    print(f"Saved simulation to {out_path}")
    print(f"  wall time: {wall:.2f} s")
    print(f"  recomputed tracking cost (approx): {objective:.6g}")
    print(f"  source OCP objective:              {meta['source_objective']:.6g}")
    print(f"  terminal ||q - q_ref|| (sim):       {term_pos:.6g}")
    print(f"  terminal ||x - x_ref|| (sim):       {term_state:.6g}")
    print(f"  max |x_sim - x_ocp| (interp):       {np.max(np.abs(dx)):.4e}")
    print(f"  rms |x_sim - x_ocp| (interp):       {np.sqrt(np.mean(dx**2)):.4e}")
    print("Compare later, e.g.:")
    print(f"  python compare_solutions.py \"{sol_path}\" \"{out_path}\"")

    return out_path, t_sim, x_sim


def main():
    parser = argparse.ArgumentParser(
        description="Replay a saved disc-obstacle OCP solution with nosnoc.Integrator."
    )
    parser.add_argument(
        "sol_path",
        nargs="?",
        type=Path,
        default=DEFAULT_SOLUTION_PATH,
        help=f"Input OCP .npz (default: {DEFAULT_SOLUTION_PATH})",
    )
    parser.add_argument(
        "-o", "--out",
        type=Path,
        default=None,
        help="Output .npz path (default: results/sim_<stem>_...).",
    )
    parser.add_argument(
        "--fesd",
        action="store_true",
        default=True,
        help="Use FESD in the Integrator (default: True).",
    )
    parser.add_argument(
        "--no-fesd",
        action="store_true",
        help="Disable FESD (fixed step) in the Integrator.",
    )
    parser.add_argument(
        "-M",
        type=int,
        default=DEFAULT_M,
        help=f"Finite elements per control interval (default: {DEFAULT_M}).",
    )
    parser.add_argument("--n-s", type=int, default=2, help="RK stages (default: 2).")
    parser.add_argument("--print-level", type=int, default=0)
    args = parser.parse_args()

    use_fesd = not args.no_fesd
    integrate_solution(
        args.sol_path,
        out_path=args.out,
        use_fesd=use_fesd,
        M=args.M,
        n_s=args.n_s,
        print_level=args.print_level,
    )


if __name__ == "__main__":
    main()
