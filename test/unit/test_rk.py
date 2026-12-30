import unittest

import casadi as ca
import numpy as np
from parameterized import parameterized

import nosnoc
from nosnoc.rk import IntegralRKRepresentation


class TestIntegralRKRepresentation(unittest.TestCase):
    @parameterized.expand([
        (n_s, rk_scheme)
        for n_s in range(1, 10)
        for rk_scheme in nosnoc.RKScheme
    ])
    def test_quadrature_integrates_polynomials(self, n_s, rk_scheme):
        rk = IntegralRKRepresentation(n_s, rk_scheme)
        order = 2*n_s - 1 if rk_scheme == nosnoc.RKScheme.RADAU_IIA else 2*n_s
        integrals = [
            np.dot(rk.B[1:, 0], rk.colloc_points()**degree)
            for degree in range(order)
        ]
        np.testing.assert_allclose(
            integrals, [1.0/(degree + 1) for degree in range(order)],
            atol=1e-9, rtol=0,
        )

    def test_stationary_ocp_objective(self):
        q, v = ca.SX.sym("q"), ca.SX.sym("v")
        model = nosnoc.model.Cls(
            x=ca.vertcat(q, v), x0=np.array([1, 0]), q=q, v=v,
            f_v=ca.SX(0), f_c=q, e=0, f_q=q**2, f_q_T=10*q**2,
        )
        opts = nosnoc.Options(
            rk_scheme=nosnoc.RKScheme.RADAU_IIA, n_s=1, use_fesd=False,
            N_stages=1, N_finite_elements=1, T=1.0, print_level=0,
        )
        solver = nosnoc.OcpSolver(
            model, opts, nosnoc.mpccsol.plugins.reg_homotopy.RegHomotopyOptions()
        )
        dtp = solver.dtp
        for index in dtp.w.x.ind_map:
            dtp.w.x[index].init = np.array([1, 0])
        objective = ca.Function("objective", [dtp.w.sym, dtp.p.sym], [dtp.f])

        # q(t) = 1 gives a running cost of 1 and a terminal cost of 10.
        self.assertAlmostEqual(float(objective(dtp.w.init, dtp.p.val)), 11.0)
