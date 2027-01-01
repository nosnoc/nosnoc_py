from typing import override
from warnings import warn

import casadi as ca
import numpy as np

from .base import Base
from vdx.vartypes import *

from ..nosnoc_types import RKRepresentation, CrossComplementarityMode, StepEquilibrationMode, ClsDiscretization, RKScheme


class Pds(Base):
    r"""
    Discrete time problem (MPCC) for a Projected Dynamical System.
    """

    def __init__(self, dcs, opts):
        super().__init__(dcs, opts)
        if opts.use_fesd and not self.rk.is_right_boundary_explicit():
            raise RuntimeError("FESD for a PDS requires an RK scheme whose last stage point is the end of the "
                               "finite element (c_{n_s} = 1), e.g. rk_scheme = RADAU_IIA.")

    @override
    def _create_variables(self):
        opts = self.opts
        dims = self.dcs.dims
        rbp = self.rbp

        self._create_global_variables()
        self._create_initial_variables()
        self._create_speed_of_time_variables()
        self._create_u()

        for ii in range(1, opts.N_stages+1):
            self._create_h(ii)
            self._create_xvz(ii)

            self.w.lambda_normal[ii,range(1,opts.N_finite_elements[ii-1]+1),range(1,opts.n_s+1)] = Primal(
                "lambda_normal", dims.n_c, lb=0.0, ub=opts.ub_lambda_normal, init=opts.initial_lambda_normal)
            self.w.y_gap[ii,range(1,opts.N_finite_elements[ii-1]+1),range(1,opts.n_s+rbp+1)] = Primal(
                "y_gap", dims.n_c, lb=0.0, ub=opts.ub_y_gap, init=opts.initial_y_gap)

            if opts.use_fesd and opts.step_equilibration == StepEquilibrationMode.LINEAR_COMPLEMENTARITY:
                fe_range = range(2, opts.N_finite_elements[ii-1]+1)
                self.w.B_max[ii,fe_range] = Primal('B_max', dims.n_c, lb=-np.inf, ub=np.inf)
                self.w.pi_c[ii,fe_range] = Primal('pi_c', dims.n_c, lb=-np.inf, ub=np.inf)
                self.w.pi_lambda[ii,fe_range] = Primal('pi_lambda', dims.n_c, lb=-np.inf, ub=np.inf)
                self.w.c_mult[ii,fe_range] = Primal('c_mult', dims.n_c, lb=0, ub=np.inf)
                self.w.lambda_mult[ii,fe_range] = Primal('lambda_mult', dims.n_c, lb=0, ub=np.inf)
                self.w.eta[ii,fe_range] = Primal('eta', dims.n_c, lb=0, ub=np.inf)
                self.w.nu[ii,fe_range] = Primal('nu', 1, lb=0, ub=np.inf)

        self._handle_x_box_constraints()

   
    

    @override
    def _get_rk_stage_z(self, ii, jj, kk):
        if self.opts.rk_representation == RKRepresentation.INTEGRAL:
            return ca.vertcat(
                self.w.x[ii,jj,kk],
                self.w.z[ii,jj,kk],
                self.w.lambda_normal[ii,jj,kk],
                self.w.y_gap[ii,jj,kk],
            )
        elif self.opts.rk_representation == RKRepresentation.DIFFERENTIAL:
            return ca.vertcat(
                self.w.v[ii,jj,kk],
                self.w.z[ii,jj,kk],
                self.w.lambda_normal[ii,jj,kk],
                self.w.y_gap[ii,jj,kk],
            )
        elif self.opts.rk_representation == RKRepresentation.DIFFERENTIAL_LIFT_X:
            return ca.vertcat(
                self.w.v[ii,jj,kk],
                self.w.x[ii,jj,kk],
                self.w.z[ii,jj,kk],
                self.w.lambda_normal[ii,jj,kk],
                self.w.y_gap[ii,jj,kk],
            )

    @override
    def _generate_direct_transcription_constraints(self):
        opts, dcs = self.opts, self.dcs
        x_prev = self.w.x[0,0,opts.n_s].sym
        
        for ii in range(1, opts.N_stages+1):
            s_sot = self._get_stage_sot(ii)
            for jj in range(1, opts.N_finite_elements[ii-1]+1):
                h = self._get_fe_h(ii, jj)
                x_end, q_end, dynamic, algebraic = self.rk.collocation_constraints(
                    x_prev, self._build_z(ii, jj), self._build_prk(ii, jj), h,
                    dcs.f_x_rk, dcs.f_q_rk, dcs.g_rk, sot=s_sot)
                
                for kk in range(1, opts.n_s+1):
                    self.g.dynamic[ii,jj,kk]  = Constraint(dynamic[kk-1])     
                    self.g.algebraic[ii,jj,kk] = self._algebraic_constraint(algebraic[kk-1])

                    self._rk_stage_path_constraints(ii, jj, kk)

                self.f += q_end                                                
                x_ii_jj_end = self._get_x_end(ii, jj)

                if not self.rk.is_right_boundary_explicit():
                    self.g.dynamic[ii,jj,opts.n_s+1] = Constraint(x_end - x_ii_jj_end)
                    
                self._fe_path_constraints(ii, jj)
                x_prev = x_ii_jj_end                                         
            self._numerical_time_constraints(ii)
            self._stage_path_constraints(ii)
        self._terminal_constraint()
        self._terminal_objective()
        self._terminal_numerical_time_constraints()


    @override
    def _generate_complementarity_constraints(self):
        opts = self.opts

        if opts.use_fesd:
            if opts.cross_comp_mode == CrossComplementarityMode.STAGE_STAGE:
                self.__stage_stage()
            elif opts.cross_comp_mode == CrossComplementarityMode.FE_STAGE:
                self.__fe_stage()
            elif opts.cross_comp_mode == CrossComplementarityMode.STAGE_FE:
                self.__stage_fe()
            elif opts.cross_comp_mode == CrossComplementarityMode.FE_FE:
                self.__fe_fe()
        else:
            self.__standard()

    def __finite_elements(self):
        """
        Yield (ii, jj, prev) for every finite element, where prev is the index (ii, jj) of the
        preceding finite element, also across control stages, or None for the first one.
        """
        opts = self.opts
        prev = None
        for ii in range(1, opts.N_stages+1):
            for jj in range(1, opts.N_finite_elements[ii-1]+1):
                yield ii, jj, prev
                prev = (ii, jj)

    def __stage_vars(self, ii, jj):
        n_s = self.opts.n_s
        lam = [self.w.lambda_normal[ii,jj,kk].sym for kk in range(1, n_s+1)]
        y = [self.w.y_gap[ii,jj,kk].sym for kk in range(1, n_s+1)]
        return lam, y

    def __prev_vars(self, prev):
        """lambda and gap at the last stage point of the previous finite element, i.e. at x_{n,0}."""
        if prev is None:
            return [], []
        n_s = self.opts.n_s
        return [self.w.lambda_normal[prev[0],prev[1],n_s].sym], [self.w.y_gap[prev[0],prev[1],n_s].sym]

    def __add_cross_comp(self, ii, jj, G, H):
        self.G.cross_comp[ii,jj] = CConstraint(ca.vertcat(*G))
        self.H.cross_comp[ii,jj] = CConstraint(ca.vertcat(*H))

    def __stage_stage(self):
        for ii, jj, prev in self.__finite_elements():
            lam, y = self.__stage_vars(ii, jj)
            lam_prev, y_prev = self.__prev_vars(prev)
            G, H = [], []
            for lam_k in lam:
                for y_r in y_prev + y:
                    G.append(lam_k)
                    H.append(y_r)
            for lam_p in lam_prev:
                for y_r in y:
                    G.append(lam_p)
                    H.append(y_r)
            self.__add_cross_comp(ii, jj, G, H)

    def __fe_stage(self):
        for ii, jj, prev in self.__finite_elements():
            lam, y = self.__stage_vars(ii, jj)
            lam_prev, y_prev = self.__prev_vars(prev)
            sum_lambda = sum(lam_prev + lam[1:], lam[0])
            G = [sum_lambda for _ in y_prev + y]
            self.__add_cross_comp(ii, jj, G, y_prev + y)

    def __stage_fe(self):
        for ii, jj, prev in self.__finite_elements():
            lam, y = self.__stage_vars(ii, jj)
            lam_prev, y_prev = self.__prev_vars(prev)
            sum_y = sum(y_prev + y[1:], y[0])
            H = [sum_y for _ in lam_prev + lam]
            self.__add_cross_comp(ii, jj, lam_prev + lam, H)

    def __fe_fe(self):
        for ii, jj, prev in self.__finite_elements():
            lam, y = self.__stage_vars(ii, jj)
            lam_prev, y_prev = self.__prev_vars(prev)
            sum_lambda = sum(lam_prev + lam[1:], lam[0])
            sum_y = sum(y_prev + y[1:], y[0])
            self.__add_cross_comp(ii, jj, [sum_lambda], [sum_y])

    def __standard(self):
        opts = self.opts
        for ii in range(1, opts.N_stages+1):
            for jj in range(1, opts.N_finite_elements[ii-1] + 1):
                for kk in range(1, opts.n_s+1):
                    self.G.standard_comp[ii,jj,kk] = CConstraint(self.w.lambda_normal[ii,jj,kk].sym)
                    self.H.standard_comp[ii,jj,kk] = CConstraint(self.w.y_gap[ii,jj,kk].sym)

    @override
    def _generate_step_equilibration_constraints(self):
        opts = self.opts

        if not opts.use_fesd:
            return

        if opts.step_equilibration == StepEquilibrationMode.HEURISTIC_MEAN:
            self._heuristic_mean()
        elif opts.step_equilibration == StepEquilibrationMode.HEURISTIC_DELTA:
            self._heuristic_diff()
        elif opts.step_equilibration == StepEquilibrationMode.L2_RELAXED_SCALED:
            self._l2_relaxed_scaled()
        elif opts.step_equilibration == StepEquilibrationMode.L2_RELAXED:
            self._l2_relaxed()
        elif opts.step_equilibration == StepEquilibrationMode.DIRECT:
            self._direct()
        elif opts.step_equilibration == StepEquilibrationMode.DIRECT_HOMOTOPY:
            raise NotImplementedError("Direct homotopy step-eq mode not currently implemented for PDS.")
        elif opts.step_equilibration == StepEquilibrationMode.LINEAR_COMPLEMENTARITY:
            self.__linear_complementarity()

    def __sigmas(self, ii, jj):
        """Backward and forward sums of the gap and lambda around the boundary between FE jj-1 and jj."""
        sigma_c_B = ca.sum2(self.w.y_gap[ii,jj-1,:].sym)
        sigma_lambda_B = ca.sum2(self.w.lambda_normal[ii,jj-1,:].sym)
        sigma_c_F = ca.sum2(self.w.y_gap[ii,jj,:].sym)
        sigma_lambda_F = ca.sum2(self.w.lambda_normal[ii,jj,:].sym)
        return sigma_c_B, sigma_c_F, sigma_lambda_B, sigma_lambda_F

    @override
    def _get_eta(self, ii, jj):
        """
        Switch indicator at the boundary between FE jj-1 and jj.
        Positive if no switch happens, zero otherwise.
        """
        sigma_c_B, sigma_c_F, sigma_lambda_B, sigma_lambda_F = self.__sigmas(ii, jj)
        nu = sigma_c_B*sigma_c_F + sigma_lambda_B*sigma_lambda_F
        eta = 1
        for kk in range(nu.size1()):
            eta = eta*nu[kk]
        return eta

    def __linear_complementarity(self):
        """
        Step equilibration as a mixed linear complementarity problem:
        nu is positive iff some constraint switches at the boundary, and -nu*M <= h_{n-1} - h_n <= nu*M.
        """
        opts = self.opts
        n_c = self.dcs.dims.n_c
        zeros, infs = np.zeros(n_c), np.inf*np.ones(n_c)
        for ii in range(1, opts.N_stages+1):
            h0 = self.p.T[()]/(opts.N_stages*opts.N_finite_elements[ii-1])
            for jj in range(2, opts.N_finite_elements[ii-1]+1):
                sigma_c_B, sigma_c_F, sigma_lambda_B, sigma_lambda_F = self.__sigmas(ii, jj)

                lambda_mult = self.w.lambda_mult[ii,jj]
                c_mult = self.w.c_mult[ii,jj]
                B_max = self.w.B_max[ii,jj]
                pi_lambda = self.w.pi_lambda[ii,jj]
                pi_c = self.w.pi_c[ii,jj]
                eta = self.w.eta[ii,jj]
                nu = self.w.nu[ii,jj]

                # pi = sigma_B OR sigma_F
                self.g.pi_lambda_or[ii,jj] = Constraint(
                    ca.vertcat(pi_lambda-sigma_lambda_F, pi_lambda-sigma_lambda_B, sigma_lambda_F+sigma_lambda_B-pi_lambda),
                    lb=0, ub=np.inf)
                self.g.pi_c_or[ii,jj] = Constraint(
                    ca.vertcat(pi_c-sigma_c_F, pi_c-sigma_c_B, sigma_c_F+sigma_c_B-pi_c),
                    lb=0, ub=np.inf)

                # B_max = max(pi_lambda, pi_c) via the KKT conditions of min B s.t. B >= pi_lambda, B >= pi_c
                self.g.kkt_max[ii,jj] = Constraint(
                    ca.vertcat(1-c_mult-lambda_mult, B_max-pi_lambda, B_max-pi_c),
                    lb=np.hstack([zeros, zeros, zeros]),
                    ub=np.hstack([zeros, infs, infs]))
                self.G.step_eq_kkt_max[ii,jj] = CConstraint(ca.vertcat(B_max-pi_lambda, B_max-pi_c))
                self.H.step_eq_kkt_max[ii,jj] = CConstraint(ca.vertcat(lambda_mult, c_mult))

                # eta = pi_c AND pi_lambda
                self.g.eta_const[ii,jj] = Constraint(
                    ca.vertcat(eta-pi_c, eta-pi_lambda, eta-pi_c-pi_lambda+B_max),
                    lb=np.hstack([-infs, -infs, zeros]),
                    ub=np.hstack([zeros, zeros, infs]))

                # nu = OR over all constraints of eta
                self.g.nu_or[ii,jj] = Constraint(ca.vertcat(nu-eta, ca.sum1(eta.sym)-nu), lb=0, ub=np.inf)

                M = self.p.T[()]/opts.N_stages
                delta_h = self.w.h[ii,jj] - self.w.h[ii,jj-1]
                self.g.step_equilibration[ii,jj] = Constraint(
                    ca.vertcat(delta_h + (1/h0)*nu*M, delta_h - (1/h0)*nu*M),
                    lb=np.array([0, -np.inf]),
                    ub=np.array([np.inf, 0]))

    @override
    def _warmstart_shift(self):
        """Warmstart the current problem by shifting one control interval"""
        raise NotImplementedError("Shift warmstarting not yet implemented for PDS")


