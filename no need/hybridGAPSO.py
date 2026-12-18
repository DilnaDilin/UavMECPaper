#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Reproduction of the base paper
    M. N. Irshad, M. M. Aslam, M. Ejaz,
    "Optimization framework for resource allocation and task scheduling in
     UAV enabled mobile edge computing", Physical Communication 79 (2026) 103307.

Everything is implemented from the paper's equations; NO optimisation library is used.
Every PSO / GA / k-means / DDQN update is written out explicitly with numpy.

Paper element                              -> code
-------------------------------------------------------------------------------------
Sec. 3.3  path loss (6), SINR (7), rate (8)  -> Evaluator._compute
Sec. 3.4  latency (9), energies (10)          -> Evaluator._compute
Sec. 4    objectives F1,F2,F3 (11)-(13), J (14), constraints C1-C5
Alg. 1    task generation (hotspots, Gaussian clusters)  -> generate_scenario
Sec. 5.2  priority-weighted k-means, Eq. (15)            -> weighted_kmeans
Sec. 5.3  hybrid GA-PSO, Eqs. (16)-(18), Alg. 2          -> HybridGAPSO
Alg. 3    objective evaluation with constraints          -> Evaluator._compute
Alg. 4    priority-based resource allocation, Eq. (19)   -> Evaluator._allocate
Sec. 6    baselines: canonical PSO, canonical GA, DDQN   -> CanonicalPSO / CanonicalGA / DDQN
Sec. 6.x  experiments (Table 4, ablation, distributions, weights, altitude, temporal, Pareto)

All numerical values of Table 3 are the defaults of `Config`.  Quantities that the paper does
not specify are listed under "NOT SPECIFIED IN THE PAPER" in `Config` and are documented.

Usage
-----
    python base_paper_hybrid_gapso.py --exp main                 # Table 4 (30 trials)
    python base_paper_hybrid_gapso.py --exp all --trials 30      # every experiment
    python base_paper_hybrid_gapso.py --exp main --trials 3 --workers 3   # quick test
Only numpy is required (scipy: optional, for the Wilcoxon / paired t tests; matplotlib: optional, plots).
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from typing import Dict, List, Optional, Tuple

import numpy as np

C_LIGHT = 3.0e8


# =============================================================================
# 1. Configuration  (Table 3 of the paper + clearly marked unspecified details)
# =============================================================================
@dataclass
class Config:
    # ---------------- Table 3 ----------------
    area: float = 500.0              # A  [m]  (A x A service area)
    n_uav: int = 5                   # N
    n_users: int = 60                # M
    n_hotspots: int = 5              # H_s
    hotspot_dmin: float = 120.0      # d_min [m]
    hotspot_sigma: float = 50.0      # sigma_c [m]
    altitude: float = 100.0          # H [m]
    beamwidth_deg: float = 70.0      # theta -> coverage radius H tan(theta/2) = 70.02 m
    c_min: float = 1.6e7             # C_min [cycles]
    c_max: float = 1.6e9             # C_max [cycles]
    d_min: float = 81_920.0          # D_min [bits]
    d_max: float = 8_192_000.0       # D_max [bits]
    # Task deadline parameters (choose based on the target application)
    t_deadline_min: float = 0.5
    t_deadline_max: float = 3.0
    n_prio: int = 5                  # priority levels L
    p_t: float = 2.0                 # P_t [W]
    p_hover: float = 1000.0          # P_0 [W]
    bandwidth: float = 10e6          # B [Hz]
    f_carrier: float = 2.4e9         # f_c [Hz]
    n0: float = 1e-20                # N_0 [W/Hz]
    alpha_pl: float = 2.0            # path-loss exponent
    gamma_min_db: float = -5.0       # gamma_min [dB]
    f_min: float = 1e8               # f_min [Hz]
    f_max: float = 2e9               # f_max [Hz]
    f_tot: float = 3e9               # f_max^tot [Hz]
    k1: float = 1e-27                # effective switched-capacitance coefficient
    pop: int = 30                    # P
    gens: int = 60                   # G_max
    omega: float = 0.7               # inertia weight
    c1: float = 1.5                  # cognitive coefficient
    c2: float = 1.5                  # social coefficient
    p_c: float = 0.8                 # crossover probability
    p_m: float = 0.15                # mutation probability
    w1: float = 0.5                  # objective weights (w1, w2, w3)
    w2: float = 0.3
    w3: float = 0.2
    trials: int = 30                 # independent trials

    # ---------------- stated in the text of the paper (not in Table 3) ----------------
    phi1: float = 1e3                # phi_1 = 10^3 s   (Sec. 4.1)
    phi2: float = 1e2                # phi_2 = 10^2 J   (Sec. 4.1)
    vmax_frac: float = 0.2           # velocities clipped to +-A/5 (Sec. 5.3)
    mut_sigma_frac: float = 0.05     # GA mutation std 0.05 A (Sec. 5.3)
    ls_sigma_frac: float = 0.02      # local-search noise std 0.02 A, 3 copies (Sec. 5.3)
    ls_copies: int = 3
    seed_fraction: float = 1.0 / 3.0 # P/3 individuals seeded near the centroids (Sec. 5.2)
    kmeans_iters: int = 25           # at most 25 k-means iterations (Sec. 5.2)

    # ---------------- NOT SPECIFIED IN THE PAPER (assumptions) ----------------
    t_op: float = 0.0                # operation interval T_op [s]. The paper gives no value; its Table 5 /
                                     # Table 4 energies (~52 J, ~0.9 J per task) imply that the hover offset
                                     # is not included, hence 0 (set >0 to add N*P_0*T_op to F2).
    seed_noise_frac: float = 0.02    # std of the "small Gaussian noise" on the seeded centroids [x A]
    tournament_k: int = 3            # tournament size of the canonical GA
    elite_count: int = 2             # elitism of the canonical GA
    # DDQN (the paper gives no architecture/hyper-parameters)
    dq_grid: int = 20                # action grid: positions in multiples of A/dq_grid
    dq_episode: int = 30             # steps per episode
    dq_hidden: int = 64
    dq_lr: float = 1e-3
    dq_gamma: float = 0.95
    dq_batch: int = 32
    dq_buffer: int = 5000
    dq_sync: int = 100               # target network synchronisation period [steps]
    dq_eps_end: float = 0.05
    dq_reward_scale: float = 5.0
    dq_report: str = "best"          # "best": best deployment seen during training (avoids a strawman baseline); "final": greedy roll-out of the trained policy
    # evaluation budget options
    equal_evals: bool = False        # True: give PSO/GA/DDQN the same number of evaluations as the hybrid
    # temporal experiment (Sec. 6.3)
    temporal_steps: int = 50
    temporal_move_std: float = 3.0   # user displacement std per step [m]

    # ---------------- BNCO parameters ----------------
    EF: float = 0.5
    s_levy: float = 0.01
    tau: float = 1.5
    mut_frac: float = 0.20
    mut_coef: float = 0.1
    signed_moves: bool = True

    @property
    def gamma_min(self) -> float:
        return 10.0 ** (self.gamma_min_db / 10.0)

    @property
    def r_cov(self) -> float:        # H tan(theta/2)
        return self.altitude * math.tan(math.radians(self.beamwidth_deg) / 2.0)

    @property
    def vmax(self) -> float:
        return self.vmax_frac * self.area

    @property
    def dim(self) -> int:
        return 2 * self.n_uav


# =============================================================================
# 2. Algorithm 1: task generation
# =============================================================================
@dataclass
class Scenario:
    g: np.ndarray        # (M,2) user positions w_j
    C: np.ndarray        # (M,) CPU cycles
    D: np.ndarray        # (M,) bits
    alpha: np.ndarray    # (M,) priorities in {1..L}
    hotspots: np.ndarray
    Tmax: np.ndarray  # (M,) maximum permitted task latency [s]



def _draw(rng: np.random.Generator, lo: float, hi: float, size: int, dist: str) -> np.ndarray:
    if dist == "uniform":                                   # Eq. (5)
        return rng.uniform(lo, hi, size)
    if dist == "normal":                                    # Sec. 6.7: truncated normal, sd = range/6
        mu, sd = 0.5 * (lo + hi), (hi - lo) / 6.0
        x = rng.normal(mu, sd, size)
        for _ in range(200):
            bad = (x < lo) | (x > hi)
            if not bad.any():
                break
            x[bad] = rng.normal(mu, sd, int(bad.sum()))
        return np.clip(x, lo, hi)
    if dist == "poisson":                                   # Sec. 6.7: Poisson scaled to the support
        lam = 10.0                                          # (scaling constant not given in the paper)
        k = rng.poisson(lam, size)
        return lo + (hi - lo) * np.clip(k / (2.0 * lam), 0.0, 1.0)
    raise ValueError(dist)


def generate_scenario(cfg: Config, rng: np.random.Generator, dist: str = "uniform") -> Scenario:
    A, M = cfg.area, cfg.n_users
    H: List[np.ndarray] = []                                # lines 1-6: hotspots with separation d_min
    tries, dmin = 0, cfg.hotspot_dmin
    while len(H) < cfg.n_hotspots:
        h = rng.uniform(0.0, A, size=2)
        if all(np.linalg.norm(h - o) >= dmin for o in H):
            H.append(h)
        tries += 1
        if tries > 20000:                                   # safeguard if d_min is infeasible
            dmin *= 0.9
            tries = 0
    H = np.array(H)
    k = rng.integers(0, cfg.n_hotspots, size=M)             # line 8: hotspot index
    g = np.clip(H[k] + rng.normal(0.0, cfg.hotspot_sigma, (M, 2)), 0.0, A)   # line 9
    alpha = rng.integers(1, cfg.n_prio + 1, size=M).astype(float)           # line 10
    C = _draw(rng, cfg.c_min, cfg.c_max, M, dist)
    D = _draw(rng, cfg.d_min, cfg.d_max, M, dist)
    Tmax = rng.uniform(
        cfg.t_deadline_min,
        cfg.t_deadline_max,
        M
    )
    return Scenario(
        g=g,
        C=C,
        D=D,
        alpha=alpha,
        Tmax=Tmax,
        hotspots=H
    )


# =============================================================================
# 3. System model, objectives, Algorithms 3 and 4
# =============================================================================
class Evaluator:
    """Objective evaluation of a candidate z = [x_1,y_1,...,x_N,y_N] (Alg. 3) with the nearest feasible UAV
    rule (Sec. 5.3), Eqs. (6)-(10) and the priority-based allocation (Alg. 4, Eq. (19))."""

    # def __init__(self, cfg: Config, sc: Scenario):
    #     self.cfg, self.sc = cfg, sc
    #     self.pl_const = (4.0 * math.pi * cfg.f_carrier / C_LIGHT) ** 2          # (4 pi f_c / c)^2
    #     self.noise = cfg.n0 * cfg.bandwidth                                     # N_0 B
    #     self.evals = 0
    #     self.record = False
    #     self.log: List[Tuple[float, float, float]] = []
    def __init__(
            self,
            cfg: Config,
            sc: Scenario,
            assignment_mode: str = "nearest"
    ):
        self.cfg, self.sc = cfg, sc
        self.assignment_mode = assignment_mode

        self.pl_const = (4.0 * math.pi * cfg.f_carrier / C_LIGHT) ** 2
        self.noise = cfg.n0 * cfg.bandwidth
        self.evals = 0
        self.record = False
        self.log = []

    # ---- Algorithm 4: priority-based resource allocation (Eq. (19)) ----
    # def _allocate(self, assign: np.ndarray) -> np.ndarray:
    #     cfg, al = self.cfg, self.sc.alpha
    #     f = np.zeros(cfg.n_users)
    #     for i in range(cfg.n_uav):
    #         idx = np.flatnonzero(assign == i)
    #         if idx.size == 0:
    #             continue
    #         rho = al[idx] / al[idx].sum()                                       # rho_j
    #         fi = cfg.f_min + (cfg.f_max - cfg.f_min) * rho                      # Eq. (19)
    #         s = fi.sum()
    #         if s > cfg.f_tot:                                                   # rescale ...
    #             fi = fi * (cfg.f_tot / s)
    #         f[idx] = np.clip(fi, cfg.f_min, cfg.f_max)                          # ... and re-clip
    #     return f

    ##newcodeDilna1start

    def _allocate(self, assign: np.ndarray) -> np.ndarray:
        cfg = self.cfg
        alpha = np.asarray(self.sc.alpha, dtype=float)

        f = np.zeros(cfg.n_users, dtype=float)
        tol = 1e-10

        # Validate parameters
        if not all(np.isfinite(v) for v in
                   [cfg.f_min, cfg.f_max, cfg.f_tot]):
            raise ValueError("CPU parameters must be finite.")

        if cfg.f_min < 0 or cfg.f_max < cfg.f_min:
            raise ValueError("Invalid CPU frequency bounds.")

        if cfg.f_tot < 0:
            raise ValueError("Total UAV CPU capacity cannot be negative.")

        if alpha.size != cfg.n_users:
            raise ValueError("Priority array size must match number of tasks.")

        if not np.all(np.isfinite(alpha)) or np.any(alpha < 0):
            raise ValueError("Task priorities must be finite and nonnegative.")

        for i in range(cfg.n_uav):
            idx = np.flatnonzero(assign == i)
            n = idx.size

            if n == 0:
                continue

            # Initially assign minimum CPU to every task
            fi = np.full(n, cfg.f_min, dtype=float)

            # If minimum CPU requirements exceed UAV capacity,
            # retain minimum allocations and let the evaluator
            # detect the aggregate CPU violation.
            if n * cfg.f_min > cfg.f_tot + tol:
                f[idx] = fi
                continue

            # Distribute remaining CPU according to task priorities
            remaining = max(0.0, cfg.f_tot - fi.sum())
            headroom = cfg.f_max - fi
            active = headroom > tol

            while remaining > tol and np.any(active):
                active_idx = np.flatnonzero(active)

                weights = alpha[idx[active_idx]].copy()

                if weights.sum() <= tol:
                    weights = np.ones(active_idx.size, dtype=float)

                weights /= weights.sum()

                shares = remaining * weights
                increments = np.minimum(shares, headroom[active_idx])

                fi[active_idx] += increments

                used = increments.sum()
                remaining = max(0.0, remaining - used)

                headroom[active_idx] -= increments
                active[active_idx] = headroom[active_idx] > tol

                if used <= tol:
                    break

            f[idx] = fi

        return f
    #newCodeDilnaend
    def _priority_capacity_assignment(
            self,
            ok: np.ndarray,
            rate: np.ndarray
    ) -> np.ndarray:

        cfg, sc = self.cfg, self.sc
        N, M = cfg.n_uav, cfg.n_users

        assign = np.full(M, -1, dtype=int)

        # Remaining CPU capacity of each UAV
        remaining = np.full(N, cfg.f_tot, dtype=float)

        # Estimate the minimum achievable latency for each task
        # over its radio-eligible UAVs
        best_latency = np.full(M, np.inf)

        for j in range(M):
            candidates = np.flatnonzero(ok[:, j])

            if candidates.size > 0:
                estimated_latency = (
                        sc.D[j] / rate[candidates, j]
                        + sc.C[j] / cfg.f_max
                )
                best_latency[j] = np.min(estimated_latency)

        # Higher priority first; for equal priority,
        # consider the task with lower estimated latency first
        order = np.lexsort((best_latency, -sc.alpha))

        for j in order:

            candidates = np.flatnonzero(
                ok[:, j] &
                (remaining >= cfg.f_min)
            )

            if candidates.size == 0:
                continue

            # Estimate service latency using the CPU capacity
            # currently available at each candidate UAV
            available_cpu = np.minimum(
                cfg.f_max,
                remaining[candidates]
            )

            estimated_latency = (
                    sc.D[j] / rate[candidates, j]
                    + sc.C[j] / available_cpu
            )

            # Select the UAV with the lowest estimated latency
            u = candidates[np.argmin(estimated_latency)]

            assign[j] = u

            # Reserve minimum CPU capacity for this task
            remaining[u] -= cfg.f_min

        return assign
    # ---- Algorithm 3 ----
    def _compute(self, z: np.ndarray) -> Dict:
        cfg, sc = self.cfg, self.sc
        N, M = cfg.n_uav, cfg.n_users
        U = np.clip(np.asarray(z, float), 0.0, cfg.area).reshape(N, 2)
        diff = U[:, None, :] - sc.g[None, :, :]
        h2 = (diff ** 2).sum(-1)                                                # horizontal distance^2
        d2 = h2 + cfg.altitude ** 2                                             # Eq. (3)^2
        PL = self.pl_const * d2 ** (cfg.alpha_pl / 2.0)                         # Eq. (6)
        S = cfg.p_t / PL                                                        # received power from UAV i at user j
        interf = S.sum(axis=0, keepdims=True) - S                               # sum_{k != i} P_t / PL_kj
        gamma = S / (self.noise + interf)                                       # Eq. (7)
        rate = cfg.bandwidth * np.log2(1.0 + gamma)                             # Eq. (8)
        c3 = gamma >= cfg.gamma_min                                             # C3
        c4 = np.sqrt(h2) <= cfg.r_cov                                           # C4: sqrt(d^2 - H^2) <= H tan(theta/2)
        ok = c3 & c4
        has = ok.any(axis=0)
        if self.assignment_mode == "nearest":

            # Original assignment mechanism: Hybrid-GA-PSO
            assign = np.where(
                has,
                np.argmin(np.where(ok, d2, np.inf), axis=0),
                -1
            )

        elif self.assignment_mode == "priority_capacity":

            # New assignment mechanism: BNCO
            assign = self._priority_capacity_assignment(ok, rate)

        else:
            raise ValueError("Unknown assignment mode")
        # assign = np.where(has, np.argmin(np.where(ok, d2, np.inf), axis=0), -1) # nearest feasible UAV (C1 by construction)
        # f = self._allocate(assign)
        # loads = np.array([f[assign == i].sum() for i in range(N)])
        # c5_viol = int((loads > cfg.f_tot * (1.0 + 1e-9)).sum())                # C5
        # f = self._allocate(assign)
        # loads = np.array([f[assign == i].sum() for i in range(N)])
        # c5_viol = int((loads > cfg.f_tot * (1.0 + 1e-9)).sum())
        # idx = np.flatnonzero(has)
        # a = assign[idx]
        # c2 = (f[idx] >= cfg.f_min * (1 - 1e-12)) & (f[idx] <= cfg.f_max * (1 + 1e-12))   # C2
        # served = np.zeros(M, bool)
        # served[idx[c2]] = True

        # ##dilnanewcode2start
        # f = self._allocate(assign)
        #
        # loads = np.array([f[assign == i].sum() for i in range(N)])
        # uav_cpu_feasible = loads <= cfg.f_tot * (1.0 + 1e-9)
        #
        # c5_viol = int((~uav_cpu_feasible).sum())
        #
        # idx = np.flatnonzero(has)
        # a = assign[idx]
        #
        # c2 = (f[idx] >= cfg.f_min * (1 - 1e-12)) & \
        #      (f[idx] <= cfg.f_max * (1 + 1e-12))
        #
        # # Check aggregate CPU feasibility of the assigned UAV
        # c5_task = uav_cpu_feasible[assign[idx]]
        #
        # served = np.zeros(M, dtype=bool)
        # served[idx[c2 & c5_task]] = True
        # ##dilnanewcode2end
        #newcodedilnaagain

        # f = self._allocate(assign)
        #
        # # Check aggregate CPU capacity for every UAV
        # loads = np.array(
        #     [f[assign == i].sum() for i in range(N)],
        #     dtype=float
        # )
        #
        # uav_cpu_feasible = loads <= cfg.f_tot * (1.0 + 1e-9)
        # c5_viol = int((~uav_cpu_feasible).sum())
        #
        # # Consider only tasks having at least one radio-eligible UAV
        # idx = np.flatnonzero(has)
        #
        # # Individual CPU-frequency constraints (C2)
        # c2 = (
        #         (f[idx] >= cfg.f_min * (1.0 - 1e-12)) &
        #         (f[idx] <= cfg.f_max * (1.0 + 1e-12))
        # )
        #
        # # Aggregate CPU feasibility of the UAV assigned to each task
        # c5_task = uav_cpu_feasible[assign[idx]]
        #
        # # A task is served only when both individual and aggregate
        # # CPU constraints are satisfied
        # served = np.zeros(M, dtype=bool)
        # served[idx[c2 & c5_task]] = True
        #
        # # Indices of successfully served tasks
        # si = np.flatnonzero(served)
        # sa = assign[si]
        #
        # # Calculate latency and task-related energy ONLY for served tasks
        # Rt = rate[sa, si]
        #
        # T = sc.D[si] / Rt + sc.C[si] / f[si]
        #
        # Etx = cfg.p_t * sc.D[si] / Rt
        # Ecomp = cfg.k1 * sc.C[si] * f[si] ** 2
        #
        # # Objective components
        # F1 = float(T.sum())
        #
        # # Task energy plus UAV hovering energy
        # hover_energy = cfg.n_uav * cfg.p_hover * cfg.t_op
        # task_energy = float((Etx + Ecomp).sum())
        # F2 = float(task_energy + hover_energy)
        #
        # # Unserved-task penalty plus UAV CPU-capacity violation penalty
        # F3 = float((M - served.sum()) + c5_viol)
        #
        # J = (
        #         cfg.w1 * F1 / cfg.phi1 +
        #         cfg.w2 * F2 / cfg.phi2 +
        #         cfg.w3 * F3
        # )
        #
        # return dict(
        #     J=J,
        #     F1=F1,
        #     F2=F2,
        #     F3=F3,
        #     served=served,
        #     si=si,
        #     sa=sa,
        #     T=T,
        #     Rt=Rt,
        #     gamma_s=gamma[sa, si],
        #     Etx=Etx,
        #     Ecomp=Ecomp,
        #     has=has,
        #     c5=c5_viol,
        #     assign=assign,
        #     f=f,
        #     loads=loads,
        #     uav_cpu_feasible=uav_cpu_feasible,
        #     task_energy=task_energy,
        #     hover_energy=hover_energy
        # )
        # --------------------------------------------------
        # 1. CPU allocation
        # --------------------------------------------------
        f = self._allocate(assign)

        # --------------------------------------------------
        # 2. Aggregate CPU capacity
        # --------------------------------------------------
        loads = np.array(
            [f[assign == i].sum() for i in range(N)],
            dtype=float
        )

        uav_cpu_feasible = (
                loads <= cfg.f_tot * (1.0 + 1e-9)
        )

        c5_viol = int((~uav_cpu_feasible).sum())

        # --------------------------------------------------
        # 3. Check individual and aggregate CPU feasibility
        # --------------------------------------------------
        resource_idx = np.flatnonzero(assign >= 0)

        c2 = (
                (f[resource_idx] >= cfg.f_min * (1.0 - 1e-12)) &
                (f[resource_idx] <= cfg.f_max * (1.0 + 1e-12))
        )

        c5_task = uav_cpu_feasible[assign[resource_idx]]

        resource_feasible = np.zeros(M, dtype=bool)

        resource_feasible[resource_idx[c2 & c5_task]] = True

        # --------------------------------------------------
        # 4. Calculate latency for resource-feasible tasks
        # --------------------------------------------------
        attempt_idx = np.flatnonzero(resource_feasible)
        attempt_uav = assign[attempt_idx]

        Rt_attempt = rate[attempt_uav, attempt_idx]

        T_attempt = (
                sc.D[attempt_idx] / Rt_attempt
                + sc.C[attempt_idx] / f[attempt_idx]
        )

        # --------------------------------------------------
        # 5. Deadline checking
        # --------------------------------------------------
        deadline_met_local = (
                T_attempt <= sc.Tmax[attempt_idx]
        )

        deadline_met = np.zeros(M, dtype=bool)
        deadline_met[attempt_idx] = deadline_met_local

        # Successfully completed tasks
        served = resource_feasible & deadline_met

        # --------------------------------------------------
        # 6. Successfully completed task information
        # --------------------------------------------------
        si = np.flatnonzero(served)
        sa = assign[si]

        # Latency and communication information for completed tasks
        T = T_attempt[deadline_met_local]
        Rt = rate[sa, si]

        # --------------------------------------------------
        # 7. Energy consumption
        # --------------------------------------------------
        # Energy is counted for all resource-feasible tasks,
        # including tasks that miss their deadlines.

        Etx_attempt = (
                cfg.p_t * sc.D[attempt_idx] / Rt_attempt
        )

        Ecomp_attempt = (
                cfg.k1 * sc.C[attempt_idx] * f[attempt_idx] ** 2
        )

        task_energy = float(
            (Etx_attempt + Ecomp_attempt).sum()
        )

        hover_energy = (
                cfg.n_uav * cfg.p_hover * cfg.t_op
        )

        F1 = float(T_attempt.sum())

        F2 = float(task_energy + hover_energy)

        # Uncompleted tasks include radio-ineligible,
        # CPU-rejected, and deadline-missed tasks
        F3 = float((M - served.sum()) + c5_viol)

        # --------------------------------------------------
        # 8. Common fitness function
        # --------------------------------------------------
        J = (
                cfg.w1 * F1 / cfg.phi1
                + cfg.w2 * F2 / cfg.phi2
                + cfg.w3 * F3
        )

        return dict(
            J=J,
            F1=F1,
            F2=F2,
            F3=F3,

            served=served,
            resource_feasible=resource_feasible,
            deadline_met=deadline_met,

            si=si,
            sa=sa,

            T=T,
            T_attempted=T_attempt,
            Rt=Rt,

            gamma_s=gamma[sa, si],

            Etx=Etx_attempt,
            Ecomp=Ecomp_attempt,

            has=has,
            c5=c5_viol,
            assign=assign,
            f=f,

            loads=loads,
            uav_cpu_feasible=uav_cpu_feasible,

            task_energy=task_energy,
            hover_energy=hover_energy
        )

        #endnedcodedilnaagain
        si = np.flatnonzero(served)
        sa = assign[si]
        Rt = rate[sa, si]
        T = cfg.p_t * 0 + sc.D[si] / Rt + sc.C[si] / f[si]                      # Eq. (9)
        Etx = cfg.p_t * sc.D[si] / Rt                                           # Eq. (10)
        Ecomp = cfg.k1 * sc.C[si] * f[si] ** 2
        F1 = float(T.sum())                                                     # Eq. (11)
        F2 = float((Etx + Ecomp).sum() + cfg.n_uav * cfg.p_hover * cfg.t_op)    # Eq. (12)
        F3 = float((M - served.sum()) + c5_viol)                                # Eq. (13) + C5 counting of Alg. 3
        J = cfg.w1 * F1 / cfg.phi1 + cfg.w2 * F2 / cfg.phi2 + cfg.w3 * F3       # Eq. (14)
        return dict(J=J, F1=F1, F2=F2, F3=F3, served=served, si=si, sa=sa, T=T, Rt=Rt,
                    gamma_s=gamma[sa, si], Etx=Etx, Ecomp=Ecomp, has=has, c5=c5_viol, assign=assign, f=f)

    def fitness(self, z: np.ndarray) -> float:
        self.evals += 1
        r = self._compute(z)
        if self.record:
            n = int(r["served"].sum())

            if n > 0:
                self.log.append((
                    float(r["T"].mean()),
                    r["F2"] / n,
                    100.0 * n / self.cfg.n_users,
                    r["J"]
                ))
                # self.log.append((r["F1"] / n, r["F2"] / n, 100.0 * n / self.cfg.n_users, r["J"]))
        return r["J"]

    # def metrics(self, z: np.ndarray) -> Dict[str, float]:
    #     """Table 4 metrics of a deployment (does not count as an optimisation evaluation)."""
    #     r = self._compute(z)
    #     n, M = int(r["served"].sum()), self.cfg.n_users
    #     return dict(
    #         J=r["J"], F1=r["F1"], F2=r["F2"], F3=r["F3"],
    #         completion=100.0 * n / M,                                           # task completion rate [%]
    #         coverage=100.0 * float(r["has"].mean()),                            # coverage score [%]
    #         latency=float(r["T"].mean()) if n else float("nan"),                # average latency [s]
    #         energy_eff=n / r["F2"] if r["F2"] > 0 else float("nan"),            # tasks / J
    #         throughput=float(r["Rt"].mean() / 1e6) if n else float("nan"),     # mean uplink rate [Mbps]
    #         sinr_db=float(np.mean(10 * np.log10(r["gamma_s"]))) if n else float("nan"),
    #         energy_total=r["F2"], energy_per_task=r["F2"] / n if n else float("nan"),
    #         c5_violations=r["c5"], served=n,
    #     )
    #newcodedilna3start

    # def metrics(self, z: np.ndarray) -> Dict[str, float]:
    #     """Performance metrics of a deployment."""
    #
    #     r = self._compute(z)
    #
    #     n = int(r["served"].sum())
    #     M = self.cfg.n_users
    #     unserved = M - n
    #
    #     # Energy consumed by individual served tasks
    #     task_energy = r["Etx"] + r["Ecomp"]
    #     served_energy = float(task_energy.sum())
    #
    #     # Total system energy, including UAV hovering energy
    #     total_energy = float(r["F2"])
    #
    #     return dict(
    #         J=r["J"],
    #         F1=r["F1"],
    #         F2=r["F2"],
    #         F3=r["F3"],
    #
    #         # Service metrics
    #         served_nodes=n,
    #         unserved_nodes=unserved,
    #         service_ratio=100.0 * n / M,
    #         completion=100.0 * n / M,
    #
    #         # Latency
    #         average_latency=float(r["T"].mean()) if n else float("nan"),
    #         latency=float(r["T"].mean()) if n else float("nan"),
    #
    #         # Energy
    #         total_energy=total_energy,
    #         energy_total=total_energy,
    #         average_energy_per_served_node=(
    #             served_energy / n if n else float("nan")
    #         ),
    #
    #         # Optional: includes shared UAV hovering energy
    #         system_energy_per_served_node=(
    #             total_energy / n if n else float("nan")
    #         ),
    #
    #         # Energy efficiency
    #         energy_efficiency=(
    #             n / total_energy if total_energy > 0 else float("nan")
    #         ),
    #         energy_eff=n / total_energy if total_energy > 0 else float("nan"),
    #
    #         # Additional performance indicators
    #         coverage=100.0 * float(r["has"].mean()),
    #         throughput=float(r["Rt"].mean() / 1e6) if n else float("nan"),
    #         sinr_db=float(np.mean(10 * np.log10(r["gamma_s"])))
    #         if n else float("nan"),
    #         c5_violations=r["c5"],
    #         served=n,
    #     )
    # #newcodedilnaend

    def metrics(self, z: np.ndarray) -> Dict[str, float]:
        """Calculate performance metrics for a candidate deployment."""

        r = self._compute(z)

        cfg = self.cfg
        sc = self.sc

        M = cfg.n_users
        n = int(r["served"].sum())
        n_attempted = int(r["resource_feasible"].sum())

        n_deadline_missed = int(
            np.sum(
                r["resource_feasible"] & ~r["deadline_met"]
            )
        )

        deadline_success_rate = (
            100.0 * n / n_attempted
            if n_attempted > 0 else float("nan")
        )
        n_covered = int(r["has"].sum())
        n_unserved = M - n

        # --------------------------------------------------
        # 1. Service and coverage metrics
        # --------------------------------------------------
        coverage_rate = 100.0 * n_covered / M
        completion_rate = 100.0 * n / M

        # --------------------------------------------------
        # 2. Latency of successfully served tasks only
        # --------------------------------------------------
        average_latency = (
            float(r["T"].mean()) if n > 0 else float("nan")
        )

        # --------------------------------------------------
        # 3. Energy metrics
        # --------------------------------------------------
        total_task_energy = float(r["task_energy"])
        total_system_energy = float(r["F2"])

        #newwww
        # Energy consumed only by successfully completed tasks
        successful_task_energy = (
                cfg.p_t * sc.D[r["si"]] / r["Rt"]
                + cfg.k1 * sc.C[r["si"]] * r["f"][r["si"]] ** 2
        )

        average_energy_per_completed_task = (
            float(successful_task_energy.mean())
            if n > 0 else float("nan")
        )
        # Average task-related energy per successfully served task
        # average_task_energy = (
        #     total_task_energy / n if n > 0 else float("nan")
        # )
        energy_expenditure_per_completed_task = (
            total_task_energy / n if n > 0 else float("nan")
        )

        # Total system energy allocated per successfully served task
        average_system_energy = (
            total_system_energy / n if n > 0 else float("nan")
        )

        # Number of successfully served tasks per joule
        energy_efficiency = (
            n / total_system_energy
            if total_system_energy > 0 else float("nan")
        )

        # --------------------------------------------------
        # 4. Communication metrics (served tasks only)
        # --------------------------------------------------
        average_throughput = (
            float(r["Rt"].mean() / 1e6) if n > 0 else float("nan")
        )

        average_sinr_db = (
            float(np.mean(10.0 * np.log10(r["gamma_s"])))
            if n > 0 else float("nan")
        )

        # --------------------------------------------------
        # 5. CPU utilization
        # --------------------------------------------------
        if cfg.f_tot > 0:
            cpu_utilization = 100.0 * r["loads"] / cfg.f_tot
            average_cpu_utilization = float(cpu_utilization.mean())
            maximum_cpu_utilization = float(cpu_utilization.max())
        else:
            average_cpu_utilization = float("nan")
            maximum_cpu_utilization = float("nan")

        # --------------------------------------------------
        # 6. Priority-wise completion rate
        # --------------------------------------------------
        priority_metrics = {}

        for k in range(1, cfg.n_prio + 1):
            priority_mask = (sc.alpha == k)

            total_priority_tasks = int(priority_mask.sum())
            served_priority_tasks = int(
                np.sum(r["served"] & priority_mask)
            )

            priority_completion = (
                100.0 * served_priority_tasks / total_priority_tasks
                if total_priority_tasks > 0 else float("nan")
            )

            priority_metrics[f"priority_{k}_completion_rate"] = (
                priority_completion
            )

            priority_metrics[f"priority_{k}_served"] = (
                served_priority_tasks
            )

        # --------------------------------------------------
        # 7. Final metrics
        # --------------------------------------------------
        result = dict(
            # Original objective values
            J=r["J"],
            F1=r["F1"],
            F2=r["F2"],
            F3=r["F3"],

            # Service and coverage
            served_nodes=n,
            unserved_nodes=n_unserved,
            covered_nodes=n_covered,
            coverage_rate=coverage_rate,
            completion_rate=completion_rate,

            # Backward-compatible names used by existing experiments
            served=n,
            completion=completion_rate,
            coverage=coverage_rate,

            # Latency
            average_latency=average_latency,
            latency=average_latency,

            # Energy
            total_task_energy=total_task_energy,
            total_system_energy=total_system_energy,
            # average_energy_per_served_node=average_task_energy,
            successful_task_energy=float(successful_task_energy.sum()),

            average_energy_per_completed_task=(
                average_energy_per_completed_task
            ),
            system_energy_per_served_node=average_system_energy,
            energy_efficiency=energy_efficiency,

            # Backward-compatible names
            energy_total=total_system_energy,
            energy_per_task=average_system_energy,
            energy_eff=energy_efficiency,

            # Communication
            average_throughput=average_throughput,
            throughput=average_throughput,
            average_sinr_db=average_sinr_db,
            sinr_db=average_sinr_db,

            # CPU
            average_cpu_utilization=average_cpu_utilization,
            maximum_cpu_utilization=maximum_cpu_utilization,
            c5_violations=r["c5"],
            deadline_missed_nodes=n_deadline_missed,
            deadline_success_rate=deadline_success_rate,

        )

        # Add priority-wise metrics
        result.update(priority_metrics)

        return result


# =============================================================================
# 4. Priority-weighted k-means (Sec. 5.2, Eq. (15))
# =============================================================================
def weighted_kmeans(w: np.ndarray, alpha: np.ndarray, k: int, rng: np.random.Generator,
                    iters: int = 25) -> np.ndarray:
    """c_i = sum_{j in cluster i} alpha_j w_j / sum_{j in cluster i} alpha_j ;
    assignment by the nearest-centroid rule; at most `iters` iterations."""
    M = w.shape[0]
    cent = w[rng.choice(M, size=k, replace=False)].copy()                        # initial centroids: random users
    lab = -np.ones(M, int)
    for _ in range(iters):
        d = ((w[:, None, :] - cent[None, :, :]) ** 2).sum(-1)
        new_lab = np.argmin(d, axis=1)                                           # nearest centroid
        if np.array_equal(new_lab, lab):
            break
        lab = new_lab
        for i in range(k):
            m = lab == i
            if m.any():
                cent[i] = (alpha[m, None] * w[m]).sum(axis=0) / alpha[m].sum()   # Eq. (15)
            else:
                cent[i] = w[rng.integers(0, M)]                                  # re-seed an empty cluster
    return cent


# =============================================================================
# 5. Optimisers (all update equations written explicitly)
# =============================================================================
def _eval_all(ev: Evaluator, z: np.ndarray) -> np.ndarray:
    return np.array([ev.fitness(z[i]) for i in range(z.shape[0])])


class HybridGAPSO:
    """Algorithm 2: priority-weighted clustering seed + PSO phase (Eqs. (17)-(18)) +
    GA phase (better half kept, worse half regenerated) + local search around the global best."""

    def __init__(self, ev: Evaluator, cfg: Config, rng: np.random.Generator, seeded: bool = True):
        self.ev, self.cfg, self.rng, self.seeded = ev, cfg, rng, seeded

    def run(self):
        cfg, rng, ev = self.cfg, self.rng, self.ev
        A, P, D = cfg.area, cfg.pop, cfg.dim
        vmax = cfg.vmax
        # ---- line 1-2: centroids and initial population ----
        z = rng.uniform(0.0, A, size=(P, D))
        if self.seeded:
            cent = weighted_kmeans(ev.sc.g, ev.sc.alpha, cfg.n_uav, rng, cfg.kmeans_iters)
            n_seed = int(round(cfg.seed_fraction * P))                           # P/3 individuals
            for p in range(n_seed):
                z[p] = np.clip(cent.reshape(-1) + rng.normal(0.0, cfg.seed_noise_frac * A, D), 0.0, A)
        v = rng.uniform(-vmax, vmax, size=(P, D))                                # random velocities
        # ---- line 3: evaluate, personal / global bests ----
        fit = _eval_all(ev, z)
        pbest, pfit = z.copy(), fit.copy()
        g = int(np.argmin(pfit))
        gbest, gfit = pbest[g].copy(), float(pfit[g])
        hist = [gfit]
        half = P // 2
        for _ in range(cfg.gens):
            # ---- line 5: PSO phase, Eqs. (17)-(18) ----
            r1 = rng.random((P, D))
            r2 = rng.random((P, D))
            v = cfg.omega * v + cfg.c1 * r1 * (pbest - z) + cfg.c2 * r2 * (gbest[None, :] - z)   # Eq. (17)
            v = np.clip(v, -vmax, vmax)                                          # velocities clipped to +-A/5
            z = np.clip(z + v, 0.0, A)                                           # Eq. (18): projection onto [0,A]
            fit = _eval_all(ev, z)                                               # fitness used to sort the swarm
            better = fit < pfit
            pbest[better], pfit[better] = z[better], fit[better]
            g = int(np.argmin(pfit))
            if pfit[g] < gfit:
                gfit, gbest = float(pfit[g]), pbest[g].copy()
            # ---- line 6: GA phase ----
            order = np.argsort(fit)                                              # sort by fitness (ascending J)
            keep, worse = order[:half], order[half:]                             # better half kept unchanged (elitism)
            for idx in worse:                                                    # regenerate each worse individual
                p1, p2 = rng.choice(keep, size=2, replace=False)                 # parents uniformly from better half
                child = z[p1].copy()
                if rng.random() < cfg.p_c:                                       # uniform crossover with probability p_c
                    mask = rng.random(D) < 0.5                                   # each gene from either parent, prob 1/2
                    child = np.where(mask, z[p1], z[p2])
                mut = rng.random(D) < cfg.p_m                                    # Gaussian mutation per gene, prob p_m
                child = child + mut * rng.normal(0.0, cfg.mut_sigma_frac * A, D)
                z[idx] = np.clip(child, 0.0, A)                                  # projection onto [0,A]
            # ---- line 7: local search around the global best ----
            for _c in range(cfg.ls_copies):
                cand = np.clip(gbest + rng.normal(0.0, cfg.ls_sigma_frac * A, D), 0.0, A)
                fc = ev.fitness(cand)
                if fc < gfit:                                                    # keep improvements only
                    gfit, gbest = fc, cand
            # ---- line 8: evaluate the regenerated individuals, update personal / global bests ----
            fit[worse] = _eval_all(ev, z[worse])
            better = fit < pfit
            pbest[better], pfit[better] = z[better], fit[better]
            g = int(np.argmin(pfit))
            if pfit[g] < gfit:
                gfit, gbest = float(pfit[g]), pbest[g].copy()
            hist.append(gfit)
        return gbest, gfit, np.array(hist)


# class BNCO:
#     """
#     Black-necked Crane Optimizer (BNCO).
#
#     Adapted to the UAV-MEC framework.
#     Candidate solution:
#         z = [x_1, y_1, x_2, y_2, ..., x_U, y_U]
#
#     The task allocation and resource allocation are handled
#     by the Evaluator, not by the optimizer.
#     """
#
#     name = "BNCO"
#
#     @staticmethod
#     def per_gen(P, cfg):
#         """
#         Number of fitness evaluations per generation:
#           - P searching/pouncing evaluations
#           - P migration evaluations
#           - ceil(mut_frac * P) mutation evaluations
#         """
#         return 2 * P + math.ceil(cfg.mut_frac * P)
#
#     def __init__(self, ev, cfg, rng, gens=None):
#
#         self.ev = ev
#         self.cfg = cfg
#         self.rng = rng
#
#         self.gens = cfg.gens if gens is None else gens
#
#         # Validate BNCO parameters
#         if cfg.pop < 3:
#             raise ValueError(
#                 "BNCO requires population size >= 3."
#             )
#
#         if not (0.0 < cfg.tau < 2.0):
#             raise ValueError(
#                 "BNCO tau must be between 0 and 2."
#             )
#
#         if not (0.0 <= cfg.EF <= 1.0):
#             raise ValueError(
#                 "BNCO EF must be between 0 and 1."
#             )
#
#         if not (0.0 <= cfg.mut_frac <= 1.0):
#             raise ValueError(
#                 "BNCO mut_frac must be between 0 and 1."
#             )
#
#         if cfg.s_levy < 0 or cfg.mut_coef < 0:
#             raise ValueError(
#                 "BNCO movement coefficients must be nonnegative."
#             )
#
#         # Levy-flight parameter, Eq. (10)
#         t = cfg.tau
#
#         self.sigma = (
#             (
#                 math.gamma(1.0 + t)
#                 * math.sin(math.pi * t / 2.0)
#             )
#             /
#             (
#                 t
#                 * math.gamma((1.0 + t) / 2.0)
#                 * 2.0 ** ((t - 1.0) / 2.0)
#             )
#         ) ** (1.0 / t)
#
#         # Global best solution and fitness
#         self.xb = None
#         self.fb = float("inf")
#
#     # ---------------------------------------------------------
#     # Basic optimizer interface
#     # ---------------------------------------------------------
#
#     def clip(self, x):
#         """
#         Keep all UAV coordinates inside the deployment area.
#         """
#         return np.clip(
#             x,
#             0.0,
#             self.cfg.area
#         )
#
#     def f(self, x):
#         """
#         Evaluate a candidate UAV deployment using the
#         existing UAV-MEC objective function.
#         """
#         return self.ev.fitness(x)
#
#     def init_population(self):
#         """
#         Randomly initialize P candidate UAV deployments.
#
#         Each individual has cfg.dim = 2 * cfg.n_uav genes.
#         """
#         return self.rng.uniform(
#             0.0,
#             self.cfg.area,
#             size=(self.cfg.pop, self.cfg.dim)
#         )
#
#     def evaluate_all(self, X):
#         """
#         Evaluate every individual in the population.
#         """
#         return np.array([
#             self.f(X[i])
#             for i in range(X.shape[0])
#         ], dtype=float)
#
#     # ---------------------------------------------------------
#     # Sign function
#     # ---------------------------------------------------------
#
#     def _sign(self, D):
#
#         if self.cfg.signed_moves:
#             return np.where(
#                 self.rng.random(D) < 0.5,
#                 -1.0,
#                 1.0
#             )
#
#         return 1.0
#
#     # ---------------------------------------------------------
#     # 1. Searching movement -- Eq. (4)
#     # ---------------------------------------------------------
#
#     def searching_move(self, X, FC, i, t):
#
#         P, D = X.shape
#         rng = self.rng
#
#         # Select two different individuals, excluding individual i
#         candidates = np.delete(
#             np.arange(P),
#             i
#         )
#
#         r1, r2 = rng.choice(
#             candidates,
#             size=2,
#             replace=False
#         )
#
#         new = (
#             X[i]
#             + self._sign(D)
#             * np.abs(X[r1] - X[r2])
#             * rng.random(D)
#         )
#
#         return new
#
#     # ---------------------------------------------------------
#     # 2. Pouncing movement -- Eqs. (6), (8), (9)
#     # ---------------------------------------------------------
#
#     def pouncing_move(self, X, FC, i, t):
#
#         D = X.shape[1]
#         rng = self.rng
#         cfg = self.cfg
#
#         T = max(1, self.gens)
#
#         # Control factor, Eq. (6)
#         CF = (
#             1.0 - t / T
#         ) ** (
#             2.0 * t / T
#         )
#
#         # Random variables for Levy flight
#         mu = rng.random(D)
#         v = rng.random(D)
#
#         # Levy-flight step length
#         WL = (
#             0.5
#             * cfg.s_levy
#             * mu
#             * self.sigma
#             / np.power(
#                 np.abs(v) + 1e-300,
#                 1.0 / cfg.tau
#             )
#         )
#
#         # Pouncing movement
#         new = (
#             self.xb
#             + X[i] * CF * WL
#         )
#
#         return new
#
#     # ---------------------------------------------------------
#     # 3. Migration movement -- Eqs. (11), (12)
#     # ---------------------------------------------------------
#
#     def migration_move(self, X, FC, i, t):
#
#         P, D = X.shape
#         rng = self.rng
#
#         # Select another individual
#         candidates = np.delete(
#             np.arange(P),
#             i
#         )
#
#         k = int(rng.choice(candidates))
#
#         # Cauchy random variable
#         C = rng.standard_cauchy(D)
#
#         if FC[i] < FC[k]:
#
#             # Migration case C1
#             new = (
#                 X[i]
#                 + (X[i] - self.xb) * C
#             )
#
#         else:
#
#             # Migration case C2
#             n = (
#                 2.0
#                 * math.sin(
#                     rng.random() + math.pi / 2.0
#                 )
#             )
#
#             new = (
#                 X[i]
#                 + (self.xb - n * X[i]) * C
#             )
#
#         return new
#
#     # ---------------------------------------------------------
#     # 4. Mutation movement -- Eq. (15)
#     # ---------------------------------------------------------
#
#     def mutation_move(self, X, FC, i, t):
#
#         D = X.shape[1]
#         rng = self.rng
#         cfg = self.cfg
#
#         # Position search range is [0, area]
#         search_range = cfg.area
#
#         new = (
#             X[i]
#             + self._sign(D)
#             * cfg.mut_coef
#             * rng.random(D)
#             * search_range
#         )
#
#         return new
#
#     # ---------------------------------------------------------
#     # Greedy replacement -- Eqs. (5), (7), (13), (16)
#     # ---------------------------------------------------------
#
#     def _greedy(self, X, FC, i, new):
#
#         # Project candidate onto feasible position bounds
#         new = self.clip(new)
#
#         # Evaluate candidate using the UAV-MEC evaluator
#         fn = self.f(new)
#
#         # Replace only if fitness improves
#         if fn < FC[i]:
#
#             X[i] = new
#             FC[i] = fn
#
#     # ---------------------------------------------------------
#     # Main BNCO optimization procedure
#     # ---------------------------------------------------------
#
#     def run(self):
#
#         cfg = self.cfg
#
#         # 1. Initialize population
#         X = self.init_population()
#
#         # 2. Evaluate initial population
#         FC = self.evaluate_all(X)
#
#         # 3. Identify initial global best
#         b = int(np.argmin(FC))
#
#         self.xb = X[b].copy()
#         self.fb = float(FC[b])
#
#         hist = [self.fb]
#
#         P = X.shape[0]
#
#         # Number of individuals selected for mutation
#         n_mut = int(
#             math.ceil(cfg.mut_frac * P)
#         )
#
#         # 4. Main optimization loop
#         for t in range(1, self.gens + 1):
#
#             # -------------------------------------------------
#             # Searching / pouncing and migration
#             # -------------------------------------------------
#
#             for i in range(P):
#
#                 # First phase: searching for prey
#                 if t <= cfg.EF * self.gens:
#
#                     new = self.searching_move(
#                         X, FC, i, t
#                     )
#
#                 # Second phase: pouncing on prey
#                 else:
#
#                     new = self.pouncing_move(
#                         X, FC, i, t
#                     )
#
#                 # Greedy replacement after first movement
#                 self._greedy(
#                     X, FC, i, new
#                 )
#
#                 # Migration movement
#                 new = self.migration_move(
#                     X, FC, i, t
#                 )
#
#                 self._greedy(
#                     X, FC, i, new
#                 )
#
#             # -------------------------------------------------
#             # Mutation of the worst individuals
#             # -------------------------------------------------
#
#             worst_indices = np.argsort(FC)[::-1][:n_mut]
#
#             for i in worst_indices:
#
#                 new = self.mutation_move(
#                     X, FC, i, t
#                 )
#
#                 self._greedy(
#                     X, FC, i, new
#                 )
#
#             # -------------------------------------------------
#             # Update global best
#             # -------------------------------------------------
#
#             b = int(np.argmin(FC))
#
#             if FC[b] < self.fb:
#
#                 self.xb = X[b].copy()
#                 self.fb = float(FC[b])
#
#             # Store best fitness of this generation
#             hist.append(self.fb)
#
#         return (
#             self.xb.copy(),
#             self.fb,
#             np.array(hist, dtype=float)
#         )
# class BNCO:
#     """
#     GSO implementation using the existing BNCO interface.
#
#     The class name and run() interface are retained so that
#     make_optimizer() and run_trial() do not need to be changed.
#     """
#
#     def __init__(self, ev, cfg, rng, gens=None):
#
#         self.ev = ev
#         self.cfg = cfg
#         self.rng = rng
#
#         self.pop = int(cfg.pop)
#
#         # Determine optimization dimension
#         if hasattr(cfg, "dim"):
#             self.dim = int(cfg.dim)
#         elif hasattr(ev, "dim"):
#             self.dim = int(ev.dim)
#         else:
#             self.dim = 2 * int(cfg.n_uav)
#
#         # Number of generations
#         self.gens = int(
#             gens if gens is not None else cfg.gens
#         )
#
#         # Search-space boundaries
#         self.lb = 0.0
#         self.ub = float(cfg.area)
#
#         # GSO parameter
#         self.mutation_rate = 0.5
#
#         if self.pop < 3:
#             raise ValueError(
#                 "GSO requires a population of at least 3."
#             )
#
#         if self.gens < 1:
#             raise ValueError(
#                 "GSO requires at least one generation."
#             )
#
#         if self.dim < 1:
#             raise ValueError(
#                 "Optimization dimension must be positive."
#             )
#
#         if self.ub <= self.lb:
#             raise ValueError(
#                 "Invalid optimization boundaries."
#             )
#
#     @staticmethod
#     def per_gen(P, cfg):
#         """
#         Number of fitness evaluations per GSO generation.
#         Each generation evaluates the complete population.
#         """
#         return int(P)
#     @staticmethod
#     def _safe_ratio(a, b, eps=1e-12):
#         """
#         Prevent division by zero in the GSO mutation equation.
#         """
#         if abs(b) < eps:
#             b = eps if b >= 0 else -eps
#
#         return a / b
#
#     def _fitness(self, z):
#         """
#         Evaluate a candidate using the existing evaluator.
#         """
#         return float(
#             self.ev.fitness(
#                 np.asarray(z, dtype=float)
#             )
#         )
#
#     def run(self):
#
#         P = self.pop
#         D = self.dim
#         G = self.gens
#
#         # -------------------------------------------------
#         # 1. Initialize population
#         # -------------------------------------------------
#
#         solutions = self.rng.uniform(
#             self.lb,
#             self.ub,
#             size=(P, D)
#         )
#
#         solutions_fitness = np.empty(P, dtype=float)
#
#         # Evaluate initial population
#         for s in range(P):
#             solutions_fitness[s] = self._fitness(
#                 solutions[s]
#             )
#
#         # Sort population
#         order = np.argsort(solutions_fitness)
#
#         solutions = solutions[order].copy()
#         solutions_fitness = solutions_fitness[order].copy()
#
#         # Store best solution found so far
#         best_z = solutions[0].copy()
#         best_f = float(solutions_fitness[0])
#
#         history = [best_f]
#
#         # -------------------------------------------------
#         # 2. GSO main optimization loop
#         # -------------------------------------------------
#
#         for t in range(G):
#
#             # Sort population according to fitness
#             order = np.argsort(solutions_fitness)
#
#             solutions = solutions[order].copy()
#             solutions_fitness = solutions_fitness[order].copy()
#
#             leader_fitness = float(solutions_fitness[0])
#
#             # GSO control parameter
#             A = 1.0 - (t / G)
#
#             # -------------------------------------------------
#             # 3. Update population
#             # -------------------------------------------------
#
#             # Preserve the best individual (elitism)
#             for s in range(P - 1, 0, -1):
#
#                 m = self.rng.random()
#
#                 # Select three random individuals
#                 rs = self.rng.choice(
#                     P,
#                     size=3,
#                     replace=False
#                 )
#
#                 rs1, rs2, rs3 = np.sort(rs)
#
#                 # Update each dimension
#                 for d in range(D):
#
#                     # Mutation-based movement
#                     if (
#                         m < self.mutation_rate
#                         and s > 0.5 * P
#                     ):
#
#                         chain_index = rs1 / P
#
#                         led_d = self._safe_ratio(
#                             leader_fitness,
#                             solutions_fitness[s]
#                         )
#
#                         nLed_d = self._safe_ratio(
#                             solutions_fitness[rs2],
#                             solutions_fitness[rs3]
#                         )
#
#                         solutions[s, d] = (
#                             chain_index * solutions[rs1, d]
#                             + A * (led_d + nLed_d)
#                         )
#
#                     # Global leader and nearest-neighbour movement
#                     else:
#
#                         sd = solutions[s, d]
#
#                         d_gLeader = (
#                             solutions[0, d] - sd
#                         )
#
#                         d_mLeader = (
#                             solutions[s - 1, d] - sd
#                         )
#
#                         solutions[s, d] = (
#                             sd
#                             + A * (
#                                 d_gLeader + d_mLeader
#                             )
#                         )
#
#             # -------------------------------------------------
#             # 4. Boundary handling
#             # -------------------------------------------------
#
#             solutions = np.clip(
#                 solutions,
#                 self.lb,
#                 self.ub
#             )
#
#             # -------------------------------------------------
#             # 5. Evaluate updated population
#             # -------------------------------------------------
#
#             for s in range(P):
#
#                 solutions_fitness[s] = self._fitness(
#                     solutions[s]
#                 )
#
#             # Sort updated population
#             order = np.argsort(solutions_fitness)
#
#             solutions = solutions[order].copy()
#             solutions_fitness = solutions_fitness[order].copy()
#
#             # Update best-so-far solution
#             current_f = float(solutions_fitness[0])
#
#             if current_f < best_f:
#
#                 best_f = current_f
#                 best_z = solutions[0].copy()
#
#             history.append(best_f)
#
#         return (
#             best_z,
#             best_f,
#             np.asarray(history, dtype=float)
#         )
class BNCO:
    """
    Black-Necked Crane Optimizer (BNCO)

    Implementation based on the original BNCO paper:
    Section 3.2, Equations (1)-(16), Algorithm 1.

    Adaptation:
        - Continuous UAV coordinate optimization.
        - Existing evaluator interface is retained.
        - Existing constructor and run() interface are retained.
        - Boundary clipping is used for UAV coordinates.
    """

    def __init__(self, ev, cfg, rng, gens=None):

        self.ev = ev
        self.cfg = cfg
        self.rng = rng

        self.pop = int(cfg.pop)

        # Optimization dimension
        if hasattr(cfg, "dim"):
            self.dim = int(cfg.dim)

        elif hasattr(ev, "dim"):
            self.dim = int(ev.dim)

        else:
            self.dim = 2 * int(cfg.n_uav)

        # Number of generations
        self.gens = int(
            gens if gens is not None else cfg.gens
        )

        # Search-space boundaries
        self.lb = 0.0
        self.ub = float(cfg.area)

        # Original BNCO parameters
        self.EF = 0.5
        self.tau = 1.5
        self.s = 0.01

        # Mutation applies to worst 20%
        self.mutation_fraction = 0.20

        # Validation
        if self.pop < 3:
            raise ValueError(
                "BNCO requires a population of at least 3."
            )

        if self.gens < 1:
            raise ValueError(
                "BNCO requires at least one generation."
            )

        if self.dim < 1:
            raise ValueError(
                "Optimization dimension must be positive."
            )

        if self.ub <= self.lb:
            raise ValueError(
                "Invalid optimization boundaries."
            )

        # Calculate Levy distribution parameter
        self.sigma = self._levy_sigma(self.tau)

    # -------------------------------------------------
    # 1. Levy sigma calculation: Original Eq. (10)
    # -------------------------------------------------

    @staticmethod
    def _levy_sigma(tau):

        numerator = (
            math.gamma(1.0 + tau)
            * math.sin(math.pi * tau / 2.0)
        )

        denominator = (
            tau
            * math.gamma((1.0 + tau) / 2.0)
            * (2.0 ** ((tau - 1.0) / 2.0))
        )

        return (numerator / denominator) ** (1.0 / tau)

    # -------------------------------------------------
    # 2. Fitness evaluation
    # -------------------------------------------------

    def _fitness(self, z):

        value = float(
            self.ev.fitness(
                np.asarray(z, dtype=float)
            )
        )

        # Treat invalid fitness as an infeasible candidate
        if not np.isfinite(value):
            return float("inf")

        return value

    # -------------------------------------------------
    # 3. Boundary handling
    # -------------------------------------------------

    def _boundary(self, x):

        return np.clip(
            x,
            self.lb,
            self.ub
        )

    # -------------------------------------------------
    # 4. Greedy selection
    # Original Eq. (5), (7), (13), and (16)
    # -------------------------------------------------

    def _greedy_selection(
        self,
        current_x,
        current_f,
        new_x
    ):

        new_x = self._boundary(new_x)

        new_f = self._fitness(new_x)

        if new_f < current_f:

            return new_x.copy(), new_f

        return current_x.copy(), current_f

    # -------------------------------------------------
    # 5. Searching for prey
    # Original Eq. (4)
    # -------------------------------------------------

    def _searching(self, solutions, i):

        P = self.pop

        # Select two distinct random individuals
        indices = self.rng.choice(
            P,
            size=2,
            replace=False
        )

        r1, r2 = indices

        # Random coefficient in [0, 1]
        rand = self.rng.random(self.dim)

        # Original Eq. (4)
        new_x = (
            solutions[i]
            + np.abs(
                solutions[r1] - solutions[r2]
            ) * rand
        )

        return new_x

    # -------------------------------------------------
    # 6. Pouncing on prey
    # Original Eq. (6)-(10)
    # -------------------------------------------------

    def _pouncing(
        self,
        x,
        best_z,
        CF
    ):

        # Levy random variables
        mu = self.rng.random(self.dim)

        upsilon = self.rng.random(self.dim)

        # Prevent division by zero
        upsilon = np.maximum(
            upsilon,
            1e-12
        )

        # Original weighted Levy function: Eq. (9)
        WL = (
            0.5
            * self.s
            * mu
            * self.sigma
            / (np.abs(upsilon) ** (1.0 / self.tau))
        )

        # Original Eq. (6)
        new_x = (
            best_z
            + x * CF * WL
        )

        return new_x

    # -------------------------------------------------
    # 7. Migration phase
    # Original Eq. (11)-(14)
    # -------------------------------------------------

    def _migration(
        self,
        solutions,
        fitness,
        i,
        best_z
    ):

        # Select a random individual different from i
        candidates = np.delete(
            np.arange(self.pop),
            i
        )

        rand_index = self.rng.choice(candidates)

        rand_fitness = fitness[rand_index]

        x = solutions[i]

        # Cauchy random variable C(0,1)
        cauchy = self.rng.standard_cauchy(
            self.dim
        )

        # Random number for migration coefficient
        r1 = self.rng.random()

        # Original Eq. (12)
        n = 2.0 * np.sin(
            r1 + math.pi / 2.0
        )

        # Original Eq. (11)
        if fitness[i] < rand_fitness:

            # Case C1
            new_x = (
                x
                + (x - best_z) * cauchy
            )

        else:

            # Case C2
            new_x = (
                x
                + (best_z - n * x) * cauchy
            )

        return new_x

    # -------------------------------------------------
    # 8. Mutation phase
    # Original Eq. (15)
    # -------------------------------------------------

    def _mutation(self, x):

        r2 = self.rng.random(self.dim)

        new_x = (
            x
            + 0.1
            * r2
            * (self.ub - self.lb)
        )

        return new_x

    # -------------------------------------------------
    # 9. Fitness evaluations per generation
    # -------------------------------------------------

    @staticmethod
    def per_gen(P, cfg):

        mutation_count = max(
            1,
            int(np.ceil(0.20 * P))
        )

        return (
            2 * int(P)
            + mutation_count
        )

    # -------------------------------------------------
    # 10. Main optimization procedure
    # -------------------------------------------------

    def run(self):

        P = self.pop
        D = self.dim
        G = self.gens

        # ---------------------------------------------
        # Phase 1: Initialization (Eq. 1)
        # ---------------------------------------------

        solutions = self.rng.uniform(
            self.lb,
            self.ub,
            size=(P, D)
        )

        fitness = np.empty(
            P,
            dtype=float
        )

        for i in range(P):

            fitness[i] = self._fitness(
                solutions[i]
            )

        # Sort population
        order = np.argsort(fitness)

        solutions = solutions[order].copy()
        fitness = fitness[order].copy()

        # Global best
        best_z = solutions[0].copy()
        best_f = float(fitness[0])

        history = [best_f]

        # ---------------------------------------------
        # Phase 2: Main optimization loop
        # ---------------------------------------------

        for t in range(1, G + 1):

            # -----------------------------------------
            # Control factor: Original Eq. (8)
            # -----------------------------------------

            progress = t / G

            CF = (
                (1.0 - progress)
                ** (2.0 * progress)
            )

            # -----------------------------------------
            # Foraging phase
            # Searching or Pouncing
            # -----------------------------------------

            for i in range(P):

                current_x = solutions[i].copy()
                current_f = float(fitness[i])

                # Searching for prey: Eq. (4)-(5)
                if t <= self.EF * G:

                    new_x = self._searching(
                        solutions,
                        i
                    )

                # Pouncing on prey: Eq. (6)-(7)
                else:

                    new_x = self._pouncing(
                        current_x,
                        best_z,
                        CF
                    )

                # Greedy selection
                solutions[i], fitness[i] = (
                    self._greedy_selection(
                        current_x,
                        current_f,
                        new_x
                    )
                )

                # Update global best immediately
                if fitness[i] < best_f:

                    best_f = float(fitness[i])
                    best_z = solutions[i].copy()

                # -------------------------------------
                # Migration phase: Eq. (11)-(13)
                # -------------------------------------

                current_x = solutions[i].copy()
                current_f = float(fitness[i])

                new_x = self._migration(
                    solutions,
                    fitness,
                    i,
                    best_z
                )

                solutions[i], fitness[i] = (
                    self._greedy_selection(
                        current_x,
                        current_f,
                        new_x
                    )
                )

                # Update global best
                if fitness[i] < best_f:

                    best_f = float(fitness[i])
                    best_z = solutions[i].copy()

            # -----------------------------------------
            # Mutation phase: Eq. (15)-(16)
            # Apply to worst 20% of population
            # -----------------------------------------

            mutation_count = max(
                1,
                int(np.ceil(
                    self.mutation_fraction * P
                ))
            )

            # Identify worst individuals
            worst_indices = np.argsort(
                fitness
            )[-mutation_count:]

            for i in worst_indices:

                current_x = solutions[i].copy()
                current_f = float(fitness[i])

                new_x = self._mutation(
                    current_x
                )

                # Greedy selection
                solutions[i], fitness[i] = (
                    self._greedy_selection(
                        current_x,
                        current_f,
                        new_x
                    )
                )

                # Update global best
                if fitness[i] < best_f:

                    best_f = float(fitness[i])
                    best_z = solutions[i].copy()

            # -----------------------------------------
            # Sort population
            # -----------------------------------------

            order = np.argsort(fitness)

            solutions = solutions[order].copy()
            fitness = fitness[order].copy()

            # Record best-so-far fitness
            history.append(best_f)

        # ---------------------------------------------
        # Return best solution
        # ---------------------------------------------

        return (
            best_z,
            best_f,
            np.asarray(history, dtype=float)
        )

class CanonicalPSO:
    """Canonical PSO with the update rules (17) and (18); random initial population."""

    def __init__(self, ev, cfg, rng, gens: Optional[int] = None):
        self.ev, self.cfg, self.rng = ev, cfg, rng
        self.gens = cfg.gens if gens is None else gens

    def run(self):
        cfg, rng, ev = self.cfg, self.rng, self.ev
        A, P, D, vmax = cfg.area, cfg.pop, cfg.dim, cfg.vmax
        z = rng.uniform(0.0, A, size=(P, D))
        v = rng.uniform(-vmax, vmax, size=(P, D))
        fit = _eval_all(ev, z)
        pbest, pfit = z.copy(), fit.copy()
        g = int(np.argmin(pfit))
        gbest, gfit = pbest[g].copy(), float(pfit[g])
        hist = [gfit]
        for _ in range(self.gens):
            r1 = rng.random((P, D))
            r2 = rng.random((P, D))
            v = cfg.omega * v + cfg.c1 * r1 * (pbest - z) + cfg.c2 * r2 * (gbest[None, :] - z)   # Eq. (17)
            v = np.clip(v, -vmax, vmax)
            z = np.clip(z + v, 0.0, A)                                                           # Eq. (18)
            fit = _eval_all(ev, z)
            better = fit < pfit
            pbest[better], pfit[better] = z[better], fit[better]
            g = int(np.argmin(pfit))
            if pfit[g] < gfit:
                gfit, gbest = float(pfit[g]), pbest[g].copy()
            hist.append(gfit)
        return gbest, gfit, np.array(hist)


class CanonicalGA:
    """Canonical GA: tournament selection, uniform crossover, Gaussian mutation, elitism."""

    def __init__(self, ev, cfg, rng, gens: Optional[int] = None):
        self.ev, self.cfg, self.rng = ev, cfg, rng
        self.gens = cfg.gens if gens is None else gens

    def run(self):
        cfg, rng, ev = self.cfg, self.rng, self.ev
        A, P, D = cfg.area, cfg.pop, cfg.dim
        z = rng.uniform(0.0, A, size=(P, D))
        fit = _eval_all(ev, z)
        g = int(np.argmin(fit))
        gbest, gfit = z[g].copy(), float(fit[g])
        hist = [gfit]
        for _ in range(self.gens):
            order = np.argsort(fit)
            new_z = [z[order[e]].copy() for e in range(cfg.elite_count)]            # elitism
            new_f = [fit[order[e]] for e in range(cfg.elite_count)]
            while len(new_z) < P:
                parents = []
                for _p in range(2):                                                  # tournament selection
                    cand = rng.integers(0, P, size=cfg.tournament_k)
                    parents.append(z[cand[np.argmin(fit[cand])]])
                child = parents[0].copy()
                if rng.random() < cfg.p_c:                                           # uniform crossover
                    mask = rng.random(D) < 0.5
                    child = np.where(mask, parents[0], parents[1])
                mut = rng.random(D) < cfg.p_m                                        # Gaussian mutation
                child = np.clip(child + mut * rng.normal(0.0, cfg.mut_sigma_frac * A, D), 0.0, A)
                new_z.append(child)
                new_f.append(ev.fitness(child))
            z, fit = np.array(new_z), np.array(new_f)
            g = int(np.argmin(fit))
            if fit[g] < gfit:
                gfit, gbest = float(fit[g]), z[g].copy()
            hist.append(gfit)
        return gbest, gfit, np.array(hist)


class ClusteringOnly:
    """Ablation: the priority-weighted centroids are used directly as UAV positions (Alg. 4 allocation)."""

    def __init__(self, ev, cfg, rng):
        self.ev, self.cfg, self.rng = ev, cfg, rng

    def run(self):
        cent = weighted_kmeans(self.ev.sc.g, self.ev.sc.alpha, self.cfg.n_uav, self.rng, self.cfg.kmeans_iters)
        z = np.clip(cent.reshape(-1), 0.0, self.cfg.area)
        j = self.ev.fitness(z)
        return z, j, np.array([j] * (self.cfg.gens + 1))


# ---------------- DDQN baseline (a small numpy MLP with Adam; details are our own choices) ----------------
class MLP:
    def __init__(self, sizes: List[int], rng: np.random.Generator, lr: float):
        self.W = [rng.normal(0.0, math.sqrt(2.0 / sizes[i]), (sizes[i], sizes[i + 1])) for i in range(len(sizes) - 1)]
        self.b = [np.zeros(sizes[i + 1]) for i in range(len(sizes) - 1)]
        self.lr, self.t = lr, 0
        self.mW = [np.zeros_like(w) for w in self.W]; self.vW = [np.zeros_like(w) for w in self.W]
        self.mb = [np.zeros_like(b) for b in self.b]; self.vb = [np.zeros_like(b) for b in self.b]

    def forward(self, x: np.ndarray, keep: bool = False):
        a, acts = x, [x]
        for l, (W, b) in enumerate(zip(self.W, self.b)):
            a = a @ W + b
            if l < len(self.W) - 1:
                a = np.maximum(a, 0.0)                                              # ReLU
            acts.append(a)
        return (a, acts) if keep else a

    def backward_step(self, acts: List[np.ndarray], dout: np.ndarray):
        gW, gb = [None] * len(self.W), [None] * len(self.W)
        d = dout
        for l in range(len(self.W) - 1, -1, -1):
            gW[l] = acts[l].T @ d
            gb[l] = d.sum(axis=0)
            if l > 0:
                d = (d @ self.W[l].T) * (acts[l] > 0)                               # ReLU derivative
        self.t += 1                                                                 # Adam update
        b1, b2, eps = 0.9, 0.999, 1e-8
        for l in range(len(self.W)):
            for P, g_, m, v in ((self.W, gW, self.mW, self.vW), (self.b, gb, self.mb, self.vb)):
                m[l] = b1 * m[l] + (1 - b1) * g_[l]
                v[l] = b2 * v[l] + (1 - b2) * g_[l] ** 2
                P[l] = P[l] - self.lr * (m[l] / (1 - b1 ** self.t)) / (np.sqrt(v[l] / (1 - b2 ** self.t)) + eps)

    def copy_from(self, other: "MLP"):
        self.W = [w.copy() for w in other.W]
        self.b = [b.copy() for b in other.b]


class DDQN:
    """Double DQN that repositions the UAVs one grid step at a time (Sec. 6.1). State: normalised UAV
    positions; action: (UAV, {stay, +x, -x, +y, -y}); reward: improvement of the scalarised objective J;
    experience replay and a periodically synchronised target network.  The deployment that is reported is the
    final state of a greedy roll-out of the trained policy."""

    def __init__(self, ev, cfg, rng, steps: Optional[int] = None):
        self.ev, self.cfg, self.rng = ev, cfg, rng
        self.steps = cfg.pop * cfg.gens if steps is None else steps

    def run(self):
        cfg, rng, ev = self.cfg, self.rng, self.ev
        N, G, cell = cfg.n_uav, cfg.dq_grid, cfg.area / cfg.dq_grid
        nA = 5 * N
        net = MLP([2 * N, cfg.dq_hidden, cfg.dq_hidden, nA], rng, cfg.dq_lr)
        tgt = MLP([2 * N, cfg.dq_hidden, cfg.dq_hidden, nA], rng, cfg.dq_lr)
        tgt.copy_from(net)
        cap = cfg.dq_buffer
        bS, bS2 = np.zeros((cap, 2 * N)), np.zeros((cap, 2 * N))
        bA, bR, bD = np.zeros(cap, int), np.zeros(cap), np.zeros(cap)
        n_buf, ptr = 0, 0
        moves = np.array([[0, 0], [1, 0], [-1, 0], [0, 1], [0, -1]])

        def step_pos(pos, a):
            new = pos.copy()
            u, m = divmod(int(a), 5)
            new[u] = np.clip(new[u] + moves[m], 0, G)
            return new

        def state(pos):
            return (pos * cell / cfg.area).reshape(-1)

        best, best_z, hist, t = float("inf"), None, [], 0
        eps_steps = max(1, int(0.7 * self.steps))
        while t < self.steps:
            pos = rng.integers(0, G + 1, size=(N, 2))
            s, jprev = state(pos), ev.fitness((pos * cell).reshape(-1))
            for k in range(cfg.dq_episode):
                if t >= self.steps:
                    break
                eps = max(cfg.dq_eps_end, 1.0 - (1.0 - cfg.dq_eps_end) * t / eps_steps)
                a = int(rng.integers(0, nA)) if rng.random() < eps else int(np.argmax(net.forward(s[None, :])[0]))
                pos2 = step_pos(pos, a)
                jnew = ev.fitness((pos2 * cell).reshape(-1))
                s2 = state(pos2)
                bS[ptr], bA[ptr], bR[ptr], bS2[ptr], bD[ptr] = s, a, cfg.dq_reward_scale * (jprev - jnew), s2, float(k == cfg.dq_episode - 1)
                ptr, n_buf = (ptr + 1) % cap, min(n_buf + 1, cap)
                if n_buf >= 2 * cfg.dq_batch:                                        # one gradient step per interaction
                    ix = rng.integers(0, n_buf, size=cfg.dq_batch)
                    q, acts = net.forward(bS[ix], keep=True)
                    a_star = np.argmax(net.forward(bS2[ix]), axis=1)                 # Double DQN: online net selects ...
                    q_next = tgt.forward(bS2[ix])[np.arange(cfg.dq_batch), a_star]   # ... target net evaluates
                    y = bR[ix] + cfg.dq_gamma * (1.0 - bD[ix]) * q_next
                    dq = np.zeros_like(q)
                    dq[np.arange(cfg.dq_batch), bA[ix]] = 2.0 * (q[np.arange(cfg.dq_batch), bA[ix]] - y) / cfg.dq_batch
                    net.backward_step(acts, dq)
                t += 1
                if t % cfg.dq_sync == 0:
                    tgt.copy_from(net)                                               # periodic target synchronisation
                if jnew < best:
                    best, best_z = jnew, (pos2 * cell).reshape(-1).astype(float)
                if t % cfg.pop == 0:
                    hist.append(best)
                pos, s, jprev = pos2, s2, jnew
        # greedy deployment roll-out of the trained policy
        pos = rng.integers(0, G + 1, size=(N, 2))
        for _ in range(cfg.dq_episode):
            pos = step_pos(pos, int(np.argmax(net.forward(state(pos)[None, :])[0])))
        z = (pos * cell).reshape(-1).astype(float)
        if cfg.dq_report == "best" and best_z is not None:
            z = best_z
        j = ev.fitness(z)
        while len(hist) < cfg.gens + 1:
            hist.append(best)
        return z, j, np.array(hist[: cfg.gens + 1])


# =============================================================================
# 6. Trials, experiments
# # =============================================================================
# METHODS = ["proposed", "ddqn", "pso", "ga"]
METHODS = ["proposed", "bnco", "ddqn", "pso", "ga"]

def make_optimizer(name: str, ev: Evaluator, cfg: Config, rng: np.random.Generator):
    if name == "proposed":
        return HybridGAPSO(ev, cfg, rng, seeded=True)
    if name == "clustering":
        return ClusteringOnly(ev, cfg, rng)
    # equal evaluation budget option
    P, G = cfg.pop, cfg.gens
    evals_hybrid = P + G * (P + (P - P // 2) + cfg.ls_copies)
    gens = G
    steps = P * G
    if cfg.equal_evals:
        gens = max(1, int(round((evals_hybrid - P) / P)))
        steps = evals_hybrid
    if name == "pso":
        return CanonicalPSO(ev, cfg, rng, gens)
    if name == "ga":
        # the GA evaluates P - elite children per generation
        g = gens if not cfg.equal_evals else max(1, int(round((evals_hybrid - P) / (P - cfg.elite_count))))
        return CanonicalGA(ev, cfg, rng, g)
    if name == "bnco":

        bnco_gens = cfg.gens

        if cfg.equal_evals:
            bnco_evals_per_gen = BNCO.per_gen(P, cfg)

            bnco_gens = max(
                1,
                int(
                    (evals_hybrid - P)
                    // bnco_evals_per_gen
                )
            )

        return BNCO(
            ev,
            cfg,
            rng,
            bnco_gens
        )
    if name == "ddqn":
        return DDQN(ev, cfg, rng, steps)
    # if name == "bnco":
    #     return BNCO(ev, cfg, rng, cfg.gens)
    raise ValueError(name)


def run_trial(args) -> Dict:
    cfg, seed, methods, dist, record = args
    sc = generate_scenario(cfg, np.random.default_rng(seed), dist)
    out = {}
    for k, m in enumerate(methods):
        # ev = Evaluator(cfg, sc)
        if m == "bnco":
            ev = Evaluator(
                cfg,
                sc,
                assignment_mode="priority_capacity"
            )
        else:
            ev = Evaluator(
                cfg,
                sc,
                # assignment_mode="nearest"
                assignment_mode = "priority_capacity"

            )
        print(f"Algorithm: {m}, Assignment mode: {ev.assignment_mode}")
        ev.record = bool(record) and m == "proposed"
        rng = np.random.default_rng(seed * 7919 + 101 * (k + 1))
        t0 = time.time()
        z, j, hist = make_optimizer(m, ev, cfg, rng).run()
        dt = time.time() - t0
        n_ev = ev.evals
        out[m] = dict(metrics=ev.metrics(z), hist=hist, z=z, evals=n_ev, runtime=dt,
                      log=list(ev.log) if ev.record else None)
    # return dict(seed=seed, sc=sc, out=out)
    return dict(seed=seed, sc=sc, out=out, n_prio=cfg.n_prio)


def run_trials(cfg: Config, methods: List[str], seeds: List[int], workers: int = 1,
               dist: str = "uniform", record: bool = False, tag: str = "") -> List[Dict]:
    jobs = [(cfg, s, methods, dist, record) for s in seeds]
    res: List[Dict] = []
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for i, r in enumerate(ex.map(run_trial, jobs)):
                res.append(r)
                _log(tag, i, len(jobs), r, methods)
    else:
        for i, j in enumerate(jobs):
            r = run_trial(j)
            res.append(r)
            _log(tag, i, len(jobs), r, methods)
    return res


def _log(tag, i, n, r, methods):
    s = "  ".join(f"{m}: {r['out'][m]['metrics']['completion']:5.1f}%" for m in methods)
    print(f"{tag}trial {i + 1:2d}/{n}  {s}", flush=True)


def stat(res: List[Dict], method: str, key: str) -> Tuple[float, float]:
    a = np.array([r["out"][method]["metrics"][key] for r in res], float)
    return float(np.nanmean(a)), float(np.nanstd(a))


# TABLE4 = [("completion", "Completion Rate (%)"), ("coverage", "Coverage Score (%)"),
#           ("latency", "Average Latency (s)"), ("energy_eff", "Energy Efficiency (tasks/J)"),
#           ("throughput", "Throughput (Mbps)"), ("sinr_db", "Average SINR (dB)"),
#           ("J", "Scalarised objective J"), ("energy_total", "Total energy F2 (J)")]
#newcodedilna4start
# TABLE4 = [
#     ("served_nodes", "Number of Served Nodes"),
#     ("unserved_nodes", "Number of Unserved Nodes"),
#     ("service_ratio", "Service Ratio (%)"),
#     ("average_latency", "Average Latency (s)"),
#     ("total_energy", "Total Energy Consumption (J)"),
#     ("average_energy_per_served_node", "Average Energy per Served Node (J)"),
#     ("energy_efficiency", "Energy Efficiency (tasks/J)"),
# ]

TABLE4 = [
    ("served_nodes", "Number of Served Nodes"),
    ("unserved_nodes", "Number of Unserved Nodes"),
    ("covered_nodes", "Number of Covered Nodes"),
    ("coverage_rate", "Coverage Rate (%)"),
    ("completion_rate", "Completion Rate (%)"),

    ("average_latency", "Average Latency (s)"),

    ("total_task_energy", "Total Task Energy (J)"),
    ("total_system_energy", "Total System Energy (J)"),
    ("average_energy_per_completed_task", "Average Task Energy per Served Node (J)"),
    ("energy_efficiency", "Energy Efficiency (tasks/J)"),

    ("average_cpu_utilization", "Average CPU Utilization (%)"),
    ("maximum_cpu_utilization", "Maximum CPU Utilization (%)"),
    ("c5_violations", "CPU Capacity Violations"),

    ("average_throughput", "Average Throughput (Mbps)"),
    ("average_sinr_db", "Average SINR (dB)"),
    ("deadline_missed_nodes", "Deadline-Missed Tasks"),
    ("deadline_success_rate", "Deadline Success Rate (%)"),
]

#newcodedilnaend


# def print_table(res: List[Dict], methods: List[str], title: str = "Performance comparison (mean +- std)"):
#     print("\n" + "=" * (30 + 20 * len(methods)))
#     print(title)
#     print(f"{'Metric':<30}" + "".join(f"{m:>20}" for m in methods))
#     for key, name in TABLE4:
#         row = f"{name:<30}"
#         for m in methods:
#             mu, sd = stat(res, m, key)
#             row += f"{mu:>12.3f} +-{sd:>5.3f}"
#         print(row)
#     row = f"{'Fitness evaluations':<30}" + "".join(f"{np.mean([r['out'][m]['evals'] for r in res]):>20.0f}" for m in methods)
#     print(row)
#     row = f"{'Run time per trial (s)':<30}" + "".join(f"{np.mean([r['out'][m]['runtime'] for r in res]):>20.2f}" for m in methods)
#     print(row)
#     print("=" * (30 + 20 * len(methods)))

def print_table(
    res: List[Dict],
    methods: List[str],
    title: str = "Performance comparison (mean +- std)"
):
    print("\n" + "=" * (35 + 20 * len(methods)))
    print(title)

    print(f"{'Metric':<35}" + "".join(f"{m:>20}" for m in methods))

    # --------------------------------------------------
    # 1. Main performance metrics
    # --------------------------------------------------
    for key, name in TABLE4:
        row = f"{name:<35}"

        for m in methods:
            mu, sd = stat(res, m, key)
            row += f"{mu:>12.3f} +- {sd:>5.3f}"

        print(row)

    # --------------------------------------------------
    # 2. Priority-wise completion rates
    # --------------------------------------------------
    print("\nPriority-wise Completion Rates (%)")

    # n_prio = res[0]["sc"].alpha.max()
    # n_prio = int(n_prio)
    n_prio = res[0]["n_prio"]
    for k in range(1, n_prio + 1):
        key = f"priority_{k}_completion_rate"
        row = f"{'Priority ' + str(k):<35}"

        for m in methods:
            mu, sd = stat(res, m, key)
            row += f"{mu:>12.3f} +- {sd:>5.3f}"

        print(row)

    # --------------------------------------------------
    # 3. Algorithm execution time
    # --------------------------------------------------
    print("\nAlgorithm Computational Performance")

    row = f"{'Execution Time per Trial (s)':<35}"

    for m in methods:
        times = np.array(
            [r["out"][m]["runtime"] for r in res],
            dtype=float
        )

        mu = float(np.mean(times))
        sd = float(np.std(times))

        row += f"{mu:>12.3f} +- {sd:>5.3f}"

    print(row)

    # --------------------------------------------------
    # 4. Number of fitness evaluations
    # --------------------------------------------------
    row = f"{'Fitness Evaluations':<35}"

    for m in methods:
        evaluations = np.array(
            [r["out"][m]["evals"] for r in res],
            dtype=float
        )

        row += f"{np.mean(evaluations):>20.0f}"

    print(row)

    print("=" * (35 + 20 * len(methods)))



def save_csv(res: List[Dict], methods: List[str], path: str):
    keys = list(res[0]["out"][methods[0]]["metrics"].keys())
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["seed", "method", "evals", "runtime_s"] + keys)
        for r in res:
            for m in methods:
                o = r["out"][m]
                w.writerow([r["seed"], m, o["evals"], f"{o['runtime']:.3f}"] + [o["metrics"][k] for k in keys])


def significance(res: List[Dict], ref: str, others: List[str]):
    """Wilcoxon signed-rank and paired t-test of the proposed method against each baseline (Sec. 6.2)."""
    try:
        from scipy.stats import wilcoxon, ttest_rel
    except Exception:
        print("(scipy not available: significance tests skipped)")
        return
    print("\nSignificance tests (proposed vs baseline):")
    for key, name in (("J", "scalarised objective J"), ("completion", "completion rate")):
        for o in others:
            a = np.array([r["out"][ref]["metrics"][key] for r in res])
            b = np.array([r["out"][o]["metrics"][key] for r in res])
            if len(a) < 6 or np.allclose(a, b):
                continue
            pw = wilcoxon(a, b).pvalue
            pt = ttest_rel(a, b).pvalue
            print(f"  {name:<26} vs {o:<5}  Wilcoxon p = {pw:.2e}   paired t p = {pt:.2e}")


# ---------------- individual experiments ----------------
def exp_main(cfg, seeds, workers, outdir, plots):
    res = run_trials(cfg, METHODS, seeds, workers, tag="[main] ")
    print_table(res, METHODS, "Table 4: performance comparison of the five methods (mean +- std)")
    significance(
        res,
        "proposed",
        ["bnco", "ddqn", "pso", "ga"]
    )
    save_csv(res, METHODS, os.path.join(outdir, "table4_per_trial.csv"))
    if plots:
        plot_main(cfg, res, outdir)
    return res


def exp_ablation(cfg, seeds, workers, outdir, plots):
    ms = ["proposed", "clustering", "pso", "ga"]
    res = run_trials(cfg, ms, seeds, workers, tag="[ablation] ")
    print_table(res, ms, "Ablation study (full framework, clustering only, PSO only, GA only)")
    save_csv(res, ms, os.path.join(outdir, "ablation_per_trial.csv"))
    return res


def exp_distribution(cfg, seeds, workers, outdir, plots):
    print("\nRobustness to the task-parameter distribution (Sec. 6.7)")
    rows = []
    for dist in ("uniform", "normal", "poisson"):
        res = run_trials(cfg, ["proposed"], seeds, workers, dist=dist, tag=f"[{dist}] ")
        c, cs = stat(res, "proposed", "completion")
        l, _ = stat(res, "proposed", "latency")
        rows.append((dist, c, cs, l))
        print(f"  {dist:<8} completion {c:5.1f}% +- {cs:4.1f}   mean latency {l:5.2f} s")
    with open(os.path.join(outdir, "distribution.csv"), "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["distribution", "completion_mean", "completion_std", "latency_mean"]); w.writerows(rows)


def exp_weights(cfg, seeds, workers, outdir, plots):
    print("\nWeight sensitivity (Table 5): operating points under six weight vectors")
    rows = []
    for w in [(0.8, 0.1, 0.1), (0.6, 0.2, 0.2), (0.5, 0.3, 0.2), (0.3, 0.5, 0.2), (0.2, 0.6, 0.2), (0.1, 0.8, 0.1)]:
        c = replace(cfg, w1=w[0], w2=w[1], w3=w[2])
        res = run_trials(c, ["proposed"], seeds, workers, tag=f"[w={w}] ")
        l, _ = stat(res, "proposed", "latency")
        e, _ = stat(res, "proposed", "energy_total")
        comp, _ = stat(res, "proposed", "completion")
        rows.append((*w, l, e, comp))
        print(f"  (w1,w2,w3)={w}   avg latency {l:5.2f} s   total energy {e:6.1f} J   completion {comp:5.1f}%")
    with open(os.path.join(outdir, "weights.csv"), "w", newline="") as fh:
        wr = csv.writer(fh); wr.writerow(["w1", "w2", "w3", "avg_latency_s", "total_energy_J", "completion_pct"]); wr.writerows(rows)


def exp_altitude(cfg, seeds, workers, outdir, plots):
    print("\nImpact of the UAV altitude (Sec. 6.9)")
    rows = []
    for H in (60, 80, 100, 120, 140):
        c = replace(cfg, altitude=float(H))
        res = run_trials(c, ["proposed"], seeds, workers, tag=f"[H={H}] ")
        comp, cs = stat(res, "proposed", "completion")
        l, _ = stat(res, "proposed", "latency")
        e, _ = stat(res, "proposed", "energy_total")
        rows.append((H, c.r_cov, comp, cs, l, e))
        print(f"  H = {H:3d} m  R_cov = {c.r_cov:5.1f} m   completion {comp:5.1f}% +- {cs:4.1f}   latency {l:5.2f} s   energy {e:6.1f} J")
    with open(os.path.join(outdir, "altitude.csv"), "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["H_m", "R_cov_m", "completion", "completion_std", "latency_s", "energy_J"]); w.writerows(rows)


def exp_pareto(cfg, seeds, workers, outdir, plots):
    print("\nLatency-energy Pareto analysis (Sec. 6.8): all feasible solutions with completion >= 75%")
    res = run_trials(cfg, ["proposed"], seeds[:3], 1, record=True, tag="[pareto] ")
    pts = np.array([(a, b) for r in res for (a, b, c, _j) in r["out"]["proposed"]["log"] if c >= 75.0])
    if len(pts) == 0:
        print("  no solution with completion >= 75%")
        return
    order = np.lexsort((pts[:, 1], pts[:, 0]))
    front, best_e = [], float("inf")
    for i in order:                                                # non-dominated set (minimise both)
        if pts[i, 1] < best_e - 1e-12:
            front.append(pts[i]); best_e = pts[i, 1]
    front = np.array(front)
    print(f"  {len(pts)} feasible solutions, {len(front)} non-dominated; latency {front[:,0].min():.2f}-{front[:,0].max():.2f} s,"
          f" energy per task {front[:,1].min():.3f}-{front[:,1].max():.3f} J")
    np.savetxt(os.path.join(outdir, "pareto_all.csv"), pts, delimiter=",", header="avg_latency_s,energy_per_task_J", comments="")
    np.savetxt(os.path.join(outdir, "pareto_front.csv"), front, delimiter=",", header="avg_latency_s,energy_per_task_J", comments="")
    if plots:
        try:
            import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
            fig, ax = plt.subplots(figsize=(5, 3.6))
            ax.scatter(pts[:, 0], pts[:, 1], s=4, alpha=0.4, label="feasible solutions")
            ax.plot(front[:, 0], front[:, 1], "r-o", ms=3, label="Pareto front")
            ax.set_xlabel("Average task latency (s)"); ax.set_ylabel("Energy per served task (J)"); ax.legend(); ax.grid(alpha=0.3)
            fig.tight_layout(); fig.savefig(os.path.join(outdir, "pareto.png"), dpi=200); plt.close(fig)
        except Exception as e:
            print("plot skipped:", e)


def exp_temporal(cfg, res_main, seeds, outdir, plots):
    """Sec. 6.3: freeze every method's deployment, simulate 50 steps with fresh task arrivals and small
    random user displacements, record the per-step mean throughput and latency."""
    print("\nTemporal performance (Sec. 6.3)")
    T = cfg.temporal_steps
    thr = {m: np.zeros((len(res_main), T)) for m in METHODS}
    lat = {m: np.zeros((len(res_main), T)) for m in METHODS}
    for ti, r in enumerate(res_main):
        rng = np.random.default_rng(10_000 + r["seed"])
        pos = r["sc"].g.copy()
        for t in range(T):
            pos = np.clip(pos + rng.normal(0.0, cfg.temporal_move_std, pos.shape), 0.0, cfg.area)   # user mobility
            # sc = Scenario(g=pos.copy(), C=rng.uniform(cfg.c_min, cfg.c_max, cfg.n_users),            # fresh task arrivals
            #               D=rng.uniform(cfg.d_min, cfg.d_max, cfg.n_users),
            #               alpha=rng.integers(1, cfg.n_prio + 1, cfg.n_users).astype(float), hotspots=r["sc"].hotspots)
            # ev = Evaluator(cfg, sc)
            # sc = Scenario(
            #     g=pos.copy(),
            #     C=rng.uniform(cfg.c_min, cfg.c_max, cfg.n_users),
            #     D=rng.uniform(cfg.d_min, cfg.d_max, cfg.n_users),
            #     alpha=rng.integers(
            #         1, cfg.n_prio + 1, cfg.n_users
            #     ).astype(float),
            #     Tmax=Tmax,
            #     hotspots=r["sc"].hotspots
            # )

            # sc = Scenario(
            #     g=pos.copy(),
            #     C=rng.uniform(cfg.c_min, cfg.c_max, cfg.n_users),
            #     D=rng.uniform(cfg.d_min, cfg.d_max, cfg.n_users),
            #     alpha=rng.integers(
            #         1, cfg.n_prio + 1, cfg.n_users
            #     ).astype(float),
            #     Tmax=rng.uniform(
            #         cfg.t_deadline_min,
            #         cfg.t_deadline_max,
            #         cfg.n_users
            #     ),
            #     hotspots=r["sc"].hotspots
            # )
            #
            # for m in METHODS:
            #     mode = (
            #         "priority_capacity"
            #         if m == "bnco"
            #         else "nearest"
            #     )
            #
            #     ev = Evaluator(
            #         cfg,
            #         sc,
            #         assignment_mode=mode
            #     )
            #
            #     mt = ev.metrics(r["out"][m]["z"])
            #
            #     thr[m][ti, t] = mt["throughput"] * 1e6
            #     lat[m][ti, t] = mt["latency"]
            #
            # for m in METHODS:
            #     mt = ev.metrics(r["out"][m]["z"])
            #     thr[m][ti, t], lat[m][ti, t] = mt["throughput"] * 1e6, mt["latency"]

            sc = Scenario(
                g=pos.copy(),
                C=rng.uniform(cfg.c_min, cfg.c_max, cfg.n_users),
                D=rng.uniform(cfg.d_min, cfg.d_max, cfg.n_users),
                alpha=rng.integers(
                    1, cfg.n_prio + 1, cfg.n_users
                ).astype(float),
                Tmax=rng.uniform(
                    cfg.t_deadline_min,
                    cfg.t_deadline_max,
                    cfg.n_users
                ),
                hotspots=r["sc"].hotspots
            )

            for m in METHODS:
                mode = (
                    "priority_capacity"
                    if m == "bnco"
                    else "nearest"
                )

                ev = Evaluator(
                    cfg,
                    sc,
                    assignment_mode=mode
                )

                mt = ev.metrics(r["out"][m]["z"])

                thr[m][ti, t] = mt["throughput"] * 1e6
                lat[m][ti, t] = mt["latency"]

    for m in METHODS:
        print(f"  {m:<9} mean throughput {np.nanmean(thr[m]):.3e} bps   mean latency {np.nanmean(lat[m]):.2f} s")
    np.savez(os.path.join(outdir, "temporal.npz"), **{f"thr_{m}": thr[m] for m in METHODS}, **{f"lat_{m}": lat[m] for m in METHODS})
    if plots:
        try:
            import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
            fig, axs = plt.subplots(1, 2, figsize=(9, 3.4))
            for m in METHODS:
                for ax, d, nm in ((axs[0], thr, "Throughput (bps)"), (axs[1], lat, "Latency (s)")):
                    mu, sd = np.nanmean(d[m], 0), np.nanstd(d[m], 0)
                    ax.plot(mu, label=m); ax.fill_between(range(T), mu - sd, mu + sd, alpha=0.15); ax.set_ylabel(nm); ax.set_xlabel("Time step")
            axs[0].legend(); fig.tight_layout(); fig.savefig(os.path.join(outdir, "temporal.png"), dpi=200); plt.close(fig)
        except Exception as e:
            print("plot skipped:", e)


def plot_main(cfg, res, outdir):
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    except Exception as e:
        print("matplotlib not available:", e); return
    fig, ax = plt.subplots(figsize=(5, 3.5))
    for m in METHODS:                                                       # Fig. 8 (right): normalised convergence
        H = np.array([r["out"][m]["hist"] for r in res]).mean(0)
        ax.plot((H - H.min()) / (H.max() - H.min() + 1e-12), label=m)
    ax.set_xlabel("Iteration"); ax.set_ylabel("Objective (normalised)"); ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(os.path.join(outdir, "convergence.png"), dpi=200); plt.close(fig)
    fig, ax = plt.subplots(figsize=(5, 3.5))                                 # Fig. 3(a): completion distribution
    ax.boxplot([[r["out"][m]["metrics"]["completion"] for r in res] for m in METHODS], labels=METHODS)
    ax.set_ylabel("Completion rate (%)"); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(os.path.join(outdir, "completion_boxplot.png"), dpi=200); plt.close(fig)
    r = res[0]                                                               # Fig. 7: placements of the four methods
    fig, ax = plt.subplots(figsize=(5.4, 5.4))
    ax.scatter(r["sc"].g[:, 0], r["sc"].g[:, 1], s=8, c="b")
    # mk = dict(proposed="^", ddqn="s", pso="o", ga="D")
    mk = dict(
        proposed="^",
        bnco="P",
        ddqn="s",
        pso="o",
        ga="D"
    )
    for m in METHODS:
        U = r["out"][m]["z"].reshape(-1, 2)
        ax.scatter(U[:, 0], U[:, 1], marker=mk[m], s=60, label=m)
        for u in U:
            ax.add_patch(plt.Circle(u, cfg.r_cov, fill=False, ls=":", lw=0.7))
    ax.set_xlim(0, cfg.area); ax.set_ylim(0, cfg.area); ax.set_aspect("equal"); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(outdir, "placements.png"), dpi=200); plt.close(fig)


# =============================================================================
# 7. Command line
# =============================================================================
def main():
    warnings.simplefilter("ignore", RuntimeWarning)
    ap = argparse.ArgumentParser(description="Reproduction of the base paper (hybrid GA-PSO UAV-MEC)")
    ap.add_argument("--exp", default="main",
                    choices=["main", "ablation", "distribution", "weights", "altitude", "temporal", "pareto", "all"])
    ap.add_argument("--trials", type=int, default=30)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--out", default="results_base")
    ap.add_argument("--plots", action="store_true")
    ap.add_argument("--equal-evals", action="store_true",default=True, help="same number of evaluations for PSO/GA/DDQN as the hybrid")
    ap.add_argument("--ddqn-report", choices=["final", "best"], default=None,
                    help="DDQN deployment: final greedy roll-out (default) or best state seen during training")
    ap.add_argument("--t-op", type=float, default=None, help="operation interval for the hover energy offset [s] (default 0)")
    a = ap.parse_args()

    kw = {}
    if a.equal_evals: kw["equal_evals"] = True
    if a.t_op is not None: kw["t_op"] = a.t_op
    if a.ddqn_report is not None: kw["dq_report"] = a.ddqn_report
    cfg = replace(Config(), **kw) if kw else Config()
    os.makedirs(a.out, exist_ok=True)
    seeds = [a.seed + t for t in range(a.trials)]
    t0 = time.time()
    print(f"N={cfg.n_uav} M={cfg.n_users} P={cfg.pop} G={cfg.gens} R_cov={cfg.r_cov:.2f} m trials={a.trials} "
          f"weights=({cfg.w1},{cfg.w2},{cfg.w3}) T_op={cfg.t_op}")
    res_main = None
    if a.exp in ("main", "all", "temporal"):
        res_main = exp_main(cfg, seeds, a.workers, a.out, a.plots)
    if a.exp in ("ablation", "all"):
        exp_ablation(cfg, seeds, a.workers, a.out, a.plots)
    if a.exp in ("distribution", "all"):
        exp_distribution(cfg, seeds, a.workers, a.out, a.plots)
    if a.exp in ("weights", "all"):
        exp_weights(cfg, seeds, a.workers, a.out, a.plots)
    if a.exp in ("altitude", "all"):
        exp_altitude(cfg, seeds, a.workers, a.out, a.plots)
    if a.exp in ("pareto", "all"):
        exp_pareto(cfg, seeds, a.workers, a.out, a.plots)
    if a.exp in ("temporal", "all") and res_main is not None:
        exp_temporal(cfg, res_main, seeds, a.out, a.plots)
    print(f"\ntotal time {time.time() - t0:.1f}s ; results in ./{a.out}/")


if __name__ == "__main__":
    main()
