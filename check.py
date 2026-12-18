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
from typing import List, Dict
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
    # # Task deadline parameters (choose based on the target application)
    # t_deadline_min: float = 0.5
    # t_deadline_max: float = 3.0
    # Task deadline parameters (choose based on the target application)
    t_deadline_min: float = 3
    t_deadline_max: float = 12.0
    deadline_enabled: bool = True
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
    # ---------------- Alternative multi-component fitness ----------------
    fitness_mode: str = "current"  # current, multi, cple

    w_svc: float = 0.25
    w_pri: float = 0.25
    w_L: float = 0.20
    w_E: float = 0.15
    w_gap: float = 0.15

    E0: float = 1.0  # Reference energy in joules; calibrate using your results

    # ---------------- CDPF fitness ----------------
    w_cple_comp: float = 0.60
    w_cple_pri: float = 0.15
    w_cple_lat: float = 0.15
    w_cple_eng: float = 0.10
    ##End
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
    equal_evals: bool = False # True: give PSO/GA/DDQN the same number of evaluations as the hybrid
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
    # def __init__(
    #         self,
    #         cfg: Config,
    #         sc: Scenario,
    #         assignment_mode: str = "nearest"
    # ):
    #     self.cfg, self.sc = cfg, sc
    #     self.assignment_mode = assignment_mode
    #
    #     self.pl_const = (4.0 * math.pi * cfg.f_carrier / C_LIGHT) ** 2
    #     self.noise = cfg.n0 * cfg.bandwidth
    #     self.evals = 0
    #     self.record = False
    #     self.log = []
    def __init__(
            self,
            cfg: Config,
            sc: Scenario,
            assignment_mode: str = "nearest",
            fitness_mode: str = "current"
    ):
        self.cfg, self.sc = cfg, sc
        self.assignment_mode = assignment_mode
        self.fitness_mode = fitness_mode

        # if self.fitness_mode not in ("current", "multi"):
        #     raise ValueError(
        #         "fitness_mode must be 'current' or 'multi'"
        #     )
        if self.fitness_mode not in ("current", "multi", "cple"):
            raise ValueError(
                "fitness_mode must be 'current', 'multi', or 'cple'"
            )

        self.pl_const = (4.0 * math.pi * cfg.f_carrier / C_LIGHT) ** 2
        self.noise = cfg.n0 * cfg.bandwidth
        self.evals = 0
        self.record = False
        self.log = []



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
    ##priority order after fewer uav check
    def _priority_capacity_assignment2(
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

        # Number of eligible UAVs for each task
        eligible_count = np.sum(ok, axis=0)

        # Tasks with no eligible UAV are processed last
        primary = np.where(
            eligible_count == 0,
            10 ** 6,
            eligible_count
        )

        # Fail-first + priority-capacity ordering:
        # 1. Fewer eligible UAVs first
        # 2. Higher priority first
        # 3. Lower estimated latency first
        # 4. Lower task index first
        order = np.lexsort((
            np.arange(M),
            best_latency,
            -sc.alpha,
            primary
        ))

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
        elif self.assignment_mode == "priority_capacity2":

            # New assignment mechanism: BNCO
            assign = self._priority_capacity_assignment2(ok, rate)

        else:
            raise ValueError("Unknown assignment mode")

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
        # 5. Deadline checking (optional)
        # --------------------------------------------------

        deadline_met = np.zeros(M, dtype=bool)

        if cfg.deadline_enabled:

            # Deadline-constrained experiment
            deadline_met_local = (
                    T_attempt <= sc.Tmax[attempt_idx]
            )

        else:

            # No-deadline experiment:
            # Every resource-feasible task is accepted,
            # irrespective of its completion time.
            deadline_met_local = np.ones(
                len(attempt_idx), dtype=bool
            )

        deadline_met[attempt_idx] = deadline_met_local

        # Successfully completed tasks
        served = resource_feasible & deadline_met
        # # --------------------------------------------------
        # # 5. Deadline checking
        # # --------------------------------------------------
        # deadline_met_local = (
        #         T_attempt <= sc.Tmax[attempt_idx]
        # )
        #
        # deadline_met = np.zeros(M, dtype=bool)
        # deadline_met[attempt_idx] = deadline_met_local
        #
        # # Successfully completed tasks
        # served = resource_feasible & deadline_met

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

        # F1 = float(T_attempt.sum())
        #
        # F2 = float(task_energy + hover_energy)
        #
        # # Uncompleted tasks include radio-ineligible,
        # # CPU-rejected, and deadline-missed tasks
        # F3 = float((M - served.sum()) + c5_viol)
        #
        # # --------------------------------------------------
        # # 8. Common fitness function
        # # --------------------------------------------------
        # J = (
        #         cfg.w1 * F1 / cfg.phi1
        #         + cfg.w2 * F2 / cfg.phi2
        #         + cfg.w3 * F3
        # )
        ##newfitness

        # --------------------------------------------------
        # 8. Original fitness components (keep unchanged)
        # --------------------------------------------------
        F1 = float(T_attempt.sum())

        F2 = float(task_energy + hover_energy)

        # Uncompleted tasks include radio-ineligible,
        # CPU-rejected, and deadline-missed tasks
        F3 = float((M - served.sum()) + c5_viol)

        # Original fitness
        J_current = (
                cfg.w1 * F1 / cfg.phi1
                + cfg.w2 * F2 / cfg.phi2
                + cfg.w3 * F3
        )

        # --------------------------------------------------
        # 9. Alternative five-component fitness
        # --------------------------------------------------

        N_served = int(served.sum())

        priority = np.asarray(sc.alpha, dtype=float)
        total_priority = float(priority.sum())
        served_priority = float(priority[served].sum())

        # 1. Service penalty
        Fsvc = float((M - N_served) / M)

        # 2. Priority penalty
        if total_priority > 0.0:
            Fpri = float(1.0 - served_priority / total_priority)
        else:
            Fpri = Fsvc

        # 3. Priority-weighted normalized latency
        if N_served > 0:

            served_latency = T_attempt[deadline_met_local]
            served_tmax = sc.Tmax[si]

            normalized_latency = (
                    served_latency / np.maximum(served_tmax, 1e-12)
            )

            served_alpha = priority[si]

            if served_alpha.sum() > 0.0:
                Lbar = float(
                    np.sum(served_alpha * normalized_latency)
                    / served_alpha.sum()
                )
            else:
                Lbar = float(np.mean(normalized_latency))

        else:
            Lbar = 1.0

        # 4. Normalized energy
        # Count transmission and computation energy of served tasks only
        E_dev_multi = float(
            (Etx_attempt[deadline_met_local]
             + Ecomp_attempt[deadline_met_local]).sum()
        )

        # The current evaluator has hovering energy but no flight-energy model
        E_total_multi = float(E_dev_multi + hover_energy)

        if cfg.E0 <= 0.0:
            raise ValueError("E0 must be positive.")

        if N_served > 0:
            Ebar = float(E_total_multi / N_served)
            Ehat = float(Ebar / (Ebar + cfg.E0))
        else:
            Ebar = 0.0
            Ehat = 1.0

        # 5. Geometric coverage-gap penalty
        nearest_distance = np.sqrt(h2).min(axis=0)

        coverage_gap = np.maximum(
            nearest_distance - cfg.r_cov,
            0.0
        )

        area_diagonal = np.sqrt(2.0) * cfg.area

        Fgap = float(
            coverage_gap.sum() / (M * area_diagonal)
        )

        # --------------------------------------------------
        # 10. Alternative fitness
        # --------------------------------------------------
        J_multi = (
                cfg.w_svc * Fsvc
                + cfg.w_pri * Fpri
                + cfg.w_L * Lbar
                + cfg.w_E * Ehat
                + cfg.w_gap * Fgap
        )
        # --------------------------------------------------
        # 11. Completion-Dominant Priority-Aware Fitness
        # --------------------------------------------------

        # 1. Overall completion penalty
        F_cple_comp = float(1.0 - N_served / M)

        # 2. Priority penalty
        F_cple_pri = Fpri

        # 3. Priority-weighted normalized latency
        F_cple_lat = Lbar

        # 4. Energy penalty
        # Includes all resource-feasible attempts,
        # including deadline-missed tasks.

        E_cple_total = float(task_energy + hover_energy)

        if N_served > 0:

            E_cple_avg = float(
                E_cple_total / N_served
            )

            F_cple_eng = float(
                E_cple_avg / (E_cple_avg + cfg.E0)
            )

        else:
            E_cple_avg = 0.0
            F_cple_eng = 1.0

        # 5. New fitness
        J_cple = (
                cfg.w_cple_comp * F_cple_comp
                + cfg.w_cple_pri * F_cple_pri
                + cfg.w_cple_lat * F_cple_lat
                + cfg.w_cple_eng * F_cple_eng
        )


        # --------------------------------------------------
        # 11. Select the active fitness
        # --------------------------------------------------
        if self.fitness_mode == "current":
            J = J_current

        elif self.fitness_mode == "multi":
            J = J_multi

        elif self.fitness_mode == "cple":
            J = J_cple

        else:
            raise ValueError(
                f"Unknown fitness mode: {self.fitness_mode}"
            )

        # return dict(
            # J=J,
            # F1=F1,
            # F2=F2,
            # F3=F3,
        return dict(
            # Active fitness and both fitness values
            J=J,
            J_current=J_current,
            J_multi=J_multi,
            J_cple=J_cple,
            fitness_mode=self.fitness_mode,

            F_cple_comp=F_cple_comp,
            F_cple_pri=F_cple_pri,
            F_cple_lat=F_cple_lat,
            F_cple_eng=F_cple_eng,
            E_cple_avg=E_cple_avg,

            # Original fitness components
            F1=F1,
            F2=F2,
            F3=F3,

            # Alternative fitness components
            Fsvc=Fsvc,
            Fpri=Fpri,
            Lbar=Lbar,
            Ebar=Ebar,
            Ehat=Ehat,
            Fgap=Fgap,

            N_served=N_served,
            served_priority=served_priority,
            E_total_multi=E_total_multi,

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


        # #endnedcodedilnaagain
        # si = np.flatnonzero(served)
        # sa = assign[si]
        # Rt = rate[sa, si]
        # T = cfg.p_t * 0 + sc.D[si] / Rt + sc.C[si] / f[si]                      # Eq. (9)
        # Etx = cfg.p_t * sc.D[si] / Rt                                           # Eq. (10)
        # Ecomp = cfg.k1 * sc.C[si] * f[si] ** 2
        # F1 = float(T.sum())                                                     # Eq. (11)
        # F2 = float((Etx + Ecomp).sum() + cfg.n_uav * cfg.p_hover * cfg.t_op)    # Eq. (12)
        # F3 = float((M - served.sum()) + c5_viol)                                # Eq. (13) + C5 counting of Alg. 3
        # J = cfg.w1 * F1 / cfg.phi1 + cfg.w2 * F2 / cfg.phi2 + cfg.w3 * F3       # Eq. (14)
        # return dict(J=J, F1=F1, F2=F2, F3=F3, served=served, si=si, sa=sa, T=T, Rt=Rt,
        #             gamma_s=gamma[sa, si], Etx=Etx, Ecomp=Ecomp, has=has, c5=c5_viol, assign=assign, f=f)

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


    #newcodedilna3start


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
            # J=r["J"],
            # F1=r["F1"],
            # F2=r["F2"],
            # F3=r["F3"],
            # Original and alternative fitness values
            #new
            J=r["J"],
            J_current=r["J_current"],
            J_multi=r["J_multi"],

            J_cple=r["J_cple"],

            F_cple_comp=r["F_cple_comp"],
            F_cple_pri=r["F_cple_pri"],
            F_cple_lat=r["F_cple_lat"],
            F_cple_eng=r["F_cple_eng"],
            E_cple_avg=r["E_cple_avg"],

            F1=r["F1"],
            F2=r["F2"],
            F3=r["F3"],

            # Alternative fitness components
            Fsvc=r["Fsvc"],
            Fpri=r["Fpri"],
            Lbar=r["Lbar"],
            Ebar=r["Ebar"],
            Ehat=r["Ehat"],
            Fgap=r["Fgap"],

            served_priority=r["served_priority"],
            E_total_multi=r["E_total_multi"],

            #end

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

#
# class BNCO:
#     """
#     Black-Necked Crane Optimizer (BNCO)
#
#     Implementation based on the original BNCO paper:
#     Section 3.2, Equations (1)-(16), Algorithm 1.
#
#     Adaptation:
#         - Continuous UAV coordinate optimization.
#         - Existing evaluator interface is retained.
#         - Existing constructor and run() interface are retained.
#         - Boundary clipping is used for UAV coordinates.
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
#         # Optimization dimension
#         if hasattr(cfg, "dim"):
#             self.dim = int(cfg.dim)
#
#         elif hasattr(ev, "dim"):
#             self.dim = int(ev.dim)
#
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
#         # Original BNCO parameters
#         self.EF = 0.5
#         self.tau = 1.5
#         self.s = 0.01
#
#         # Mutation applies to worst 20%
#         self.mutation_fraction = 0.20
#
#         # Validation
#         if self.pop < 3:
#             raise ValueError(
#                 "BNCO requires a population of at least 3."
#             )
#
#         if self.gens < 1:
#             raise ValueError(
#                 "BNCO requires at least one generation."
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
#         # Calculate Levy distribution parameter
#         self.sigma = self._levy_sigma(self.tau)
#
#     # -------------------------------------------------
#     # 1. Levy sigma calculation: Original Eq. (10)
#     # -------------------------------------------------
#
#     @staticmethod
#     def _levy_sigma(tau):
#
#         numerator = (
#             math.gamma(1.0 + tau)
#             * math.sin(math.pi * tau / 2.0)
#         )
#
#         denominator = (
#             tau
#             * math.gamma((1.0 + tau) / 2.0)
#             * (2.0 ** ((tau - 1.0) / 2.0))
#         )
#
#         return (numerator / denominator) ** (1.0 / tau)
#
#     # -------------------------------------------------
#     # 2. Fitness evaluation
#     # -------------------------------------------------
#
#     def _fitness(self, z):
#
#         value = float(
#             self.ev.fitness(
#                 np.asarray(z, dtype=float)
#             )
#         )
#
#         # Treat invalid fitness as an infeasible candidate
#         if not np.isfinite(value):
#             return float("inf")
#
#         return value
#
#     # -------------------------------------------------
#     # 3. Boundary handling
#     # -------------------------------------------------
#
#     def _boundary(self, x):
#
#         return np.clip(
#             x,
#             self.lb,
#             self.ub
#         )
#
#     # -------------------------------------------------
#     # 4. Greedy selection
#     # Original Eq. (5), (7), (13), and (16)
#     # -------------------------------------------------
#
#     def _greedy_selection(
#         self,
#         current_x,
#         current_f,
#         new_x
#     ):
#
#         new_x = self._boundary(new_x)
#
#         new_f = self._fitness(new_x)
#
#         if new_f < current_f:
#
#             return new_x.copy(), new_f
#
#         return current_x.copy(), current_f
#
#     # -------------------------------------------------
#     # 5. Searching for prey
#     # Original Eq. (4)
#     # -------------------------------------------------
#
#     def _searching(self, solutions, i):
#
#         P = self.pop
#
#         # Select two distinct random individuals
#         indices = self.rng.choice(
#             P,
#             size=2,
#             replace=False
#         )
#
#         r1, r2 = indices
#
#         # Random coefficient in [0, 1]
#         rand = self.rng.random(self.dim)
#
#         # Original Eq. (4)
#         new_x = (
#             solutions[i]
#             + np.abs(
#                 solutions[r1] - solutions[r2]
#             ) * rand
#         )
#
#         return new_x
#
#     # -------------------------------------------------
#     # 6. Pouncing on prey
#     # Original Eq. (6)-(10)
#     # -------------------------------------------------
#
#     def _pouncing(
#         self,
#         x,
#         best_z,
#         CF
#     ):
#
#         # Levy random variables
#         mu = self.rng.random(self.dim)
#
#         upsilon = self.rng.random(self.dim)
#
#         # Prevent division by zero
#         upsilon = np.maximum(
#             upsilon,
#             1e-12
#         )
#
#         # Original weighted Levy function: Eq. (9)
#         WL = (
#             0.5
#             * self.s
#             * mu
#             * self.sigma
#             / (np.abs(upsilon) ** (1.0 / self.tau))
#         )
#
#         # Original Eq. (6)
#         new_x = (
#             best_z
#             + x * CF * WL
#         )
#
#         return new_x
#
#     # -------------------------------------------------
#     # 7. Migration phase
#     # Original Eq. (11)-(14)
#     # -------------------------------------------------
#
#     def _migration(
#         self,
#         solutions,
#         fitness,
#         i,
#         best_z
#     ):
#
#         # Select a random individual different from i
#         candidates = np.delete(
#             np.arange(self.pop),
#             i
#         )
#
#         rand_index = self.rng.choice(candidates)
#
#         rand_fitness = fitness[rand_index]
#
#         x = solutions[i]
#
#         # Cauchy random variable C(0,1)
#         cauchy = self.rng.standard_cauchy(
#             self.dim
#         )
#
#         # Random number for migration coefficient
#         r1 = self.rng.random()
#
#         # Original Eq. (12)
#         n = 2.0 * np.sin(
#             r1 + math.pi / 2.0
#         )
#
#         # Original Eq. (11)
#         if fitness[i] < rand_fitness:
#
#             # Case C1
#             new_x = (
#                 x
#                 + (x - best_z) * cauchy
#             )
#
#         else:
#
#             # Case C2
#             new_x = (
#                 x
#                 + (best_z - n * x) * cauchy
#             )
#
#         return new_x
#
#     # -------------------------------------------------
#     # 8. Mutation phase
#     # Original Eq. (15)
#     # -------------------------------------------------
#
#     def _mutation(self, x):
#
#         r2 = self.rng.random(self.dim)
#
#         new_x = (
#             x
#             + 0.1
#             * r2
#             * (self.ub - self.lb)
#         )
#
#         return new_x
#
#     # -------------------------------------------------
#     # 9. Fitness evaluations per generation
#     # -------------------------------------------------
#
#     @staticmethod
#     def per_gen(P, cfg):
#
#         mutation_count = max(
#             1,
#             int(np.ceil(0.20 * P))
#         )
#
#         return (
#             2 * int(P)
#             + mutation_count
#         )
#
#     # -------------------------------------------------
#     # 10. Main optimization procedure
#     # -------------------------------------------------
#
#     def run(self):
#
#         P = self.pop
#         D = self.dim
#         G = self.gens
#
#         # ---------------------------------------------
#         # Phase 1: Initialization (Eq. 1)
#         # ---------------------------------------------
#
#         solutions = self.rng.uniform(
#             self.lb,
#             self.ub,
#             size=(P, D)
#         )
#
#         fitness = np.empty(
#             P,
#             dtype=float
#         )
#
#         for i in range(P):
#
#             fitness[i] = self._fitness(
#                 solutions[i]
#             )
#
#         # Sort population
#         order = np.argsort(fitness)
#
#         solutions = solutions[order].copy()
#         fitness = fitness[order].copy()
#
#         # Global best
#         best_z = solutions[0].copy()
#         best_f = float(fitness[0])
#
#         history = [best_f]
#
#         # ---------------------------------------------
#         # Phase 2: Main optimization loop
#         # ---------------------------------------------
#
#         for t in range(1, G + 1):
#
#             # -----------------------------------------
#             # Control factor: Original Eq. (8)
#             # -----------------------------------------
#
#             progress = t / G
#
#             CF = (
#                 (1.0 - progress)
#                 ** (2.0 * progress)
#             )
#
#             # -----------------------------------------
#             # Foraging phase
#             # Searching or Pouncing
#             # -----------------------------------------
#
#             for i in range(P):
#
#                 current_x = solutions[i].copy()
#                 current_f = float(fitness[i])
#
#                 # Searching for prey: Eq. (4)-(5)
#                 if t <= self.EF * G:
#
#                     new_x = self._searching(
#                         solutions,
#                         i
#                     )
#
#                 # Pouncing on prey: Eq. (6)-(7)
#                 else:
#
#                     new_x = self._pouncing(
#                         current_x,
#                         best_z,
#                         CF
#                     )
#
#                 # Greedy selection
#                 solutions[i], fitness[i] = (
#                     self._greedy_selection(
#                         current_x,
#                         current_f,
#                         new_x
#                     )
#                 )
#
#                 # Update global best immediately
#                 if fitness[i] < best_f:
#
#                     best_f = float(fitness[i])
#                     best_z = solutions[i].copy()
#
#                 # -------------------------------------
#                 # Migration phase: Eq. (11)-(13)
#                 # -------------------------------------
#
#                 current_x = solutions[i].copy()
#                 current_f = float(fitness[i])
#
#                 new_x = self._migration(
#                     solutions,
#                     fitness,
#                     i,
#                     best_z
#                 )
#
#                 solutions[i], fitness[i] = (
#                     self._greedy_selection(
#                         current_x,
#                         current_f,
#                         new_x
#                     )
#                 )
#
#                 # Update global best
#                 if fitness[i] < best_f:
#
#                     best_f = float(fitness[i])
#                     best_z = solutions[i].copy()
#
#             # -----------------------------------------
#             # Mutation phase: Eq. (15)-(16)
#             # Apply to worst 20% of population
#             # -----------------------------------------
#
#             mutation_count = max(
#                 1,
#                 int(np.ceil(
#                     self.mutation_fraction * P
#                 ))
#             )
#
#             # Identify worst individuals
#             worst_indices = np.argsort(
#                 fitness
#             )[-mutation_count:]
#
#             for i in worst_indices:
#
#                 current_x = solutions[i].copy()
#                 current_f = float(fitness[i])
#
#                 new_x = self._mutation(
#                     current_x
#                 )
#
#                 # Greedy selection
#                 solutions[i], fitness[i] = (
#                     self._greedy_selection(
#                         current_x,
#                         current_f,
#                         new_x
#                     )
#                 )
#
#                 # Update global best
#                 if fitness[i] < best_f:
#
#                     best_f = float(fitness[i])
#                     best_z = solutions[i].copy()
#
#             # -----------------------------------------
#             # Sort population
#             # -----------------------------------------
#
#             order = np.argsort(fitness)
#
#             solutions = solutions[order].copy()
#             fitness = fitness[order].copy()
#
#             # Record best-so-far fitness
#             history.append(best_f)
#
#         # ---------------------------------------------
#         # Return best solution
#         # ---------------------------------------------
#
#         return (
#             best_z,
#             best_f,
#             np.asarray(history, dtype=float)
#         )


class BNCO:
    """Black-Necked Crane Optimizer (BNCO).

    Supports random initialization and priority-weighted
    K-means initialization.
    """

    def __init__(self, ev, cfg, rng, gens: Optional[int] = None,
                 seeded: bool = False):

        self.ev, self.cfg, self.rng = ev, cfg, rng
        self.seeded = seeded

        self.pop = int(cfg.pop)
        self.dim = int(cfg.dim)
        self.gens = int(cfg.gens if gens is None else gens)

        self.lb = 0.0
        self.ub = float(cfg.area)

        # Original BNCO parameters
        self.EF = 0.5
        self.tau = 1.5
        self.s = 0.01
        self.mutation_fraction = 0.20

        if self.pop < 3:
            raise ValueError("BNCO requires a population of at least 3.")

        if self.gens < 1:
            raise ValueError("BNCO requires at least one generation.")

        numerator = (
            math.gamma(1.0 + self.tau)
            * math.sin(math.pi * self.tau / 2.0)
        )

        denominator = (
            self.tau
            * math.gamma((1.0 + self.tau) / 2.0)
            * (2.0 ** ((self.tau - 1.0) / 2.0))
        )

        self.sigma = (numerator / denominator) ** (1.0 / self.tau)

    @staticmethod
    def per_gen(P, cfg):
        mutation_count = max(1, int(np.ceil(0.20 * P)))
        return 2 * int(P) + mutation_count

    def run(self):

        cfg, rng, ev = self.cfg, self.rng, self.ev
        A, P, D, G = cfg.area, self.pop, self.dim, self.gens

        # ---------------------------------------------
        # Initialization
        # ---------------------------------------------
        z = rng.uniform(0.0, A, size=(P, D))

        # ---------------------------------------------
        # Optional priority-weighted K-means initialization
        # ---------------------------------------------
        if self.seeded:

            cent = weighted_kmeans(
                ev.sc.g,
                ev.sc.alpha,
                cfg.n_uav,
                rng,
                cfg.kmeans_iters
            )

            n_seed = int(round(cfg.seed_fraction * P))

            for p in range(n_seed):
                z[p] = np.clip(
                    cent.reshape(-1)
                    + rng.normal(
                        0.0,
                        cfg.seed_noise_frac * A,
                        D
                    ),
                    0.0,
                    A
                )

        # ---------------------------------------------
        # Evaluate initial population
        # ---------------------------------------------
        fit = _eval_all(ev, z)
        fit[~np.isfinite(fit)] = float("inf")

        order = np.argsort(fit)
        z, fit = z[order].copy(), fit[order].copy()

        g = int(np.argmin(fit))
        gbest, gfit = z[g].copy(), float(fit[g])

        hist = [gfit]

        # ---------------------------------------------
        # Main BNCO optimization loop
        # ---------------------------------------------
        for t in range(1, G + 1):

            # Control factor: Original Eq. (8)
            progress = t / G
            CF = (1.0 - progress) ** (2.0 * progress)

            # -----------------------------------------
            # Foraging and migration phases
            # -----------------------------------------
            for i in range(P):

                current_x = z[i].copy()
                current_f = float(fit[i])

                # Searching for prey: Original Eq. (4)
                if t <= self.EF * G:

                    indices = rng.choice(
                        P,
                        size=2,
                        replace=False
                    )

                    r1, r2 = indices
                    rand = rng.random(D)

                    new_x = (
                        z[i]
                        + np.abs(z[r1] - z[r2]) * rand
                    )

                # Pouncing on prey: Original Eq. (6)-(10)
                else:

                    mu = rng.random(D)
                    upsilon = rng.random(D)
                    upsilon = np.maximum(upsilon, 1e-12)

                    WL = (
                        0.5
                        * self.s
                        * mu
                        * self.sigma
                        / (np.abs(upsilon) ** (1.0 / self.tau))
                    )

                    new_x = gbest + z[i] * CF * WL

                # Greedy selection after foraging
                new_x = np.clip(new_x, 0.0, A)
                new_f = float(ev.fitness(new_x))

                if not np.isfinite(new_f):
                    new_f = float("inf")

                if new_f < current_f:
                    z[i] = new_x.copy()
                    fit[i] = new_f

                if fit[i] < gfit:
                    gfit, gbest = float(fit[i]), z[i].copy()

                # -------------------------------------
                # Migration phase: Original Eq. (11)-(14)
                # -------------------------------------
                current_x = z[i].copy()
                current_f = float(fit[i])

                candidates = np.delete(np.arange(P), i)
                rand_index = rng.choice(candidates)

                rand_fitness = fit[rand_index]

                cauchy = rng.standard_cauchy(D)
                r1 = rng.random()

                n = 2.0 * np.sin(r1 + math.pi / 2.0)

                if fit[i] < rand_fitness:
                    new_x = z[i] + (z[i] - gbest) * cauchy
                else:
                    new_x = z[i] + (gbest - n * z[i]) * cauchy

                # Greedy selection after migration
                new_x = np.clip(new_x, 0.0, A)
                new_f = float(ev.fitness(new_x))

                if not np.isfinite(new_f):
                    new_f = float("inf")

                if new_f < current_f:
                    z[i] = new_x.copy()
                    fit[i] = new_f

                if fit[i] < gfit:
                    gfit, gbest = float(fit[i]), z[i].copy()

            # -----------------------------------------
            # Mutation phase: worst 20% of population
            # -----------------------------------------
            mutation_count = max(
                1,
                int(np.ceil(self.mutation_fraction * P))
            )

            worst_indices = np.argsort(fit)[-mutation_count:]

            for i in worst_indices:

                current_x = z[i].copy()
                current_f = float(fit[i])

                r2 = rng.random(D)

                new_x = z[i] + 0.1 * r2 * A

                new_x = np.clip(new_x, 0.0, A)
                new_f = float(ev.fitness(new_x))

                if not np.isfinite(new_f):
                    new_f = float("inf")

                if new_f < current_f:
                    z[i] = new_x.copy()
                    fit[i] = new_f

                if fit[i] < gfit:
                    gfit, gbest = float(fit[i]), z[i].copy()

            # -----------------------------------------
            # Sort population
            # -----------------------------------------
            order = np.argsort(fit)
            z, fit = z[order].copy(), fit[order].copy()

            hist.append(gfit)

        return gbest, gfit, np.asarray(hist, dtype=float)
class cco:

    def __init__(self, ev, cfg, rng, gens=None, seeded: bool = False):
        self.ev = ev
        self.cfg = cfg
        self.rng = rng
        self.gens = cfg.gens if gens is None else gens
        self.seeded = seeded

    @staticmethod
    def per_gen(P, cfg):
        return P

    def run(self):

        # rng = self.rng
        # cfg = self.cfg
        # ev = self.ev
        cfg, rng, ev = self.cfg, self.rng, self.ev
        A, P, D, G = cfg.area, cfg.pop, cfg.dim, self.gens

        # ---------------------------------------------
        # Initialization
        # ---------------------------------------------
        x = rng.uniform(0.0, A, size=(P, D))
        # A, P, D, G = cfg.area, self.pop, self.dim, self.gens

        # P = cfg.pop
        # D = cfg.dim
        # A = cfg.area
        # G = self.gens

        # Initialization
        # x = rng.uniform(0.0, A, size=(P, D))



        # #option1 normal initial
        #
        # fitness = np.array(
        #     [ev.fitness(x[i]) for i in range(P)],
        #     dtype=float
        # )
        #
        # fitness[~np.isfinite(fitness)] = np.inf
        #
        # order = np.argsort(fitness)
        # x = x[order].copy()
        # fitness = fitness[order].copy()
        #
        # gbest = x[0].copy()
        # gfit = float(fitness[0])
        #
        # hist = [gfit]
        #
        # #option1 normal initial end

        #option2 Priority based initial
        # ---------------------------------------------
        # Optional priority-weighted K-means initialization
        # ---------------------------------------------
        if self.seeded:

            cent = weighted_kmeans(
                ev.sc.g,
                ev.sc.alpha,
                cfg.n_uav,
                rng,
                cfg.kmeans_iters
            )

            n_seed = int(round(cfg.seed_fraction * P))

            for p in range(n_seed):
                x[p] = np.clip(
                    cent.reshape(-1)
                    + rng.normal(
                        0.0,
                        cfg.seed_noise_frac * A,
                        D
                    ),
                    0.0,
                    A
                )

        # ---------------------------------------------
        # Evaluate initial population
        # ---------------------------------------------
        fit = _eval_all(ev, x)
        fit[~np.isfinite(fit)] = float("inf")

        order = np.argsort(fit)
        x, fitness = x[order].copy(), fit[order].copy()

        g = int(np.argmin(fit))
        gbest, gfit = x[g].copy(), float(fit[g])

        hist = [gfit]
        #option2priority based initial


        K = 0.5
        kp = max(1, P // 2)
        KP = rng.choice(P, size=kp, replace=False)

        for iteration in range(1, G + 1):

            # PCA transformation
            x_mean = np.mean(x, axis=0)
            x_centered = x - x_mean

            C = np.cov(x_centered[P // 2:, :], rowvar=False)
            C = np.atleast_2d(C)
            C = np.nan_to_num(C)

            _, V = np.linalg.eigh(C)
            x_pca = x @ V

            a1 = 1
            a2 = 1

            for j in range(P):

                alpha = (
                    (np.cos(iteration * np.pi / G) + 1.0) / 3.0
                    + 0.2
                )

                U = rng.random(D) > alpha
                r = float(rng.random())
                r1 = alpha

                idx1 = rng.integers(0, j + 1)
                idx2 = rng.integers(0, P)
                idx3 = rng.integers(0, j + 1)
                idx4 = rng.integers(0, P)
                idx5 = rng.integers(0, j + 1)
                idx6 = rng.integers(0, P)

                if j in KP:

                    new_x_pca = (
                        U * x_pca[idx1]
                        + (~U) * (
                            x_pca[j] * r1
                            + x_pca[idx3] * (1.0 - r1)
                            + r * (
                                x_pca[idx4] - x_pca[idx5]
                                + (1.0 - r) * (
                                    x_pca[idx6] - x_pca[idx2]
                                )
                            )
                        )
                    )

                    new_x = new_x_pca @ V.T

                else:

                    new_x = (
                        U * x[idx1]
                        + (~U) * (
                            x[j] * r1
                            + x[idx3] * (1.0 - r1)
                            + r * (
                                x[idx4] - x[idx5]
                                + (1.0 - r) * (
                                    x[idx6] - x[idx2]
                                )
                            )
                        )
                    )

                # Boundary handling
                invalid = (new_x < 0.0) | (new_x > A)
                new_x[invalid] = rng.uniform(
                    0.0, A, size=np.sum(invalid)
                )

                new_fitness = float(ev.fitness(new_x))

                if not np.isfinite(new_fitness):
                    new_fitness = np.inf

                # Greedy selection
                if new_fitness < fitness[j]:

                    x[j] = new_x
                    fitness[j] = new_fitness

                    if j in KP:
                        a1 += 1
                    else:
                        a2 += 1

                    if new_fitness < gfit:
                        gfit = new_fitness
                        gbest = new_x.copy()

            # Adaptive PCA group selection
            K = (a1 / K) / (
                (a1 / K) + (a2 / (1.0 - K))
            )

            K = np.clip(K, 0.3, 0.7)

            kp = int(round(K * P))
            kp = max(1, min(P, kp))

            KP = rng.choice(P, size=kp, replace=False)

            # Sort population
            order = np.argsort(fitness)
            x = x[order].copy()
            fitness = fitness[order].copy()

            if fitness[0] < gfit:
                gfit = float(fitness[0])
                gbest = x[0].copy()

            hist.append(gfit)

        return gbest, gfit, np.asarray(hist, dtype=float)
# class BNCO:
#     """Black-Necked Crane Optimizer (BNCO).
#
#     Supports random initialization and priority-weighted
#     K-means initialization.
#     """
#
#     def __init__(self, ev, cfg, rng, gens: Optional[int] = None,
#                  seeded: bool = False):
#
#         self.ev = ev
#         self.cfg = cfg
#         self.rng = rng
#         self.seeded = seeded
#
#         self.pop = int(cfg.pop)
#         self.dim = int(cfg.dim)
#         self.gens = int(cfg.gens if gens is None else gens)
#
#         self.lb = 0.0
#         self.ub = float(cfg.area)
#
#         # Original BNCO parameters
#         self.EF = 0.5
#         self.tau = 1.5
#         self.s = 0.01
#         self.mutation_fraction = 0.20
#
#         if self.pop < 3:
#             raise ValueError("BNCO requires a population of at least 3.")
#
#         if self.gens < 1:
#             raise ValueError("BNCO requires at least one generation.")
#
#         numerator = (
#                 math.gamma(1.0 + self.tau)
#                 * math.sin(math.pi * self.tau / 2.0)
#         )
#
#         denominator = (
#                 self.tau
#                 * math.gamma((1.0 + self.tau) / 2.0)
#                 * (2.0 ** ((self.tau - 1.0) / 2.0))
#         )
#
#         self.sigma = (numerator / denominator) ** (1.0 / self.tau)
#
#     @staticmethod
#     def per_gen(P, cfg):
#         mutation_count = max(1, int(np.ceil(0.20 * P)))
#         return 2 * int(P) + mutation_count
#
#     def run(self):
#
#         cfg, rng, ev = self.cfg, self.rng, self.ev
#         A, P, D, G = cfg.area, self.pop, self.dim, self.gens
#
#         # ---------------------------------------------
#         # Initialization: Original Eq. (1)
#         # ---------------------------------------------
#         z = rng.uniform(0.0, A, size=(P, D))
#
#         # ---------------------------------------------
#         # Optional priority-weighted K-means initialization
#         # ---------------------------------------------
#         if self.seeded:
#
#             cent = weighted_kmeans(
#                 ev.sc.g,
#                 ev.sc.alpha,
#                 cfg.n_uav,
#                 rng,
#                 cfg.kmeans_iters
#             )
#
#             n_seed = int(round(cfg.seed_fraction * P))
#
#             for p in range(n_seed):
#                 z[p] = np.clip(
#                     cent.reshape(-1)
#                     + rng.normal(
#                         0.0,
#                         cfg.seed_noise_frac * A,
#                         D
#                     ),
#                     0.0,
#                     A
#                 )
#
#         # ---------------------------------------------
#         # Evaluate initial population
#         # ---------------------------------------------
#         fit = np.array(
#             [ev.fitness(x) for x in z],
#             dtype=float
#         )
#
#         fit[~np.isfinite(fit)] = float("inf")
#
#         order = np.argsort(fit)
#         z, fit = z[order].copy(), fit[order].copy()
#
#         gbest = z[0].copy()
#         gfit = float(fit[0])
#
#         hist = [gfit]
#
#         # ---------------------------------------------
#         # Main BNCO optimization loop
#         # ---------------------------------------------
#         for t in range(1, G + 1):
#
#             # Control factor: Original Eq. (8)
#             progress = t / G
#             CF = (1.0 - progress) ** (2.0 * progress)
#
#             # -----------------------------------------
#             # Foraging and migration phases
#             # -----------------------------------------
#             for i in range(P):
#
#                 current_x = z[i].copy()
#                 current_f = float(fit[i])
#
#                 # Searching for prey: Original Eq. (4)
#                 if t <= self.EF * G:
#
#                     indices = rng.choice(
#                         P,
#                         size=2,
#                         replace=False
#                     )
#
#                     r1, r2 = indices
#                     rand = rng.random(D)
#
#                     new_x = (
#                             z[i]
#                             + np.abs(z[r1] - z[r2]) * rand
#                     )
#
#                 # Pouncing on prey: Original Eq. (6)-(10)
#                 else:
#
#                     mu = rng.random(D)
#                     upsilon = rng.random(D)
#                     upsilon = np.maximum(upsilon, 1e-12)
#
#                     WL = (
#                             0.5
#                             * self.s
#                             * mu
#                             * self.sigma
#                             / (np.abs(upsilon) ** (1.0 / self.tau))
#                     )
#
#                     new_x = gbest + z[i] * CF * WL
#
#                 # Greedy selection after foraging
#                 new_x = np.clip(new_x, 0.0, A)
#                 new_f = float(ev.fitness(new_x))
#
#                 if not np.isfinite(new_f):
#                     new_f = float("inf")
#
#                 if new_f < current_f:
#                     z[i] = new_x.copy()
#                     fit[i] = new_f
#
#                 if fit[i] < gfit:
#                     gfit = float(fit[i])
#                     gbest = z[i].copy()
#
#                 # -------------------------------------
#                 # Migration phase: Original Eq. (11)-(14)
#                 # -------------------------------------
#                 current_x = z[i].copy()
#                 current_f = float(fit[i])
#
#                 candidates = np.delete(np.arange(P), i)
#                 rand_index = rng.choice(candidates)
#
#                 rand_fitness = fit[rand_index]
#
#                 cauchy = rng.standard_cauchy(D)
#                 r1 = rng.random()
#
#                 n = 2.0 * np.sin(r1 + math.pi / 2.0)
#
#                 if fit[i] < rand_fitness:
#                     new_x = z[i] + (z[i] - gbest) * cauchy
#                 else:
#                     new_x = z[i] + (gbest - n * z[i]) * cauchy
#
#                 # Greedy selection after migration
#                 new_x = np.clip(new_x, 0.0, A)
#                 new_f = float(ev.fitness(new_x))
#
#                 if not np.isfinite(new_f):
#                     new_f = float("inf")
#
#                 if new_f < current_f:
#                     z[i] = new_x.copy()
#                     fit[i] = new_f
#
#                 if fit[i] < gfit:
#                     gfit = float(fit[i])
#                     gbest = z[i].copy()
#
#             # -----------------------------------------
#             # Mutation phase: worst 20% of population
#             # -----------------------------------------
#             mutation_count = max(
#                 1,
#                 int(np.ceil(self.mutation_fraction * P))
#             )
#
#             worst_indices = np.argsort(fit)[-mutation_count:]
#
#             for i in worst_indices:
#
#                 current_x = z[i].copy()
#                 current_f = float(fit[i])
#
#                 r2 = rng.random(D)
#
#                 new_x = (
#                         z[i]
#                         + 0.1 * r2 * A
#                 )
#
#                 new_x = np.clip(new_x, 0.0, A)
#                 new_f = float(ev.fitness(new_x))
#
#                 if not np.isfinite(new_f):
#                     new_f = float("inf")
#
#                 if new_f < current_f:
#                     z[i] = new_x.copy()
#                     fit[i] = new_f
#
#                 if fit[i] < gfit:
#                     gfit = float(fit[i])
#                     gbest = z[i].copy()
#
#             # Sort population
#             order = np.argsort(fit)
#             z, fit = z[order].copy(), fit[order].copy()
#
#             hist.append(gfit)
#
#         return gbest, gfit, np.asarray(hist, dtype=float)
#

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



# =============================================================================
# 6. Trials, experiments
# # =============================================================================

METHODS = ["Hybrid", "bnco","cco", "ga"]

def make_optimizer(name: str, ev: Evaluator, cfg: Config, rng: np.random.Generator):
    if name == "Hybrid":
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
    # if name == "pso":
    #     return CanonicalPSO(ev, cfg, rng, gens)
    if name == "ga":
        # the GA evaluates P - elite children per generation
        g = gens if not cfg.equal_evals else max(1, int(round((evals_hybrid - P) / (P - cfg.elite_count))))
        return CanonicalGA(ev, cfg, rng, g)
    # if name =="cco":
    #     return cco(ev, cfg, rng,seeded=True)
    if name == "cco":
        cco_gens = cfg.gens

        if cfg.equal_evals:
            cco_gens = max(
                1,
                int(round((evals_hybrid - P) / P))
            )

        return cco(
            ev,
            cfg,
            rng,
            gens=cco_gens,
            seeded=True
        )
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
            gens=bnco_gens,
            seeded=True
        )
    # if name == "ddqn":
    #     return DDQN(ev, cfg, rng, steps)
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
                # assignment_mode="nearest"
                assignment_mode="priority_capacity",
                fitness_mode="cple"
            )
        elif m == "cco":
            ev = Evaluator(
                cfg,
                sc,
                # assignment_mode="nearest"
                assignment_mode="priority_capacity",
                fitness_mode="cple"
            )
        else:
            ev = Evaluator(
                cfg,
                sc,
                assignment_mode="priority_capacity",
                fitness_mode="current"
            )
        # print(f"Algorithm: {m}, Assignment mode: {ev.assignment_mode}")
        ev.record = bool(record) and m == "Hybrid"
        rng = np.random.default_rng(seed * 7919 + 101 * (k + 1))
        # t0 = time.time()
        t0 = time.perf_counter()

        z, j, hist = make_optimizer(m, ev, cfg, rng).run()
        # dt = time.time() - t0
        dt = time.perf_counter() - t0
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



# def save_csv(res: List[Dict], methods: List[str], path: str):
#     keys = list(res[0]["out"][methods[0]]["metrics"].keys())
#     with open(path, "w", newline="") as fh:
#         w = csv.writer(fh)
#         w.writerow(["seed", "method", "evals", "runtime_s"] + keys)
#         for r in res:
#             for m in methods:
#                 o = r["out"][m]
#                 w.writerow([r["seed"], m, o["evals"], f"{o['runtime']:.3f}"] + [o["metrics"][k] for k in keys])





def save_csv(res: List[Dict], methods: List[str], path: str):

    # Extract metric names
    keys = list(res[0]["out"][methods[0]]["metrics"].keys())

    # Create output directory
    output_dir = os.path.dirname(path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    headers = ["seed", "method", "evals", "runtime_s"] + keys

    # -------------------------------------------------
    # 1. Save consolidated results (all methods)
    # -------------------------------------------------
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(headers)

        for r in res:
            for m in methods:
                o = r["out"][m]

                w.writerow(
                    [r["seed"], m, o["evals"],
                     f"{o['runtime']:.3f}"]
                    + [o["metrics"][k] for k in keys]
                )

    # -------------------------------------------------
    # 2. Save individual results (one file per method)
    # -------------------------------------------------
    base_dir = output_dir if output_dir else "."

    for m in methods:

        filename = os.path.join(base_dir, f"{m}_results.csv")

        with open(filename, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(headers)

            for r in res:
                o = r["out"][m]

                w.writerow(
                    [r["seed"], m, o["evals"],
                     f"{o['runtime']:.3f}"]
                    + [o["metrics"][k] for k in keys]
                )

    print(f"Consolidated results saved to: {path}")
    print(f"Individual method results saved in: {base_dir}")

def significance(res: List[Dict], ref: str, others: List[str]):
    """Wilcoxon signed-rank and paired t-test of the Hybrid method against each baseline (Sec. 6.2)."""
    try:
        from scipy.stats import wilcoxon, ttest_rel
    except Exception:
        print("(scipy not available: significance tests skipped)")
        return
    print("\nSignificance tests (Hybrid vs baseline):")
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
        "Hybrid",
        ["bnco","cco", "ga"]
    )
    save_csv(res, METHODS, os.path.join(outdir, "table4_per_trial.csv"))
    if plots:
        plot_main(cfg, res, outdir)
    return res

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
    # mk = dict(Hybrid="^", ddqn="s", pso="o", ga="D")
    mk = dict(
        Hybrid="^",
        bnco="P",
        cco='C',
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
    ap.add_argument("--fitness-mode",choices=["current", "multi","cple"],default="current",help="Select current or five-component fitness")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--out", default="results_base")
    ap.add_argument("--plots", action="store_true")
    ap.add_argument("--equal-evals", action="store_true",default=False, help="same number of evaluations for PSO/GA/DDQN as the hybrid")
    ap.add_argument("--t-op", type=float, default=None, help="operation interval for the hover energy offset [s] (default 0)")
    a = ap.parse_args()

    kw = {}
    if a.equal_evals: kw["equal_evals"] = True
    if a.t_op is not None: kw["t_op"] = a.t_op

    # cfg = replace(Config(), **kw) if kw else Config()
    kw["fitness_mode"] = a.fitness_mode
    cfg = replace(Config(), **kw)
    os.makedirs(a.out, exist_ok=True)
    seeds = [a.seed + t for t in range(a.trials)]
    t0 = time.time()
    print(f"N={cfg.n_uav} M={cfg.n_users} P={cfg.pop} G={cfg.gens} R_cov={cfg.r_cov:.2f} m trials={a.trials} "
          f"weights=({cfg.w1},{cfg.w2},{cfg.w3}) T_op={cfg.t_op}")
    res_main = None
    if a.exp in ("main", "all", "temporal"):
        res_main = exp_main(cfg, seeds, a.workers, a.out, a.plots)
    print(f"\ntotal time {time.time() - t0:.1f}s ; results in ./{a.out}/")


if __name__ == "__main__":
    main()
