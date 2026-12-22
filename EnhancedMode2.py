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
    t_deadline_max: float = 10.0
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
    pop: int = 50                    # P
    gens: int = 100                   # G_max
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
    t_op: float = 10.0                # operation interval T_op [s]. The paper gives no value; its Table 5 /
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

    # def _nearest_capacity_assignment(
    #         self,
    #         ok: np.ndarray,
    #         d2: np.ndarray,
    #         rate: np.ndarray
    # ) -> np.ndarray:
    #     """
    #     Nearest feasible UAV association with CPU-capacity-aware fallback.
    #
    #     1. Process tasks with fewer eligible UAVs first.
    #     2. Give higher-priority tasks precedence.
    #     3. For each task, try eligible UAVs from nearest to farthest.
    #     4. Assign to the first UAV with sufficient remaining minimum CPU capacity.
    #     5. Leave the task unassigned if no eligible UAV has capacity.
    #     """
    #
    #     cfg, sc = self.cfg, self.sc
    #     N, M = cfg.n_uav, cfg.n_users
    #
    #     assign = np.full(M, -1, dtype=int)
    #
    #     # Remaining CPU capacity at each UAV
    #     remaining = np.full(N, cfg.f_tot, dtype=float)
    #
    #     tol = 1e-9
    #
    #     if cfg.f_min > cfg.f_tot + tol:
    #         raise ValueError(
    #             "Minimum task CPU frequency exceeds total UAV CPU capacity."
    #         )
    #
    #     # Number of radio-feasible UAVs for each task
    #     eligible_count = np.sum(ok, axis=0)
    #
    #     # Estimate the best possible service latency for ordering tasks.
    #     # This is used only as a tie-breaker, not to select the UAV.
    #     best_latency = np.full(M, np.inf, dtype=float)
    #
    #     for j in range(M):
    #
    #         candidates = np.flatnonzero(ok[:, j])
    #
    #         if candidates.size > 0:
    #             estimated_latency = (
    #                     sc.D[j] / rate[candidates, j]
    #                     + sc.C[j] / cfg.f_max
    #             )
    #
    #             best_latency[j] = np.min(estimated_latency)
    #
    #     # Tasks with no eligible UAVs are placed last.
    #     primary = np.where(
    #         eligible_count == 0,
    #         N + 1,
    #         eligible_count
    #     )
    #
    #     # Task processing order:
    #     # 1. Fewer eligible UAVs first.
    #     # 2. Higher priority first.
    #     # 3. Lower estimated service latency first.
    #     # 4. Lower task index first.
    #     order = np.lexsort((
    #         np.arange(M),
    #         best_latency,
    #         -sc.alpha,
    #         primary
    #     ))
    #
    #     # Assign tasks one by one
    #     for j in order:
    #
    #         # UAVs satisfying both SINR and coverage constraints
    #         candidates = np.flatnonzero(ok[:, j])
    #
    #         if candidates.size == 0:
    #             continue
    #
    #         # Keep only UAVs with sufficient remaining CPU capacity
    #         capacity_feasible = (
    #                 remaining[candidates] >= cfg.f_min - tol
    #         )
    #
    #         candidates = candidates[capacity_feasible]
    #
    #         if candidates.size == 0:
    #             continue
    #
    #         # Sort eligible UAVs by distance, nearest first
    #         candidates = candidates[
    #             np.argsort(d2[candidates, j])
    #         ]
    #
    #         # Select the nearest UAV with sufficient CPU capacity
    #         u = int(candidates[0])
    #
    #         assign[j] = u
    #
    #         # Reserve minimum CPU capacity for this task
    #         remaining[u] -= cfg.f_min
    #
    #     return assign
    def _nearest_capacity_assignment(self, ok, d2, rate=None):

        cfg = self.cfg

        K, M = ok.shape

        # Number of radio-feasible UAVs for each task
        n_available = np.sum(ok, axis=0)

        # Task priorities: replace this with your actual
        # priority array if its name is different.
        priority = self.sc.alpha

        # Initialize all tasks as unassigned
        assign = np.full(M, -1, dtype=int)

        # Remaining CPU capacity of each UAV
        remaining = np.full(K, cfg.f_tot, dtype=float)

        # Process tasks:
        # 1. Fewest available UAVs first
        # 2. Higher priority first
        # 3. Task index as deterministic tie-breaker
        task_order = np.lexsort((
            np.arange(M),
            -priority,
            n_available
        ))

        for j in task_order:

            # No radio-feasible UAV
            if n_available[j] == 0:
                continue

            # Feasible UAVs sorted by increasing distance
            candidates = np.flatnonzero(ok[:, j])
            candidates = candidates[
                np.argsort(d2[candidates, j])
            ]

            # Select the nearest UAV with sufficient CPU capacity
            for i in candidates:

                if remaining[i] >= cfg.f_min:
                    assign[j] = i
                    remaining[i] -= cfg.f_min
                    break

        return assign

    # def _deadline_priority_admission(
    #         self,
    #         ok: np.ndarray,
    #         d2: np.ndarray,
    #         rate: np.ndarray
    # ) -> Tuple[np.ndarray, np.ndarray]:
    #     """
    #     Deadline- and priority-aware task admission with capped CPU allocation.
    #
    #     Admission order:
    #         1. Fewer deadline-feasible UAVs first.
    #         2. Higher priority first.
    #         3. Smaller best achievable deadline slack first.
    #
    #     UAV selection:
    #         Nearest deadline-feasible UAV with sufficient CPU capacity.
    #
    #     CPU allocation:
    #         1. Initially allocate the minimum frequency required
    #            to satisfy each admitted task's deadline.
    #         2. Redistribute unused CPU capacity among admitted tasks
    #            according to their priorities.
    #         3. Never allocate more than f_max to an individual task.
    #         4. Never exceed the total CPU capacity of a UAV.
    #     """
    #
    #     cfg, sc = self.cfg, self.sc
    #     K, M = cfg.n_uav, cfg.n_users
    #
    #     # --------------------------------------------------
    #     # 0. Configuration and input validation
    #     # --------------------------------------------------
    #
    #     if not cfg.deadline_enabled:
    #         raise ValueError(
    #             "deadline_priority assignment requires deadline_enabled=True."
    #         )
    #
    #     if not (0.0 < cfg.f_min <= cfg.f_max):
    #         raise ValueError("Invalid CPU frequency bounds.")
    #
    #     if cfg.f_tot < cfg.f_min:
    #         raise ValueError(
    #             "Total UAV CPU capacity must be at least f_min."
    #         )
    #
    #     if not np.all(np.isfinite(sc.alpha)):
    #         raise ValueError("Task priorities must be finite.")
    #
    #     if np.any(sc.alpha < 0.0):
    #         raise ValueError("Task priorities must be non-negative.")
    #
    #     if not (
    #             ok.shape == (K, M)
    #             and d2.shape == (K, M)
    #             and rate.shape == (K, M)
    #     ):
    #         raise ValueError("Invalid dimensions of ok, d2, or rate.")
    #
    #     if not (
    #             np.all(np.isfinite(sc.C))
    #             and np.all(np.isfinite(sc.D))
    #             and np.all(np.isfinite(sc.Tmax))
    #     ):
    #         raise ValueError("Task parameters must be finite.")
    #
    #     if np.any(sc.C <= 0.0) or np.any(sc.D < 0.0):
    #         raise ValueError("Invalid task computation or data size.")
    #
    #     # --------------------------------------------------
    #     # 1. Initialize assignment and CPU allocation
    #     # --------------------------------------------------
    #
    #     assign = np.full(M, -1, dtype=int)
    #     f = np.zeros(M, dtype=float)
    #
    #     # Remaining CPU capacity of each UAV
    #     remaining_cpu = np.full(K, cfg.f_tot, dtype=float)
    #
    #     # Required CPU for each task-UAV combination
    #     required_cpu = np.full((K, M), np.inf, dtype=float)
    #
    #     # IMPORTANT:
    #     # Initialize to -inf because we calculate maximum slack.
    #     best_slack = np.full(M, -np.inf, dtype=float)
    #
    #     # Number of deadline-feasible UAVs for each task
    #     feasible_count = np.zeros(M, dtype=int)
    #
    #     tol = 1e-9 * max(cfg.f_tot, 1.0)
    #
    #     # --------------------------------------------------
    #     # 2. Calculate deadline-feasible CPU requirements
    #     # --------------------------------------------------
    #
    #     for j in range(M):
    #
    #         candidates = np.flatnonzero(ok[:, j])
    #
    #         for i in candidates:
    #
    #             if not np.isfinite(rate[i, j]) or rate[i, j] <= 0.0:
    #                 continue
    #
    #             # Transmission latency
    #             t_tx = sc.D[j] / rate[i, j]
    #
    #             # Time available for computation
    #             t_comp_available = sc.Tmax[j] - t_tx
    #
    #             if t_comp_available <= 0.0:
    #                 continue
    #
    #             # Minimum CPU frequency required by the deadline
    #             f_req = sc.C[j] / t_comp_available
    #
    #             # Respect minimum CPU frequency
    #             f_req = max(cfg.f_min, f_req)
    #
    #             # Individual CPU feasibility
    #             if f_req > cfg.f_max + tol:
    #                 continue
    #
    #             required_cpu[i, j] = f_req
    #
    #             # Deadline slack at maximum CPU frequency
    #             slack = (
    #                     sc.Tmax[j]
    #                     - t_tx
    #                     - sc.C[j] / cfg.f_max
    #             )
    #
    #             # Store the maximum achievable slack
    #             best_slack[j] = max(best_slack[j], slack)
    #
    #             feasible_count[j] += 1
    #
    #     # --------------------------------------------------
    #     # 3. Determine task admission order
    #     # --------------------------------------------------
    #
    #     # Tasks without a deadline-feasible UAV are placed last
    #     priority_count = np.where(
    #         feasible_count == 0,
    #         K + 1,
    #         feasible_count
    #     )
    #
    #     # Set infinite slack for tasks with no feasible UAV
    #     best_slack[feasible_count == 0] = np.inf
    #
    #     # Order:
    #     # 1. Fewer deadline-feasible UAVs
    #     # 2. Higher task priority
    #     # 3. Smaller best achievable slack
    #     # 4. Lower task index
    #     task_order = np.lexsort((
    #         np.arange(M),
    #         best_slack,
    #         -sc.alpha,
    #         priority_count
    #     ))
    #
    #     # --------------------------------------------------
    #     # 4. Admit tasks and reserve their required CPU
    #     # --------------------------------------------------
    #
    #     for j in task_order:
    #
    #         candidates = np.flatnonzero(
    #             np.isfinite(required_cpu[:, j])
    #         )
    #
    #         if candidates.size == 0:
    #             continue
    #
    #         # Try the nearest feasible UAV first
    #         candidates = candidates[
    #             np.argsort(d2[candidates, j])
    #         ]
    #
    #         for i in candidates:
    #
    #             f_req = required_cpu[i, j]
    #
    #             # Check aggregate CPU capacity
    #             if remaining_cpu[i] + tol >= f_req:
    #                 assign[j] = i
    #                 f[j] = f_req
    #
    #                 # Reserve the required CPU
    #                 remaining_cpu[i] -= f_req
    #
    #                 break
    #
    #     # --------------------------------------------------
    #     # 5. Redistribute unused CPU capacity
    #     # --------------------------------------------------
    #
    #     for i in range(K):
    #
    #         # Tasks admitted to UAV i
    #         idx = np.flatnonzero(assign == i)
    #
    #         if idx.size == 0:
    #             continue
    #
    #         # CPU capacity remaining after initial allocation
    #         used_cpu = float(np.sum(f[idx]))
    #         unused_cpu = max(0.0, cfg.f_tot - used_cpu)
    #
    #         # Maximum additional CPU each task can receive
    #         headroom = cfg.f_max - f[idx]
    #
    #         # Tasks eligible for additional CPU
    #         active = headroom > tol
    #
    #         # Iterative priority-weighted redistribution
    #         while unused_cpu > tol and np.any(active):
    #
    #             active_local = np.flatnonzero(active)
    #
    #             # Priority weights of eligible tasks
    #             weights = np.asarray(
    #                 sc.alpha[idx[active_local]],
    #                 dtype=float
    #             )
    #
    #             # Fallback to equal weights if all priorities are zero
    #             if weights.sum() <= tol:
    #                 weights = np.ones(
    #                     active_local.size,
    #                     dtype=float
    #                 )
    #
    #             weights /= weights.sum()
    #
    #             # Proposed additional CPU shares
    #             shares = unused_cpu * weights
    #
    #             # Respect individual maximum CPU frequency
    #             increments = np.minimum(
    #                 shares,
    #                 headroom[active_local]
    #             )
    #
    #             # Update task CPU frequencies
    #             f[idx[active_local]] += increments
    #
    #             # Update remaining UAV CPU capacity
    #             allocated = float(np.sum(increments))
    #             unused_cpu = max(0.0, unused_cpu - allocated)
    #
    #             # Update individual task headroom
    #             headroom[active_local] -= increments
    #
    #             # Remove tasks that have reached f_max
    #             active[active_local] = (
    #                     headroom[active_local] > tol
    #             )
    #
    #             # Numerical safety
    #             if allocated <= tol:
    #                 break
    #
    #     # --------------------------------------------------
    #     # 6. Final CPU feasibility checks
    #     # --------------------------------------------------
    #
    #     for i in range(K):
    #
    #         idx = np.flatnonzero(assign == i)
    #
    #         if idx.size == 0:
    #             continue
    #
    #         total_allocated = float(np.sum(f[idx]))
    #
    #         if total_allocated > cfg.f_tot + tol:
    #             raise RuntimeError(
    #                 f"UAV {i}: allocated CPU exceeds total capacity."
    #             )
    #
    #         if np.any(f[idx] > cfg.f_max + tol):
    #             raise RuntimeError(
    #                 f"UAV {i}: a task exceeds maximum CPU frequency."
    #             )
    #
    #         if np.any(f[idx] < cfg.f_min - tol):
    #             raise RuntimeError(
    #                 f"UAV {i}: a task receives less than minimum CPU frequency."
    #             )
    #
    #         # Verify deadline feasibility after CPU redistribution
    #         for j in idx:
    #
    #             t_tx = sc.D[j] / rate[i, j]
    #             t_comp = sc.C[j] / f[j]
    #             total_latency = t_tx + t_comp
    #
    #             if total_latency > sc.Tmax[j] + 1e-9:
    #                 raise RuntimeError(
    #                     f"Task {j} assigned to UAV {i} "
    #                     f"violates its deadline."
    #                 )
    #
    #     return assign, f

    def _deadline_priority_admission(
            self,
            ok: np.ndarray,
            d2: np.ndarray,
            rate: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Deadline- and priority-aware task admission and CPU allocation.

        Admission order:
            1. Fewer deadline-feasible UAVs first.
            2. Higher priority first.
            3. Smaller remaining deadline slack first.

        UAV selection:
            Nearest deadline- and CPU-feasible UAV first.

        CPU allocation:
            Minimum frequency required to satisfy the deadline,
            subject to f_min and f_max.
        """

        cfg, sc = self.cfg, self.sc
        K, M = cfg.n_uav, cfg.n_users

        if not cfg.deadline_enabled:
            raise ValueError(
                "deadline_priority assignment requires deadline_enabled=True."
            )

        if cfg.f_min > cfg.f_max or cfg.f_min > cfg.f_tot:
            raise ValueError("Invalid CPU frequency configuration.")

        assign = np.full(M, -1, dtype=int)
        f = np.zeros(M, dtype=float)

        remaining_cpu = np.full(K, cfg.f_tot, dtype=float)

        # Required CPU for each task-UAV combination
        required_cpu = np.full((K, M), np.inf, dtype=float)

        # Best available deadline slack for each task
        best_slack = np.full(M, np.inf, dtype=float)

        # Number of UAVs that can individually serve each task
        feasible_count = np.zeros(M, dtype=int)

        # --------------------------------------------------
        # 1. Calculate deadline-feasible CPU requirements
        # --------------------------------------------------

        for j in range(M):

            candidates = np.flatnonzero(ok[:, j])

            for i in candidates:

                if rate[i, j] <= 0.0:
                    continue

                # Transmission latency
                t_tx = sc.D[j] / rate[i, j]

                # Remaining time for computation
                t_comp_available = sc.Tmax[j] - t_tx

                if t_comp_available <= 0.0:
                    continue

                # CPU frequency required to meet deadline
                f_req = sc.C[j] / t_comp_available

                # Respect minimum CPU frequency
                f_req = max(cfg.f_min, f_req)

                # Check individual CPU feasibility
                if f_req > cfg.f_max:
                    continue

                required_cpu[i, j] = f_req

                # Remaining slack when using maximum CPU
                slack = (
                        sc.Tmax[j]
                        - t_tx
                        - sc.C[j] / cfg.f_max
                )

                # best_slack[j] = min(best_slack[j], slack)
                best_slack[j] = max(best_slack[j], slack)
                feasible_count[j] += 1

        # --------------------------------------------------
        # 2. Determine task admission order
        # --------------------------------------------------

        # Tasks with no deadline-feasible UAV are placed last
        priority_count = np.where(
            feasible_count == 0,
            K + 1,
            feasible_count
        )

        # Order:
        # 1. Fewer feasible UAVs
        # 2. Higher priority
        # 3. Smaller deadline slack
        # 4. Lower task index for deterministic tie-breaking

        task_order = np.lexsort((
            np.arange(M),
            best_slack,
            -sc.alpha,
            priority_count
        ))

        # --------------------------------------------------
        # 3. Admit tasks and allocate CPU
        # --------------------------------------------------

        for j in task_order:

            candidates = np.flatnonzero(
                np.isfinite(required_cpu[:, j])
            )

            if candidates.size == 0:
                continue

            # Nearest feasible UAV first
            candidates = candidates[
                np.argsort(d2[candidates, j])
            ]

            for i in candidates:

                f_req = required_cpu[i, j]

                # Check remaining aggregate UAV CPU capacity
                if remaining_cpu[i] + 1e-9 * cfg.f_tot >= f_req:
                    # Admit task
                    assign[j] = i

                    # Allocate deadline-feasible CPU
                    f[j] = f_req

                    # Reserve allocated CPU
                    remaining_cpu[i] -= f_req

                    break

        return assign, f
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

            # Original nearest-feasible UAV association
            assign = np.where(
                has,
                np.argmin(np.where(ok, d2, np.inf), axis=0),
                -1
            )

        elif self.assignment_mode == "nearest_capacity":

            # Nearest feasible UAV with CPU-capacity-aware fallback
            assign = self._nearest_capacity_assignment(
                ok=ok,
                d2=d2,
                rate=rate
            )

        elif self.assignment_mode == "priority_capacity":

            assign = self._priority_capacity_assignment(ok, rate)


        elif self.assignment_mode == "priority_capacity2":

            assign = self._priority_capacity_assignment2(ok, rate)


        elif self.assignment_mode == "deadline_priority":

            assign, f = self._deadline_priority_admission(

                ok=ok,

                d2=d2,

                rate=rate

            )


        else:

            raise ValueError(

                f"Unknown assignment mode: {self.assignment_mode}"

            )
        # if self.assignment_mode == "nearest":
        #
        #     # Original assignment mechanism: Hybrid-GA-PSO
        #     assign = np.where(
        #         has,
        #         np.argmin(np.where(ok, d2, np.inf), axis=0),
        #         -1
        #     )
        #
        # elif self.assignment_mode == "priority_capacity":
        #
        #     # New assignment mechanism:
        #     assign = self._priority_capacity_assignment(ok, rate)
        # elif self.assignment_mode == "priority_capacity2":
        #
        #     # New assignment mechanism:
        #     assign = self._priority_capacity_assignment2(ok, rate)
        #
        # else:
        #     raise ValueError("Unknown assignment mode")

        # --------------------------------------------------
        # 1. CPU allocation
        # --------------------------------------------------
        # f = self._allocate(assign)
        if self.assignment_mode != "deadline_priority":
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




def pccahi_centers(sc: Scenario, cfg: Config, rng: np.random.Generator) -> np.ndarray:
    """Priority-, coverage-, and workload-aware heuristic UAV center construction."""
    points = sc.g
    workload = sc.C / max(float(np.max(sc.C)), 1e-12)
    demand = np.asarray(sc.alpha, dtype=float) * (0.5 + 0.5 * workload)
    n, m = cfg.n_uav, len(points)
    centers = []
    uncovered = np.ones(m, dtype=bool)

    # Greedily place seeds to cover high-demand users within the UAV radius.
    for _ in range(n):
        scores = np.zeros(m)
        for q in range(m):
            dist = np.linalg.norm(points - points[q], axis=1)
            scores[q] = demand[uncovered & (dist <= cfg.r_cov)].sum()
        best = np.flatnonzero(scores >= 0.95 * scores.max()) if scores.max() > 0 else np.arange(m)
        q = int(rng.choice(best))
        centers.append(points[q].copy())
        dist = np.linalg.norm(points - points[q], axis=1)
        uncovered &= dist > cfg.r_cov

    centers = np.asarray(centers, dtype=float)
    # Refine centers using priority x workload weights (capacity-demand proxy).
    for _ in range(cfg.kmeans_iters):
        dist2 = ((points[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
        labels = np.argmin(dist2, axis=1)
        new_centers = centers.copy()
        for u in range(n):
            mask = labels == u
            if mask.any():
                new_centers[u] = np.average(points[mask], axis=0, weights=demand[mask])
            else:
                new_centers[u] = points[int(np.argmax(demand))]
        if np.allclose(new_centers, centers):
            break
        centers = new_centers
    return np.clip(centers, 0.0, cfg.area)


def initialize_population(ev: Evaluator, cfg: Config,
                         rng: np.random.Generator,
                         init_mode: str = "random") -> np.ndarray:
    """Common initialization interface used by Hybrid GA-PSO and CCO."""
    P, D, A = cfg.pop, cfg.dim, cfg.area
    z = rng.uniform(0.0, A, size=(P, D))
    if init_mode == "random":
        return z
    if init_mode == "priority_kmeans":
        centers = weighted_kmeans(ev.sc.g, ev.sc.alpha, cfg.n_uav, rng, cfg.kmeans_iters)
    elif init_mode == "pccahi":
        centers = pccahi_centers(ev.sc, cfg, rng)
    else:
        raise ValueError(f"Unknown initialization mode: {init_mode}")
    base = centers.reshape(-1)
    n_seed = int(round(cfg.seed_fraction * P))
    for p in range(n_seed):
        z[p] = np.clip(base + rng.normal(0.0, cfg.seed_noise_frac * A, D), 0.0, A)
    return z

class HybridGAPSO:
    """Algorithm 2: priority-weighted clustering seed + PSO phase (Eqs. (17)-(18)) +
    GA phase (better half kept, worse half regenerated) + local search around the global best."""

    def __init__(self, ev: Evaluator, cfg: Config, rng: np.random.Generator,
                 init_mode: str = "priority_kmeans"):
        self.ev, self.cfg, self.rng, self.init_mode = ev, cfg, rng, init_mode

    def run(self):
        cfg, rng, ev = self.cfg, self.rng, self.ev
        A, P, D = cfg.area, cfg.pop, cfg.dim
        vmax = cfg.vmax
        # ---- line 1-2: centroids and initial population ----
        z = initialize_population(ev, cfg, rng, self.init_mode)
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





class cco:

    def __init__(self, ev, cfg, rng, gens=None, init_mode: str = "pccahi"):
        # def __init__(self, ev, cfg, rng, gens=None, init_mode: str = "priority_kmeans"):
        # self.init_mode = "pccahi"
        self.ev = ev
        self.cfg = cfg
        self.rng = rng
        self.gens = cfg.gens if gens is None else gens
        self.init_mode = init_mode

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
        x = initialize_population(ev, cfg, rng, self.init_mode)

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



# class EnhancedCCO:
#     """Enhanced CCO with two additional mechanisms.
#
#     Exploration : stagnation-triggered diversity-controlled opposition-based
#                   learning (ST-DC-OBL).
#     Exploitation: adaptive elite-guided arithmetic crossover (AEGC).
#
#     The existing PCCAHI initialization and the original CCO update equations
#     are retained.  The original ``cco`` class is not modified.
#
#     Evaluation-budget control:
#         - Initial population: P evaluations.
#         - Each generation: exactly P evaluations.
#         - One evaluation is reserved for AEGC every generation.
#         - When ST-DC-OBL is triggered, one additional evaluation is reserved
#           for OBL and the number of original CCO proposals is reduced by one.
#       Thus the total is P + G*P, matching the original CCO budget.
#
#     Note: this implementation's chromosome is the existing 2*N vector of UAV
#     coordinates (x1,y1,...,xN,yN); it does not contain M task-order keys.
#     """
#
#     def __init__(self, ev, cfg, rng, gens=None, init_mode: str = "pccahi"):
#         self.ev = ev
#         self.cfg = cfg
#         self.rng = rng
#         self.gens = cfg.gens if gens is None else gens
#         self.init_mode = init_mode
#
#         # Enhancement parameters (can be tuned in ablation/sensitivity tests).
#         self.stagnation_limit = max(5, int(np.ceil(0.10 * self.gens)))
#         self.obl_diversity_threshold = 0.05  # normalized Euclidean distance
#         self.obl_accept_tolerance = 0.03     # at most 3% worse if sufficiently diverse
#         self.elite_fraction = 0.20           # crossover parents from top 20%
#
#     @staticmethod
#     def per_gen(P, cfg):
#         # Exactly P objective evaluations per generation, as in original CCO.
#         return P
#
#     def _fitness(self, candidate):
#         value = float(self.ev.fitness(candidate))
#         return value if np.isfinite(value) else float("inf")
#
#     def _adaptive_elite_crossover(self, x, fitness, iteration, G):
#         """Create one UAV-deployment offspring from two elite parents.
#
#         Each UAV's (x,y) coordinate pair receives its own arithmetic mixing
#         coefficient. The mixing interval narrows over time, shifting from
#         broader recombination to local refinement around elite solutions.
#         """
#         P = x.shape[0]
#         n_elite = max(2, int(np.ceil(self.elite_fraction * P)))
#         n_elite = min(n_elite, P)
#         elite_ids = np.argsort(fitness)[:n_elite]
#         p1_id, p2_id = self.rng.choice(elite_ids, size=2, replace=False)
#
#         n_uav = self.cfg.n_uav
#         parent1 = x[p1_id].reshape(n_uav, 2)
#         parent2 = x[p2_id].reshape(n_uav, 2)
#
#         progress = (iteration - 1) / max(G - 1, 1)
#         half_width = 0.30 * (1.0 - progress) + 0.05
#         lam = self.rng.uniform(0.5 - half_width, 0.5 + half_width,
#                                size=(n_uav, 1))
#         child = lam * parent1 + (1.0 - lam) * parent2
#         child = np.clip(child.reshape(-1), 0.0, self.cfg.area)
#         return child
#
#     def _opposition_candidate(self, x, target_idx):
#         """Return the bounded opposite of a selected population member."""
#         A = self.cfg.area
#         return np.clip(A - x[target_idx], 0.0, A)
#
#     def _is_diverse(self, candidate, population, exclude_idx):
#         """Check whether candidate is sufficiently far from current members."""
#         others = np.delete(population, exclude_idx, axis=0)
#         if len(others) == 0:
#             return True
#         distances = np.linalg.norm(others - candidate[None, :], axis=1)
#         normalized_min_distance = float(np.min(distances)) / (
#             self.cfg.area * np.sqrt(candidate.size) + 1e-12
#         )
#         return normalized_min_distance >= self.obl_diversity_threshold
#
#     def run(self):
#         cfg, rng, ev = self.cfg, self.rng, self.ev
#         A, P, D, G = cfg.area, cfg.pop, cfg.dim, self.gens
#         if P < 3:
#             raise ValueError("EnhancedCCO requires population size >= 3.")
#
#         # ---------------------------------------------------------
#         # Existing initialization: intentionally unchanged (PCCAHI).
#         # ---------------------------------------------------------
#         x = initialize_population(ev, cfg, rng, self.init_mode)
#         fit = _eval_all(ev, x)
#         fit[~np.isfinite(fit)] = float("inf")
#
#         order = np.argsort(fit)
#         x, fitness = x[order].copy(), fit[order].copy()
#         gbest = x[0].copy()
#         gfit = float(fitness[0])
#         hist = [gfit]
#
#         K = 0.5
#         kp = max(1, P // 2)
#         KP = rng.choice(P, size=kp, replace=False)
#         stagnation = 0
#
#         for iteration in range(1, G + 1):
#             previous_best = gfit
#             trigger_obl = stagnation >= self.stagnation_limit
#
#             # Reserve exactly one evaluation for crossover every generation,
#             # and one more when the stagnation-triggered OBL is activated.
#             n_cco = P - 1 - int(trigger_obl)
#             crossover_idx = P - 1 if not trigger_obl else P - 2
#             obl_idx = P - 1
#
#             # ---------------- Original CCO PCA transformation ----------------
#             x_mean = np.mean(x, axis=0)
#             x_centered = x - x_mean
#             C = np.cov(x_centered[P // 2:, :], rowvar=False)
#             C = np.atleast_2d(C)
#             C = np.nan_to_num(C)
#             _, V = np.linalg.eigh(C)
#             x_pca = x @ V
#
#             a1 = 1
#             a2 = 1
#
#             # ---------------- Original CCO search operations -----------------
#             for j in range(n_cco):
#                 alpha = ((np.cos(iteration * np.pi / G) + 1.0) / 3.0) + 0.2
#                 U = rng.random(D) > alpha
#                 r = float(rng.random())
#                 r1 = alpha
#
#                 idx1 = rng.integers(0, j + 1)
#                 idx2 = rng.integers(0, P)
#                 idx3 = rng.integers(0, j + 1)
#                 idx4 = rng.integers(0, P)
#                 idx5 = rng.integers(0, j + 1)
#                 idx6 = rng.integers(0, P)
#
#                 if j in KP:
#                     new_x_pca = (
#                         U * x_pca[idx1]
#                         + (~U) * (
#                             x_pca[j] * r1
#                             + x_pca[idx3] * (1.0 - r1)
#                             + r * (x_pca[idx4] - x_pca[idx5]
#                                    + (1.0 - r) * (x_pca[idx6] - x_pca[idx2]))
#                         )
#                     )
#                     new_x = new_x_pca @ V.T
#                 else:
#                     new_x = (
#                         U * x[idx1]
#                         + (~U) * (
#                             x[j] * r1
#                             + x[idx3] * (1.0 - r1)
#                             + r * (x[idx4] - x[idx5]
#                                    + (1.0 - r) * (x[idx6] - x[idx2]))
#                         )
#                     )
#
#                 invalid = (new_x < 0.0) | (new_x > A)
#                 if np.any(invalid):
#                     new_x[invalid] = rng.uniform(0.0, A, size=int(np.sum(invalid)))
#
#                 new_fitness = self._fitness(new_x)
#                 if new_fitness < fitness[j]:
#                     x[j] = new_x
#                     fitness[j] = new_fitness
#                     if j in KP:
#                         a1 += 1
#                     else:
#                         a2 += 1
#                     if new_fitness < gfit:
#                         gfit = new_fitness
#                         gbest = new_x.copy()
#
#             # ---------------- Exploitation: AEGC -----------------------------
#             crossover_child = self._adaptive_elite_crossover(
#                 x, fitness, iteration, G
#             )
#             crossover_fitness = self._fitness(crossover_child)
#             if crossover_fitness < fitness[crossover_idx]:
#                 x[crossover_idx] = crossover_child
#                 fitness[crossover_idx] = crossover_fitness
#                 if crossover_fitness < gfit:
#                     gfit = crossover_fitness
#                     gbest = crossover_child.copy()
#
#             # -------- Exploration: stagnation-triggered DC-OBL ---------------
#             if trigger_obl:
#                 opposite = self._opposition_candidate(x, obl_idx)
#                 opposite_fitness = self._fitness(opposite)
#                 worst_fitness = float(fitness[obl_idx])
#                 diverse = self._is_diverse(opposite, x, obl_idx)
#                 tolerance = self.obl_accept_tolerance * max(
#                     abs(worst_fitness), 1e-12
#                 )
#                 # Accept if it improves the worst member, or if it is both
#                 # sufficiently diverse and within a small fitness tolerance.
#                 if (opposite_fitness < worst_fitness or
#                         (diverse and opposite_fitness <= worst_fitness + tolerance)):
#                     x[obl_idx] = opposite
#                     fitness[obl_idx] = opposite_fitness
#                     if opposite_fitness < gfit:
#                         gfit = opposite_fitness
#                         gbest = opposite.copy()
#                 # Avoid triggering OBL on every consecutive generation.
#                 stagnation = 0
#
#             # ---------------- Original adaptive PCA group update -------------
#             denom = (a1 / K) + (a2 / (1.0 - K))
#             if denom > 0.0:
#                 K = (a1 / K) / denom
#             K = float(np.clip(K, 0.3, 0.7))
#             kp = int(round(K * P))
#             kp = max(1, min(P, kp))
#             KP = rng.choice(P, size=kp, replace=False)
#
#             # Sort and update global best.
#             order = np.argsort(fitness)
#             x, fitness = x[order].copy(), fitness[order].copy()
#             if fitness[0] < gfit:
#                 gfit = float(fitness[0])
#                 gbest = x[0].copy()
#
#             # Detect stagnation using the global-best objective value.
#             improvement_tol = 1e-12 * max(1.0, abs(previous_best))
#             if previous_best - gfit > improvement_tol:
#                 stagnation = 0
#             elif not trigger_obl:
#                 stagnation += 1
#
#             hist.append(gfit)
#
#         return gbest, gfit, np.asarray(hist, dtype=float)
#
#

#
# class EnhancedCCO:
#     """
#     Enhanced CCO with two additional mechanisms.
#
#     Exploration:
#         Stagnation-triggered diversity-controlled opposition-based
#         learning (ST-DC-OBL).
#
#     Exploitation:
#         Adaptive Elite-Guided BLX-alpha Crossover (AE-BLX).
#
#     The existing PCCAHI initialization and original CCO update
#     equations are retained. The original ``cco`` class is not modified.
#
#     Evaluation-budget control:
#         - Initial population: P evaluations.
#         - Each generation: exactly P evaluations.
#         - One evaluation is reserved for AE-BLX every generation.
#         - When ST-DC-OBL is triggered, one additional evaluation
#           is reserved for OBL.
#         - The number of original CCO proposals is reduced accordingly.
#
#     Total evaluations:
#         P + G*P.
#
#     Chromosome:
#         2*N continuous UAV coordinates:
#         (x1,y1,...,xN,yN).
#
#     This implementation does not contain M task-order keys.
#     """
#
#     def __init__(self, ev, cfg, rng, gens=None,
#                  init_mode: str = "pccahi"):
#
#         self.ev = ev
#         self.cfg = cfg
#         self.rng = rng
#         self.gens = cfg.gens if gens is None else gens
#         self.init_mode = init_mode
#
#         # ---------------------------------------------------------
#         # ST-DC-OBL parameters
#         # ---------------------------------------------------------
#         self.stagnation_limit = max(
#             5, int(np.ceil(0.10 * self.gens))
#         )
#
#         self.obl_diversity_threshold = 0.05
#         self.obl_accept_tolerance = 0.03
#
#         # ---------------------------------------------------------
#         # AE-BLX crossover parameters
#         # ---------------------------------------------------------
#         self.elite_fraction = 0.20
#
#         self.blx_alpha_max = 0.50
#         self.blx_alpha_min = 0.05
#
#     @staticmethod
#     def per_gen(P, cfg):
#         """
#         Exactly P objective evaluations per generation,
#         matching the original CCO evaluation budget.
#         """
#         return P
#
#     def _fitness(self, candidate):
#         """
#         Evaluate one candidate and handle invalid fitness values.
#         """
#         value = float(self.ev.fitness(candidate))
#
#         return value if np.isfinite(value) else float("inf")
#
#     # =============================================================
#     # EXPLOITATION: ADAPTIVE ELITE-GUIDED BLX-ALPHA CROSSOVER
#     # =============================================================
#
#     def _adaptive_elite_blx_crossover(
#             self, x, fitness, iteration, G):
#
#         """
#         Adaptive Elite-Guided BLX-alpha Crossover (AE-BLX).
#
#         Two parents are selected from the elite population.
#
#         For each chromosome coordinate, the offspring is sampled
#         from an expanded interval defined by the two parent values.
#
#         The BLX-alpha expansion parameter decreases over generations:
#
#             - Larger alpha: broader recombination.
#             - Smaller alpha: more concentrated exploitation.
#
#         The chromosome contains only UAV position coordinates.
#         """
#
#         P, D = x.shape
#
#         # ---------------------------------------------------------
#         # 1. Select two parents from the elite population
#         # ---------------------------------------------------------
#         n_elite = max(
#             2,
#             int(np.ceil(self.elite_fraction * P))
#         )
#
#         n_elite = min(n_elite, P)
#
#         elite_ids = np.argsort(fitness)[:n_elite]
#
#         p1_id, p2_id = self.rng.choice(
#             elite_ids,
#             size=2,
#             replace=False
#         )
#
#         parent1 = x[p1_id].copy()
#         parent2 = x[p2_id].copy()
#
#         # ---------------------------------------------------------
#         # 2. Adapt BLX-alpha according to iteration progress
#         # ---------------------------------------------------------
#         progress = (iteration - 1) / max(G - 1, 1)
#
#         alpha = (
#             self.blx_alpha_max
#             - (self.blx_alpha_max - self.blx_alpha_min)
#             * progress
#         )
#
#         # ---------------------------------------------------------
#         # 3. Calculate the parental interval
#         # ---------------------------------------------------------
#         lower = np.minimum(parent1, parent2)
#         upper = np.maximum(parent1, parent2)
#
#         interval = upper - lower
#
#         # ---------------------------------------------------------
#         # 4. Expand the parental interval using BLX-alpha
#         # ---------------------------------------------------------
#         expanded_lower = lower - alpha * interval
#         expanded_upper = upper + alpha * interval
#
#         # ---------------------------------------------------------
#         # 5. Generate one offspring
#         # ---------------------------------------------------------
#         child = self.rng.uniform(
#             expanded_lower,
#             expanded_upper,
#             size=D
#         )
#
#         # ---------------------------------------------------------
#         # 6. Enforce UAV deployment boundaries
#         # ---------------------------------------------------------
#         child = np.clip(
#             child,
#             0.0,
#             self.cfg.area
#         )
#
#         return child
#
#     # =============================================================
#     # EXPLORATION: STAGNATION-TRIGGERED OPPOSITION-BASED LEARNING
#     # =============================================================
#
#     def _opposition_candidate(self, x, target_idx):
#
#         """
#         Generate the bounded opposite solution of a selected
#         population member.
#         """
#
#         A = self.cfg.area
#
#         opposite = A - x[target_idx]
#
#         return np.clip(
#             opposite,
#             0.0,
#             A
#         )
#
#     def _is_diverse(self, candidate, population, exclude_idx):
#
#         """
#         Check whether an OBL candidate is sufficiently distant
#         from the other population members.
#
#         Distance is normalized by the maximum possible Euclidean
#         distance in the bounded search space.
#         """
#
#         others = np.delete(
#             population,
#             exclude_idx,
#             axis=0
#         )
#
#         if len(others) == 0:
#             return True
#
#         distances = np.linalg.norm(
#             others - candidate[None, :],
#             axis=1
#         )
#
#         normalized_min_distance = (
#             float(np.min(distances))
#             / (
#                 self.cfg.area
#                 * np.sqrt(candidate.size)
#                 + 1e-12
#             )
#         )
#
#         return (
#             normalized_min_distance
#             >= self.obl_diversity_threshold
#         )
#
#     # =============================================================
#     # MAIN OPTIMIZATION
#     # =============================================================
#
#     def run(self):
#
#         cfg, rng, ev = self.cfg, self.rng, self.ev
#
#         A = cfg.area
#         P = cfg.pop
#         D = cfg.dim
#         G = self.gens
#
#         if P < 3:
#             raise ValueError(
#                 "EnhancedCCO requires population size >= 3."
#             )
#
#         # ---------------------------------------------------------
#         # 1. INITIALIZATION: EXISTING PCCAHI
#         # ---------------------------------------------------------
#
#         x = initialize_population(
#             ev,
#             cfg,
#             rng,
#             self.init_mode
#         )
#
#         fit = _eval_all(ev, x)
#
#         fit[~np.isfinite(fit)] = float("inf")
#
#         order = np.argsort(fit)
#
#         x = x[order].copy()
#         fitness = fit[order].copy()
#
#         gbest = x[0].copy()
#         gfit = float(fitness[0])
#
#         hist = [gfit]
#
#         # ---------------------------------------------------------
#         # 2. INITIAL CCO GROUP PARAMETERS
#         # ---------------------------------------------------------
#
#         K = 0.5
#
#         kp = max(1, P // 2)
#
#         KP = rng.choice(
#             P,
#             size=kp,
#             replace=False
#         )
#
#         stagnation = 0
#
#         # =========================================================
#         # GENERATION LOOP
#         # =========================================================
#
#         for iteration in range(1, G + 1):
#
#             previous_best = gfit
#
#             # -----------------------------------------------------
#             # Check whether OBL should be activated
#             # -----------------------------------------------------
#
#             trigger_obl = (
#                 stagnation >= self.stagnation_limit
#             )
#
#             # -----------------------------------------------------
#             # Reserve evaluation slots
#             # -----------------------------------------------------
#
#             # One evaluation is reserved for crossover.
#             # An additional evaluation is reserved for OBL
#             # whenever stagnation triggers it.
#
#             n_cco = P - 1 - int(trigger_obl)
#
#             crossover_idx = (
#                 P - 1 if not trigger_obl else P - 2
#             )
#
#             # =====================================================
#             # 3. ORIGINAL CCO PCA TRANSFORMATION
#             # =====================================================
#
#             x_mean = np.mean(x, axis=0)
#
#             x_centered = x - x_mean
#
#             C = np.cov(
#                 x_centered[P // 2:, :],
#                 rowvar=False
#             )
#
#             C = np.atleast_2d(C)
#
#             C = np.nan_to_num(C)
#
#             _, V = np.linalg.eigh(C)
#
#             x_pca = x @ V
#
#             a1 = 1
#             a2 = 1
#
#             # =====================================================
#             # 4. ORIGINAL CCO SEARCH OPERATIONS
#             # =====================================================
#
#             for j in range(n_cco):
#
#                 alpha = (
#                     (np.cos(iteration * np.pi / G) + 1.0)
#                     / 3.0
#                 ) + 0.2
#
#                 U = rng.random(D) > alpha
#
#                 r = float(rng.random())
#
#                 r1 = alpha
#
#                 idx1 = rng.integers(0, j + 1)
#                 idx2 = rng.integers(0, P)
#
#                 idx3 = rng.integers(0, j + 1)
#                 idx4 = rng.integers(0, P)
#
#                 idx5 = rng.integers(0, j + 1)
#                 idx6 = rng.integers(0, P)
#
#                 # -------------------------------------------------
#                 # PCA-based group update
#                 # -------------------------------------------------
#
#                 if j in KP:
#
#                     new_x_pca = (
#                         U * x_pca[idx1]
#                         +
#                         (~U) * (
#                             x_pca[j] * r1
#                             + x_pca[idx3] * (1.0 - r1)
#                             + r * (
#                                 x_pca[idx4] - x_pca[idx5]
#                                 + (1.0 - r)
#                                 * (
#                                     x_pca[idx6] - x_pca[idx2]
#                                 )
#                             )
#                         )
#                     )
#
#                     new_x = new_x_pca @ V.T
#
#                 else:
#
#                     new_x = (
#                         U * x[idx1]
#                         +
#                         (~U) * (
#                             x[j] * r1
#                             + x[idx3] * (1.0 - r1)
#                             + r * (
#                                 x[idx4] - x[idx5]
#                                 + (1.0 - r)
#                                 * (
#                                     x[idx6] - x[idx2]
#                                 )
#                             )
#                         )
#                     )
#
#                 # -------------------------------------------------
#                 # Boundary handling
#                 # -------------------------------------------------
#
#                 invalid = (
#                     (new_x < 0.0)
#                     | (new_x > A)
#                 )
#
#                 if np.any(invalid):
#
#                     new_x[invalid] = rng.uniform(
#                         0.0,
#                         A,
#                         size=int(np.sum(invalid))
#                     )
#
#                 # -------------------------------------------------
#                 # Fitness evaluation
#                 # -------------------------------------------------
#
#                 new_fitness = self._fitness(new_x)
#
#                 # -------------------------------------------------
#                 # Greedy selection
#                 # -------------------------------------------------
#
#                 if new_fitness < fitness[j]:
#
#                     x[j] = new_x
#
#                     fitness[j] = new_fitness
#
#                     if j in KP:
#                         a1 += 1
#                     else:
#                         a2 += 1
#
#                     if new_fitness < gfit:
#
#                         gfit = new_fitness
#
#                         gbest = new_x.copy()
#
#             # =====================================================
#             # 5. EXPLOITATION: AE-BLX CROSSOVER
#             # =====================================================
#
#             crossover_child = (
#                 self._adaptive_elite_blx_crossover(
#                     x,
#                     fitness,
#                     iteration,
#                     G
#                 )
#             )
#
#             crossover_fitness = self._fitness(
#                 crossover_child
#             )
#
#             # Replace the reserved population member only
#             # when the offspring improves its fitness.
#
#             if crossover_fitness < fitness[crossover_idx]:
#
#                 x[crossover_idx] = crossover_child
#
#                 fitness[crossover_idx] = crossover_fitness
#
#                 if crossover_fitness < gfit:
#
#                     gfit = crossover_fitness
#
#                     gbest = crossover_child.copy()
#
#             # =====================================================
#             # 6. EXPLORATION: ST-DC-OBL
#             # =====================================================
#
#             if trigger_obl:
#
#                 # Select the actual worst member, excluding
#                 # the individual reserved for crossover.
#                 #
#                 # This ensures that crossover and OBL use
#                 # two distinct reserved population members.
#
#                 eligible_indices = np.arange(P)
#
#                 eligible_indices = eligible_indices[
#                     eligible_indices != crossover_idx
#                 ]
#
#                 obl_idx = int(
#                     eligible_indices[
#                         np.argmax(fitness[eligible_indices])
#                     ]
#                 )
#
#                 # -------------------------------------------------
#                 # Generate opposite solution
#                 # -------------------------------------------------
#
#                 opposite = self._opposition_candidate(
#                     x,
#                     obl_idx
#                 )
#
#                 opposite_fitness = self._fitness(
#                     opposite
#                 )
#
#                 worst_fitness = float(
#                     fitness[obl_idx]
#                 )
#
#                 # -------------------------------------------------
#                 # Diversity assessment
#                 # -------------------------------------------------
#
#                 diverse = self._is_diverse(
#                     opposite,
#                     x,
#                     obl_idx
#                 )
#
#                 tolerance = (
#                     self.obl_accept_tolerance
#                     * max(abs(worst_fitness), 1e-12)
#                 )
#
#                 # -------------------------------------------------
#                 # OBL acceptance condition
#                 # -------------------------------------------------
#
#                 accept_opposite = (
#                     opposite_fitness < worst_fitness
#                     or (
#                         diverse
#                         and opposite_fitness
#                         <= worst_fitness + tolerance
#                     )
#                 )
#
#                 if accept_opposite:
#
#                     x[obl_idx] = opposite
#
#                     fitness[obl_idx] = opposite_fitness
#
#                     if opposite_fitness < gfit:
#
#                         gfit = opposite_fitness
#
#                         gbest = opposite.copy()
#
#                 # Reset stagnation after OBL activation.
#                 stagnation = 0
#
#             # =====================================================
#             # 7. ORIGINAL ADAPTIVE PCA GROUP UPDATE
#             # =====================================================
#
#             denom = (
#                 (a1 / K)
#                 + (a2 / (1.0 - K))
#             )
#
#             if denom > 0.0:
#
#                 K = (a1 / K) / denom
#
#             K = float(
#                 np.clip(K, 0.3, 0.7)
#             )
#
#             kp = int(round(K * P))
#
#             kp = max(
#                 1,
#                 min(P, kp)
#             )
#
#             KP = rng.choice(
#                 P,
#                 size=kp,
#                 replace=False
#             )
#
#             # =====================================================
#             # 8. SORT POPULATION AND UPDATE GLOBAL BEST
#             # =====================================================
#
#             order = np.argsort(fitness)
#
#             x = x[order].copy()
#
#             fitness = fitness[order].copy()
#
#             if fitness[0] < gfit:
#
#                 gfit = float(fitness[0])
#
#                 gbest = x[0].copy()
#
#             # =====================================================
#             # 9. STAGNATION DETECTION
#             # =====================================================
#
#             improvement_tol = (
#                 1e-12 * max(1.0, abs(previous_best))
#             )
#
#             if previous_best - gfit > improvement_tol:
#
#                 stagnation = 0
#
#             elif not trigger_obl:
#
#                 stagnation += 1
#
#             # -----------------------------------------------------
#             # Store best-so-far convergence history
#             # -----------------------------------------------------
#
#             hist.append(gfit)
#
#         # =========================================================
#         # 10. RETURN OPTIMIZATION RESULTS
#         # =========================================================
#
#         return (
#             gbest,
#             gfit,
#             np.asarray(hist, dtype=float)
#         )

# class EnhancedCCO:
#     """
#     Enhanced CCO with two additional mechanisms.
#
#     Exploration:
#         Stagnation-triggered diversity-controlled opposition-based
#         learning (ST-DC-OBL).
#
#     Exploitation:
#         Adaptive Elite-Guided BLX-alpha Crossover (AE-BLX).
#
#     The existing PCCAHI initialization and original CCO update
#     equations are retained. The original ``cco`` class is not modified.
#
#     Evaluation behaviour:
#         - Initial population: P evaluations.
#         - Each generation: P original CCO proposals.
#         - Each generation: one additional AE-BLX evaluation.
#         - Each OBL activation: one additional evaluation.
#
#     No internal equal-evaluation restriction is applied.
#     The main experiment controls equal-evaluation mode.
#
#     Chromosome:
#         2*N continuous UAV coordinates:
#         (x1,y1,...,xN,yN).
#
#     This implementation does not contain M task-order keys.
#     """
#
#     def __init__(self, ev, cfg, rng, gens=None,
#                  init_mode: str = "pccahi"):
#
#         self.ev = ev
#         self.cfg = cfg
#         self.rng = rng
#         self.gens = cfg.gens if gens is None else gens
#         self.init_mode = init_mode
#
#         # ---------------------------------------------------------
#         # ST-DC-OBL parameters
#         # ---------------------------------------------------------
#         self.stagnation_limit = max(
#             5, int(np.ceil(0.10 * self.gens))
#         )
#
#         self.obl_diversity_threshold = 0.05
#         self.obl_accept_tolerance = 0.03
#
#         # ---------------------------------------------------------
#         # AE-BLX crossover parameters
#         # ---------------------------------------------------------
#         self.elite_fraction = 0.20
#
#         self.blx_alpha_max = 0.50
#         self.blx_alpha_min = 0.05
#
#     def _fitness(self, candidate):
#         """
#         Evaluate one candidate.
#         Invalid fitness values are converted to infinity.
#         """
#         value = float(self.ev.fitness(candidate))
#
#         return value if np.isfinite(value) else float("inf")
#
#     # =============================================================
#     # EXPLOITATION: ADAPTIVE ELITE-GUIDED BLX-ALPHA CROSSOVER
#     # =============================================================
#
#     def _adaptive_elite_blx_crossover(
#             self, x, fitness, iteration, G):
#
#         """
#         Adaptive Elite-Guided BLX-alpha Crossover (AE-BLX).
#
#         Select two parents from the elite population.
#
#         Generate offspring by sampling each coordinate from
#         an expanded interval defined by the two parent values.
#
#         The expansion parameter decreases over generations,
#         shifting from broader recombination to more concentrated
#         exploitation.
#         """
#
#         P, D = x.shape
#
#         # ---------------------------------------------------------
#         # 1. Select two elite parents
#         # ---------------------------------------------------------
#         n_elite = max(
#             2,
#             int(np.ceil(self.elite_fraction * P))
#         )
#
#         n_elite = min(n_elite, P)
#
#         elite_ids = np.argsort(fitness)[:n_elite]
#
#         p1_id, p2_id = self.rng.choice(
#             elite_ids,
#             size=2,
#             replace=False
#         )
#
#         parent1 = x[p1_id].copy()
#         parent2 = x[p2_id].copy()
#
#         # ---------------------------------------------------------
#         # 2. Adaptive BLX-alpha parameter
#         # ---------------------------------------------------------
#         progress = (iteration - 1) / max(G - 1, 1)
#
#         alpha = (
#             self.blx_alpha_max
#             - (self.blx_alpha_max - self.blx_alpha_min)
#             * progress
#         )
#
#         # ---------------------------------------------------------
#         # 3. Calculate parental coordinate intervals
#         # ---------------------------------------------------------
#         lower = np.minimum(parent1, parent2)
#         upper = np.maximum(parent1, parent2)
#
#         interval = upper - lower
#
#         # ---------------------------------------------------------
#         # 4. Expand the intervals using BLX-alpha
#         # ---------------------------------------------------------
#         expanded_lower = lower - alpha * interval
#         expanded_upper = upper + alpha * interval
#
#         # ---------------------------------------------------------
#         # 5. Generate offspring
#         # ---------------------------------------------------------
#         child = self.rng.uniform(
#             expanded_lower,
#             expanded_upper,
#             size=D
#         )
#
#         # ---------------------------------------------------------
#         # 6. Boundary handling
#         # ---------------------------------------------------------
#         child = np.clip(
#             child,
#             0.0,
#             self.cfg.area
#         )
#
#         return child
#
#     # =============================================================
#     # EXPLORATION: STAGNATION-TRIGGERED OPPOSITION-BASED LEARNING
#     # =============================================================
#
#     def _opposition_candidate(self, x, target_idx):
#
#         """
#         Generate the bounded opposite solution of a selected
#         population member.
#         """
#
#         A = self.cfg.area
#
#         opposite = A - x[target_idx]
#
#         return np.clip(
#             opposite,
#             0.0,
#             A
#         )
#
#     def _is_diverse(self, candidate, population, exclude_idx):
#
#         """
#         Check whether an OBL candidate is sufficiently distant
#         from the remaining population members.
#
#         Distance is normalized by the maximum possible
#         Euclidean distance in the bounded search space.
#         """
#
#         others = np.delete(
#             population,
#             exclude_idx,
#             axis=0
#         )
#
#         if len(others) == 0:
#             return True
#
#         distances = np.linalg.norm(
#             others - candidate[None, :],
#             axis=1
#         )
#
#         normalized_min_distance = (
#             float(np.min(distances))
#             / (
#                 self.cfg.area
#                 * np.sqrt(candidate.size)
#                 + 1e-12
#             )
#         )
#
#         return (
#             normalized_min_distance
#             >= self.obl_diversity_threshold
#         )
#
#     # =============================================================
#     # MAIN OPTIMIZATION
#     # =============================================================
#
#     def run(self):
#
#         cfg, rng, ev = self.cfg, self.rng, self.ev
#
#         A = cfg.area
#         P = cfg.pop
#         D = cfg.dim
#         G = self.gens
#
#         if P < 3:
#             raise ValueError(
#                 "EnhancedCCO requires population size >= 3."
#             )
#
#         # ---------------------------------------------------------
#         # 1. INITIALIZATION: EXISTING PCCAHI
#         # ---------------------------------------------------------
#
#         x = initialize_population(
#             ev,
#             cfg,
#             rng,
#             self.init_mode
#         )
#
#         fit = _eval_all(ev, x)
#
#         fit[~np.isfinite(fit)] = float("inf")
#
#         order = np.argsort(fit)
#
#         x = x[order].copy()
#         fitness = fit[order].copy()
#
#         gbest = x[0].copy()
#         gfit = float(fitness[0])
#
#         hist = [gfit]
#
#         # ---------------------------------------------------------
#         # 2. INITIAL CCO GROUP PARAMETERS
#         # ---------------------------------------------------------
#
#         K = 0.5
#
#         kp = max(1, P // 2)
#
#         KP = rng.choice(
#             P,
#             size=kp,
#             replace=False
#         )
#
#         stagnation = 0
#
#         # =========================================================
#         # GENERATION LOOP
#         # =========================================================
#
#         for iteration in range(1, G + 1):
#
#             previous_best = gfit
#
#             # -----------------------------------------------------
#             # Check whether OBL should be activated
#             # -----------------------------------------------------
#
#             trigger_obl = (
#                 stagnation >= self.stagnation_limit
#             )
#
#             # -----------------------------------------------------
#             # Original CCO performs its complete P proposals.
#             # No evaluation slots are reserved or removed.
#             # -----------------------------------------------------
#
#             n_cco = P
#
#             # =====================================================
#             # 3. ORIGINAL CCO PCA TRANSFORMATION
#             # =====================================================
#
#             x_mean = np.mean(x, axis=0)
#
#             x_centered = x - x_mean
#
#             C = np.cov(
#                 x_centered[P // 2:, :],
#                 rowvar=False
#             )
#
#             C = np.atleast_2d(C)
#
#             C = np.nan_to_num(C)
#
#             _, V = np.linalg.eigh(C)
#
#             x_pca = x @ V
#
#             a1 = 1
#             a2 = 1
#
#             # =====================================================
#             # 4. ORIGINAL CCO SEARCH OPERATIONS
#             # =====================================================
#
#             for j in range(n_cco):
#
#                 alpha = (
#                     (np.cos(iteration * np.pi / G) + 1.0)
#                     / 3.0
#                 ) + 0.2
#
#                 U = rng.random(D) > alpha
#
#                 r = float(rng.random())
#
#                 r1 = alpha
#
#                 idx1 = rng.integers(0, j + 1)
#                 idx2 = rng.integers(0, P)
#
#                 idx3 = rng.integers(0, j + 1)
#                 idx4 = rng.integers(0, P)
#
#                 idx5 = rng.integers(0, j + 1)
#                 idx6 = rng.integers(0, P)
#
#                 # -------------------------------------------------
#                 # PCA-based group update
#                 # -------------------------------------------------
#
#                 if j in KP:
#
#                     new_x_pca = (
#                         U * x_pca[idx1]
#                         +
#                         (~U) * (
#                             x_pca[j] * r1
#                             + x_pca[idx3] * (1.0 - r1)
#                             + r * (
#                                 x_pca[idx4] - x_pca[idx5]
#                                 + (1.0 - r)
#                                 * (
#                                     x_pca[idx6] - x_pca[idx2]
#                                 )
#                             )
#                         )
#                     )
#
#                     new_x = new_x_pca @ V.T
#
#                 else:
#
#                     new_x = (
#                         U * x[idx1]
#                         +
#                         (~U) * (
#                             x[j] * r1
#                             + x[idx3] * (1.0 - r1)
#                             + r * (
#                                 x[idx4] - x[idx5]
#                                 + (1.0 - r)
#                                 * (
#                                     x[idx6] - x[idx2]
#                                 )
#                             )
#                         )
#                     )
#
#                 # -------------------------------------------------
#                 # Boundary handling
#                 # -------------------------------------------------
#
#                 invalid = (
#                     (new_x < 0.0)
#                     | (new_x > A)
#                 )
#
#                 if np.any(invalid):
#
#                     new_x[invalid] = rng.uniform(
#                         0.0,
#                         A,
#                         size=int(np.sum(invalid))
#                     )
#
#                 # -------------------------------------------------
#                 # Fitness evaluation
#                 # -------------------------------------------------
#
#                 new_fitness = self._fitness(new_x)
#
#                 # -------------------------------------------------
#                 # Greedy selection
#                 # -------------------------------------------------
#
#                 if new_fitness < fitness[j]:
#
#                     x[j] = new_x
#
#                     fitness[j] = new_fitness
#
#                     if j in KP:
#                         a1 += 1
#                     else:
#                         a2 += 1
#
#                     if new_fitness < gfit:
#
#                         gfit = new_fitness
#
#                         gbest = new_x.copy()
#
#             # =====================================================
#             # 5. ADDITIONAL EXPLOITATION: AE-BLX CROSSOVER
#             # =====================================================
#
#             crossover_child = (
#                 self._adaptive_elite_blx_crossover(
#                     x,
#                     fitness,
#                     iteration,
#                     G
#                 )
#             )
#
#             # Additional fitness evaluation for crossover.
#             crossover_fitness = self._fitness(
#                 crossover_child
#             )
#
#             # Replace the current worst individual if improved.
#             crossover_idx = int(np.argmax(fitness))
#
#             if crossover_fitness < fitness[crossover_idx]:
#
#                 x[crossover_idx] = crossover_child
#
#                 fitness[crossover_idx] = crossover_fitness
#
#                 if crossover_fitness < gfit:
#
#                     gfit = crossover_fitness
#
#                     gbest = crossover_child.copy()
#
#             # =====================================================
#             # 6. ADDITIONAL EXPLORATION: ST-DC-OBL
#             # =====================================================
#
#             if trigger_obl:
#
#                 # Select the current worst population member.
#                 obl_idx = int(np.argmax(fitness))
#
#                 # Generate the opposite solution.
#                 opposite = self._opposition_candidate(
#                     x,
#                     obl_idx
#                 )
#
#                 # Additional fitness evaluation for OBL.
#                 opposite_fitness = self._fitness(
#                     opposite
#                 )
#
#                 worst_fitness = float(
#                     fitness[obl_idx]
#                 )
#
#                 # -------------------------------------------------
#                 # Diversity assessment
#                 # -------------------------------------------------
#
#                 diverse = self._is_diverse(
#                     opposite,
#                     x,
#                     obl_idx
#                 )
#
#                 tolerance = (
#                     self.obl_accept_tolerance
#                     * max(abs(worst_fitness), 1e-12)
#                 )
#
#                 # -------------------------------------------------
#                 # OBL acceptance condition
#                 # -------------------------------------------------
#
#                 accept_opposite = (
#                     opposite_fitness < worst_fitness
#                     or (
#                         diverse
#                         and opposite_fitness
#                         <= worst_fitness + tolerance
#                     )
#                 )
#
#                 if accept_opposite:
#
#                     x[obl_idx] = opposite
#
#                     fitness[obl_idx] = opposite_fitness
#
#                     if opposite_fitness < gfit:
#
#                         gfit = opposite_fitness
#
#                         gbest = opposite.copy()
#
#                 # Reset stagnation after OBL activation.
#                 stagnation = 0
#
#             # =====================================================
#             # 7. ORIGINAL ADAPTIVE PCA GROUP UPDATE
#             # =====================================================
#
#             denom = (
#                 (a1 / K)
#                 + (a2 / (1.0 - K))
#             )
#
#             if denom > 0.0:
#
#                 K = (a1 / K) / denom
#
#             K = float(
#                 np.clip(K, 0.3, 0.7)
#             )
#
#             kp = int(round(K * P))
#
#             kp = max(
#                 1,
#                 min(P, kp)
#             )
#
#             KP = rng.choice(
#                 P,
#                 size=kp,
#                 replace=False
#             )
#
#             # =====================================================
#             # 8. SORT POPULATION AND UPDATE GLOBAL BEST
#             # =====================================================
#
#             order = np.argsort(fitness)
#
#             x = x[order].copy()
#
#             fitness = fitness[order].copy()
#
#             if fitness[0] < gfit:
#
#                 gfit = float(fitness[0])
#
#                 gbest = x[0].copy()
#
#             # =====================================================
#             # 9. STAGNATION DETECTION
#             # =====================================================
#
#             improvement_tol = (
#                 1e-12 * max(1.0, abs(previous_best))
#             )
#
#             if previous_best - gfit > improvement_tol:
#
#                 stagnation = 0
#
#             elif not trigger_obl:
#
#                 stagnation += 1
#
#             # Store best-so-far fitness.
#             hist.append(gfit)
#
#         # =========================================================
#         # 10. RETURN OPTIMIZATION RESULTS
#         # =========================================================
#
#         return (
#             gbest,
#             gfit,
#             np.asarray(hist, dtype=float)
#         )

class EnhancedCCO:
    """
    Enhanced CCO with two additional mechanisms.

    Exploration:
        Stagnation-triggered diversity-controlled opposition-based
        learning (ST-DC-OBL).

    Exploitation:
        Worst-individual improvement using adaptive elite-guided
        BLX-alpha crossover (AE-BLX).

    Existing PCCAHI initialization and original CCO update
    equations are retained. The original CCO class is not modified.

    Evaluation behaviour:
        - Initial population: P evaluations.
        - Each generation: P original CCO proposals.
        - Each generation: ceil(0.20 * P) additional crossover evaluations.
        - Each OBL activation: ceil(0.10 * P) additional evaluations.

    No internal equal-evaluation restriction is applied.
    The main experiment controls equal-evaluation mode.

    Chromosome:
        2*N continuous UAV coordinates:
        (x1, y1, ..., xN, yN).

    This implementation does not contain M task-order keys.
    """

    def __init__(
        self,
        ev,
        cfg,
        rng,
        gens=None,
        init_mode: str = "pccahi"
    ):

        self.ev = ev
        self.cfg = cfg
        self.rng = rng

        self.gens = cfg.gens if gens is None else gens
        self.init_mode = init_mode

        # ---------------------------------------------------------
        # ST-DC-OBL parameters
        # ---------------------------------------------------------

        self.stagnation_limit = max(
            5,
            int(np.ceil(0.10 * self.gens))
        )

        self.obl_fraction = 0.10
        self.obl_diversity_threshold = 0.05
        self.obl_accept_tolerance = 0.03

        # ---------------------------------------------------------
        # AE-BLX crossover parameters
        # ---------------------------------------------------------

        self.crossover_fraction = 0.20
        self.elite_fraction = 0.20

        self.blx_alpha_max = 0.50
        self.blx_alpha_min = 0.05

    # =============================================================
    # FITNESS EVALUATION
    # =============================================================

    def _fitness(self, candidate):
        """
        Evaluate one candidate.
        Invalid fitness values are converted to infinity.
        """

        value = float(self.ev.fitness(candidate))

        return value if np.isfinite(value) else float("inf")

    # =============================================================
    # EXPLOITATION:
    # WORST-INDIVIDUAL ELITE-GUIDED BLX-ALPHA CROSSOVER
    # =============================================================

    def _adaptive_elite_blx_crossover(self, x, fitness, target_idx, iteration, G):
        """
        Adaptive Elite-Guided BLX-alpha Crossover.

        One parent:
            Selected from the worst-performing population member
            targeted for improvement.

        Second parent:
            Randomly selected from the elite population.

        The offspring is generated using BLX-alpha sampling.

        The expansion parameter decreases over generations,
        shifting from broader recombination to more concentrated
        exploitation.
        """

        P, D = x.shape

        # ---------------------------------------------------------
        # 1. Select an elite parent
        # ---------------------------------------------------------

        n_elite = max(
            2,
            int(np.ceil(self.elite_fraction * P))
        )

        n_elite = min(n_elite, P - 1)

        elite_ids = np.argsort(fitness)[:n_elite]

        # Avoid selecting the target as its own elite parent.
        elite_ids = elite_ids[elite_ids != target_idx]

        if len(elite_ids) == 0:
            return x[target_idx].copy()

        elite_id = int(
            self.rng.choice(elite_ids)
        )

        parent_elite = x[elite_id].copy()
        parent_target = x[target_idx].copy()

        # ---------------------------------------------------------
        # 2. Adaptive BLX-alpha parameter
        # ---------------------------------------------------------

        progress = (
            (iteration - 1) / max(G - 1, 1)
        )

        alpha = (
            self.blx_alpha_max
            - (self.blx_alpha_max - self.blx_alpha_min)
            * progress
        )

        # ---------------------------------------------------------
        # 3. Calculate parental coordinate intervals
        # ---------------------------------------------------------

        lower = np.minimum(parent_target, parent_elite)

        upper = np.maximum(parent_target, parent_elite)
        interval= upper - lower


        # ---------------------------------------------------------
        # 4. Expand intervals using BLX-alpha
        # ---------------------------------------------------------
        expanded_lower = lower -alpha * interval
        expanded_upper = upper +alpha*interval
        # ---------------------------------------------------------
        # 5. Generate offspring
        # ---------------------------------------------------------

        child = self.rng.uniform(expanded_lower, expanded_upper, size=D)

        # ---------------------------------------------------------
        # 6. Boundary handling
        # ---------------------------------------------------------

        child = np.clip(child, 0.0, self.cfg.area)
        return child

    # =============================================================
    # EXPLORATION:
    # STAGNATION-TRIGGERED OPPOSITION-BASED LEARNING
    # =============================================================

    def _opposition_candidate(self, x, target_idx):
        """
        Generate the bounded opposite solution of a selected
        population member.
        """

        A = self.cfg.area

        opposite = A - x[target_idx]

        return np.clip(
            opposite,
            0.0,
            A
        )

    def _is_diverse(
        self,
        candidate,
        population,
        exclude_idx
    ):
        """
        Check whether an OBL candidate is sufficiently distant
        from the remaining population members.

        Distance is normalized by the maximum possible
        Euclidean distance in the bounded search space.
        """

        others = np.delete(
            population,
            exclude_idx,
            axis=0
        )

        if len(others) == 0:
            return True

        distances = np.linalg.norm(
            others - candidate[None, :],
            axis=1
        )

        normalized_min_distance = (
            float(np.min(distances))
            /
            (
                self.cfg.area
                * np.sqrt(candidate.size)
                + 1e-12
            )
        )

        return (
            normalized_min_distance
            >= self.obl_diversity_threshold
        )

    # =============================================================
    # MAIN OPTIMIZATION
    # =============================================================

    def run(self):

        cfg, rng, ev = self.cfg, self.rng, self.ev

        A = cfg.area
        P = cfg.pop
        D = cfg.dim
        G = self.gens

        if P < 3:
            raise ValueError(
                "EnhancedCCO requires population size >= 3."
            )

        if G < 1:
            raise ValueError(
                "EnhancedCCO requires at least one generation."
            )

        # ---------------------------------------------------------
        # 1. INITIALIZATION: EXISTING PCCAHI
        # ---------------------------------------------------------

        x = initialize_population(
            ev,
            cfg,
            rng,
            self.init_mode
        )

        fit = _eval_all(ev, x)

        fit[~np.isfinite(fit)] = float("inf")

        order = np.argsort(fit)

        x = x[order].copy()
        fitness = fit[order].copy()

        gbest = x[0].copy()
        gfit = float(fitness[0])

        hist = [gfit]

        # ---------------------------------------------------------
        # 2. INITIAL CCO GROUP PARAMETERS
        # ---------------------------------------------------------

        K = 0.5

        kp = max(1, P // 2)

        KP = rng.choice(
            P,
            size=kp,
            replace=False
        )

        stagnation = 0

        # =========================================================
        # GENERATION LOOP
        # =========================================================

        for iteration in range(1, G + 1):

            previous_best = gfit

            # -----------------------------------------------------
            # Check whether OBL should be activated
            # -----------------------------------------------------

            trigger_obl = (
                stagnation >= self.stagnation_limit
            )

            # =====================================================
            # 3. ORIGINAL CCO PCA TRANSFORMATION
            # =====================================================

            x_mean = np.mean(x, axis=0)

            x_centered = x - x_mean

            C = np.cov(
                x_centered[P // 2:, :],
                rowvar=False
            )

            C = np.atleast_2d(C)

            C = np.nan_to_num(C)

            _, V = np.linalg.eigh(C)

            x_pca = x @ V

            a1 = 1
            a2 = 1

            # =====================================================
            # 4. ORIGINAL CCO SEARCH OPERATIONS
            # =====================================================

            n_cco = P

            for j in range(n_cco):

                alpha = (
                    (np.cos(iteration * np.pi / G) + 1.0)
                    / 3.0
                ) + 0.2

                U = rng.random(D) > alpha

                r = float(rng.random())

                r1 = alpha

                idx1 = rng.integers(0, j + 1)
                idx2 = rng.integers(0, P)

                idx3 = rng.integers(0, j + 1)
                idx4 = rng.integers(0, P)

                idx5 = rng.integers(0, j + 1)
                idx6 = rng.integers(0, P)

                # -------------------------------------------------
                # PCA-based group update
                # -------------------------------------------------

                if j in KP:

                    new_x_pca = (
                        U * x_pca[idx1]
                        +
                        (~U) * (
                            x_pca[j] * r1
                            + x_pca[idx3] * (1.0 - r1)
                            + r * (
                                x_pca[idx4] - x_pca[idx5]
                                + (1.0 - r)
                                * (
                                    x_pca[idx6] - x_pca[idx2]
                                )
                            )
                        )
                    )

                    new_x = new_x_pca @ V.T

                else:

                    new_x = (
                        U * x[idx1]
                        +
                        (~U) * (
                            x[j] * r1
                            + x[idx3] * (1.0 - r1)
                            + r * (
                                x[idx4] - x[idx5]
                                + (1.0 - r)
                                * (
                                    x[idx6] - x[idx2]
                                )
                            )
                        )
                    )

                # -------------------------------------------------
                # Boundary handling
                # -------------------------------------------------

                invalid = (
                    (new_x < 0.0)
                    |
                    (new_x > A)
                )

                if np.any(invalid):

                    new_x[invalid] = rng.uniform(
                        0.0,
                        A,
                        size=int(np.sum(invalid))
                    )

                # -------------------------------------------------
                # Fitness evaluation
                # -------------------------------------------------

                new_fitness = self._fitness(new_x)

                # -------------------------------------------------
                # Greedy selection
                # -------------------------------------------------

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

            # =====================================================
            # 5. ADDITIONAL EXPLOITATION:
            # WORST-20% ELITE-GUIDED BLX-ALPHA CROSSOVER
            # =====================================================

            n_crossover = max(
                1,
                int(np.ceil(self.crossover_fraction * P))
            )

            n_elite = max(
                2,
                int(np.ceil(self.elite_fraction * P))
            )

            n_crossover = min(
                n_crossover,
                P - n_elite
            )

            # Select the worst individuals.
            # Their indices are determined before crossover begins.
            worst_ids = np.argsort(fitness)[-n_crossover:][::-1]

            for target_idx in worst_ids:

                crossover_child = (
                    self._adaptive_elite_blx_crossover(
                        x,
                        fitness,
                        int(target_idx),
                        iteration,
                        G
                    )
                )

                # Additional fitness evaluation.
                crossover_fitness = self._fitness(
                    crossover_child
                )

                # Greedy replacement of the target individual.
                if crossover_fitness < fitness[target_idx]:

                    x[target_idx] = crossover_child

                    fitness[target_idx] = crossover_fitness

                    if crossover_fitness < gfit:

                        gfit = crossover_fitness

                        gbest = crossover_child.copy()

            # =====================================================
            # 6. ADDITIONAL EXPLORATION:
            # RANDOM 10% ST-DC-OBL
            # =====================================================

            if trigger_obl:

                # -------------------------------------------------
                # Select random individuals, excluding the best.
                # Sampling is performed without replacement.
                # -------------------------------------------------

                n_obl = max(
                    1,
                    int(np.ceil(self.obl_fraction * P))
                )

                best_idx = int(np.argmin(fitness))

                eligible_ids = np.delete(
                    np.arange(P),
                    best_idx
                )

                n_obl = min(
                    n_obl,
                    len(eligible_ids)
                )

                selected_ids = rng.choice(
                    eligible_ids,
                    size=n_obl,
                    replace=False
                )

                # -------------------------------------------------
                # Generate and evaluate opposite solutions
                # -------------------------------------------------

                for obl_idx in selected_ids:

                    obl_idx = int(obl_idx)

                    opposite = self._opposition_candidate(
                        x,
                        obl_idx
                    )

                    # Additional fitness evaluation.
                    opposite_fitness = self._fitness(
                        opposite
                    )

                    original_fitness = float(
                        fitness[obl_idx]
                    )

                    # -------------------------------------------------
                    # Diversity assessment
                    # -------------------------------------------------

                    diverse = self._is_diverse(
                        opposite,
                        x,
                        obl_idx
                    )

                    # -------------------------------------------------
                    # Acceptance tolerance
                    # -------------------------------------------------

                    if np.isfinite(original_fitness):

                        tolerance = (
                            self.obl_accept_tolerance
                            * max(
                                abs(original_fitness),
                                1e-12
                            )
                        )

                        accept_opposite = (
                            opposite_fitness < original_fitness
                            or (
                                diverse
                                and opposite_fitness
                                <= original_fitness + tolerance
                            )
                        )

                    else:

                        accept_opposite = np.isfinite(
                            opposite_fitness
                        )

                    # -------------------------------------------------
                    # Greedy/diversity-controlled replacement
                    # -------------------------------------------------

                    if accept_opposite:

                        x[obl_idx] = opposite

                        fitness[obl_idx] = opposite_fitness

                        if opposite_fitness < gfit:

                            gfit = opposite_fitness

                            gbest = opposite.copy()

                # Reset stagnation after OBL activation.
                stagnation = 0

            # =====================================================
            # 7. ORIGINAL ADAPTIVE PCA GROUP UPDATE
            # =====================================================

            denom = (
                (a1 / K)
                +
                (a2 / (1.0 - K))
            )

            if denom > 0.0:

                K = (a1 / K) / denom

            K = float(
                np.clip(K, 0.3, 0.7)
            )

            kp = int(round(K * P))

            kp = max(
                1,
                min(P, kp)
            )

            KP = rng.choice(
                P,
                size=kp,
                replace=False
            )

            # =====================================================
            # 8. SORT POPULATION AND UPDATE GLOBAL BEST
            # =====================================================

            order = np.argsort(fitness)

            x = x[order].copy()

            fitness = fitness[order].copy()

            if fitness[0] < gfit:

                gfit = float(fitness[0])

                gbest = x[0].copy()

            # =====================================================
            # 9. STAGNATION DETECTION
            # =====================================================

            improvement_tol = (
                1e-12 * max(1.0, abs(previous_best))
            )

            if previous_best - gfit > improvement_tol:

                stagnation = 0

            elif not trigger_obl:

                stagnation += 1

            # Store best-so-far fitness.
            hist.append(gfit)

        # =========================================================
        # 10. RETURN OPTIMIZATION RESULTS
        # =========================================================

        return (
            gbest,
            gfit,
            np.asarray(hist, dtype=float)
        )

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

METHODS = ["Hybrid", "cco", "EnhancedCCO"]

def make_optimizer(name: str, ev: Evaluator, cfg: Config, rng: np.random.Generator, init_mode: str):
    if name == "Hybrid":
        return HybridGAPSO(ev, cfg, rng, init_mode=init_mode)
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
    # if name == "ga":
    #     # the GA evaluates P - elite children per generation
    #     g = gens if not cfg.equal_evals else max(1, int(round((evals_hybrid - P) / (P - cfg.elite_count))))
    #     return CanonicalGA(ev, cfg, rng, g)
    # if name =="cco":
    #     return cco(ev, cfg, rng,seeded=True)
    if name in ("cco", "EnhancedCCO"):
        cco_gens = cfg.gens

        if cfg.equal_evals:
            cco_gens = max(
                1,
                int(round((evals_hybrid - P) / P))
            )

        optimizer_class = cco if name == "cco" else EnhancedCCO

        return optimizer_class(
            ev,
            cfg,
            rng,
            gens=cco_gens,
            init_mode=init_mode
        )

    # if name == "ddqn":
    #     return DDQN(ev, cfg, rng, steps)

    raise ValueError(name)


def run_trial(args) -> Dict:
    cfg, seed, methods, dist, record, init_mode = args
    sc = generate_scenario(cfg, np.random.default_rng(seed), dist)
    out = {}
    for k, m in enumerate(methods):
        # ev = Evaluator(cfg, sc)

        if m in ("cco", "EnhancedCCO"):
            ev = Evaluator(
                cfg,
                sc,
                # assignment_mode="nearest",
                # assignment_mode="priority_capacity",
                # assignment_mode="nearest_capacity",
                assignment_mode="deadline_priority",
                # fitness_mode="current"
                fitness_mode = "cple"
                # fitness_mode="multi"
            )
        else:
            ev = Evaluator(
                cfg,
                sc,
                # assignment_mode="nearest",
                assignment_mode="deadline_priority",
                # assignment_mode="priority_capacity",
                fitness_mode="current"
                # fitness_mode="cple"
            )
        # print(f"Algorithm: {m}, Assignment mode: {ev.assignment_mode}")
        ev.record = bool(record) and m == "Hybrid"
        rng = np.random.default_rng(seed * 7919 + 101 * (k + 1))
        # t0 = time.time()
        t0 = time.perf_counter()

        # Use a different initialization strategy for each optimizer:
        # Hybrid GA-PSO starts from priority-weighted K-means,
        # while CCO starts from PCCAHI.
        method_init = {
            "Hybrid": "priority_kmeans",
            "cco": "pccahi",
            "EnhancedCCO": "pccahi",
        }[m]
        z, j, hist = make_optimizer(m, ev, cfg, rng, method_init).run()
        # dt = time.time() - t0
        dt = time.perf_counter() - t0
        n_ev = ev.evals
        out[m] = dict(metrics=ev.metrics(z), hist=hist, z=z, evals=n_ev, runtime=dt,
                      log=list(ev.log) if ev.record else None)
    # return dict(seed=seed, sc=sc, out=out)
    return dict(seed=seed, sc=sc, out=out, n_prio=cfg.n_prio)


def run_trials(cfg: Config, methods: List[str], seeds: List[int], workers: int = 1,
               dist: str = "uniform", record: bool = False, tag: str = "",
               init_mode: str = "priority_kmeans") -> List[Dict]:
    jobs = [(cfg, s, methods, dist, record, init_mode) for s in seeds]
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



# TABLE4 = [
#     ("served_nodes", "Number of Served Nodes"),
#     ("unserved_nodes", "Number of Unserved Nodes"),
#     ("covered_nodes", "Number of Covered Nodes"),
#     ("coverage_rate", "Coverage Rate (%)"),
#     ("completion_rate", "Completion Rate (%)"),
#
#     ("average_latency", "Average Latency (s)"),
#
#     ("total_task_energy", "Total Task Energy (J)"),
#     ("total_system_energy", "Total System Energy (J)"),
#     ("average_energy_per_completed_task", "Average Task Energy per Served Node (J)"),
#     ("energy_efficiency", "Energy Efficiency (tasks/J)"),
#
#     ("average_cpu_utilization", "Average CPU Utilization (%)"),
#     ("maximum_cpu_utilization", "Maximum CPU Utilization (%)"),
#     ("c5_violations", "CPU Capacity Violations"),
#
#     ("average_throughput", "Average Throughput (Mbps)"),
#     ("average_sinr_db", "Average SINR (dB)"),
#     ("deadline_missed_nodes", "Deadline-Missed Tasks"),
#     ("deadline_success_rate", "Deadline Success Rate (%)"),
# ]
#
#
# def print_table(
#     res: List[Dict],
#     methods: List[str],
#     title: str = "Performance comparison (mean +- std)"
# ):
#     print("\n" + "=" * (35 + 20 * len(methods)))
#     print(title)
#
#     print(f"{'Metric':<35}" + "".join(f"{m:>20}" for m in methods))
#
#     # --------------------------------------------------
#     # 1. Main performance metrics
#     # --------------------------------------------------
#     for key, name in TABLE4:
#         row = f"{name:<35}"
#
#         for m in methods:
#             mu, sd = stat(res, m, key)
#             row += f"{mu:>12.3f} +- {sd:>5.3f}"
#
#         print(row)
#
#     # --------------------------------------------------
#     # 2. Priority-wise completion rates
#     # --------------------------------------------------
#     print("\nPriority-wise Completion Rates (%)")
#
#     # n_prio = res[0]["sc"].alpha.max()
#     # n_prio = int(n_prio)
#     n_prio = res[0]["n_prio"]
#     for k in range(1, n_prio + 1):
#         key = f"priority_{k}_completion_rate"
#         row = f"{'Priority ' + str(k):<35}"
#
#         for m in methods:
#             mu, sd = stat(res, m, key)
#             row += f"{mu:>12.3f} +- {sd:>5.3f}"
#
#         print(row)
#
#     # --------------------------------------------------
#     # 3. Algorithm execution time
#     # --------------------------------------------------
#     print("\nAlgorithm Computational Performance")
#
#     row = f"{'Execution Time per Trial (s)':<35}"
#
#     for m in methods:
#         times = np.array(
#             [r["out"][m]["runtime"] for r in res],
#             dtype=float
#         )
#
#         mu = float(np.mean(times))
#         sd = float(np.std(times))
#
#         row += f"{mu:>12.3f} +- {sd:>5.3f}"
#
#     print(row)
#
#     # --------------------------------------------------
#     # 4. Number of fitness evaluations
#     # --------------------------------------------------
#     row = f"{'Fitness Evaluations':<35}"
#
#     for m in methods:
#         evaluations = np.array(
#             [r["out"][m]["evals"] for r in res],
#             dtype=float
#         )
#
#         row += f"{np.mean(evaluations):>20.0f}"
#
#     print(row)
#
#     print("=" * (35 + 20 * len(methods)))
#

# =============================================================================
# Performance metrics to be reported
# =============================================================================

TABLE4 = [
    # Optimization
    ("J", "Final Fitness"),

    # Task service and coverage
    ("served_nodes", "Served Tasks"),
    ("unserved_nodes", "Unserved Tasks"),
    ("covered_nodes", "Covered Tasks"),
    ("completion_rate", "Completion Rate (%)"),
    ("coverage_rate", "Coverage Rate (%)"),

    # Latency
    ("average_latency", "Average Latency (s)"),

    # Energy
    ("total_task_energy", "Total Task Energy (J)"),
    ("total_system_energy", "Total System Energy (J)"),
    ("successful_task_energy", "Successful Task Energy (J)"),
    ("average_energy_per_completed_task",
     "Average Energy per Completed Task (J)"),
    ("system_energy_per_served_node",
     "System Energy per Served Task (J)"),
    ("energy_efficiency", "Energy Efficiency (tasks/J)"),

    # Communication
    ("average_throughput", "Average Throughput (Mbps)"),
    ("average_sinr_db", "Average SINR (dB)"),

    # CPU resource utilization
    ("average_cpu_utilization", "Average CPU Utilization (%)"),
    ("maximum_cpu_utilization", "Maximum CPU Utilization (%)"),
    ("c5_violations", "CPU Capacity Violations"),

    # Deadline performance
    ("deadline_missed_nodes", "Deadline-Missed Tasks"),
    ("deadline_success_rate", "Deadline Success Rate (%)"),
]


def print_table(res, methods, title="Performance Comparison"):

    print("\n" + "=" * 110)
    print(title)
    print("=" * 110)

    # --------------------------------------------------
    # 1. Summary: mean and standard deviation
    # --------------------------------------------------

    print("\nSUMMARY RESULTS (Mean +/- Standard Deviation)\n")

    header = f"{'Metric':<45}"

    for m in methods:
        header += f"{m:>22}"

    print(header)
    print("-" * len(header))

    for key, name in TABLE4:

        row = f"{name:<45}"

        for m in methods:

            mu, sd = stat(res, m, key)

            row += f"{mu:>10.4f} +/- {sd:<9.4f}"

        print(row)

    # --------------------------------------------------
    # 2. Priority-wise completion rates
    # --------------------------------------------------

    print("\n\nPRIORITY-WISE COMPLETION RESULTS (Mean +/- SD)\n")

    n_prio = res[0]["n_prio"]

    priority_keys = []

    for k in range(1, n_prio + 1):

        priority_keys.append(
            (f"priority_{k}_completion_rate",
             f"Priority {k} Completion (%)")
        )

        priority_keys.append(
            (f"priority_{k}_served",
             f"Priority {k} Served Tasks")
        )

    for key, name in priority_keys:

        row = f"{name:<45}"

        for m in methods:

            mu, sd = stat(res, m, key)

            row += f"{mu:>10.4f} +/- {sd:<9.4f}"

        print(row)

    # --------------------------------------------------
    # 3. Computational performance
    # --------------------------------------------------

    print("\n\nCOMPUTATIONAL PERFORMANCE\n")

    header = f"{'Metric':<45}"

    for m in methods:
        header += f"{m:>22}"

    print(header)
    print("-" * len(header))

    for m in methods:

        times = np.array(
            [r["out"][m]["runtime"] for r in res],
            dtype=float
        )

        evaluations = np.array(
            [r["out"][m]["evals"] for r in res],
            dtype=float
        )

        # Runtime
        mu = np.mean(times)
        sd = np.std(times)

        if m == methods[0]:
            runtime_row = f"{'Execution Time per Trial (s)':<45}"
            eval_row = f"{'Fitness Evaluations':<45}"

        runtime_row += f"{mu:>10.4f} +/- {sd:<9.4f}"

        # Fitness evaluations
        eval_row += f"{np.mean(evaluations):>22.2f}"

    print(runtime_row)
    print(eval_row)

    print("\n" + "=" * 110)

    # --------------------------------------------------
    # 4. Individual trial results (TSV)
    # --------------------------------------------------
    # One row per seed and algorithm.
    # Directly copy into Excel for plotting.

    print("\n\nINDIVIDUAL TRIAL RESULTS (TAB-SEPARATED)\n")

    raw_keys = [key for key, _ in TABLE4]

    raw_header = (
        ["Seed", "Algorithm", "Runtime (s)", "Fitness Evaluations"]
        + raw_keys
    )

    print("\t".join(raw_header))

    for r in res:

        for m in methods:

            o = r["out"][m]
            metrics = o["metrics"]

            values = [
                r["seed"],
                m,
                f"{o['runtime']:.6f}",
                o["evals"]
            ]

            for key in raw_keys:

                value = metrics[key]

                if isinstance(value, (float, np.floating)):
                    values.append(f"{value:.8f}")
                else:
                    values.append(str(value))

            print("\t".join(map(str, values)))

    # --------------------------------------------------
    # 5. Convergence results (mean best fitness)
    # --------------------------------------------------

    print("\n\nCONVERGENCE RESULTS (MEAN BEST FITNESS)\n")

    max_iterations = max(
        len(r["out"][m]["hist"])
        for r in res
        for m in methods
    )

    conv_header = ["Iteration"] + methods

    print("\t".join(conv_header))

    for iteration in range(max_iterations):

        values = [str(iteration)]

        for m in methods:

            vals = [
                r["out"][m]["hist"][iteration]
                for r in res
                if iteration < len(r["out"][m]["hist"])
            ]

            if vals:
                values.append(f"{np.mean(vals):.10f}")
            else:
                values.append("")

        print("\t".join(values))

    print("\nEND OF RESULTS")
    print("=" * 110)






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




# ---------------- individual experiments ----------------
def exp_main(cfg, seeds, workers, outdir, plots, init_mode):
    res = run_trials(cfg, METHODS, seeds, workers, tag="[main] ",
                     init_mode=init_mode)
    print_table(res, METHODS, "Performance comparison: Hybrid GA-PSO, CCO, and EnhancedCCO (mean +- std)")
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
        cco='C',
        EnhancedCCO='P',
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

    ap = argparse.ArgumentParser(
        description="Main UAV-MEC comparison: Hybrid GA-PSO, CCO, and EnhancedCCO"
    )

    ap.add_argument("--trials", type=int, default=30)
    ap.add_argument(
        "--fitness-mode",
        choices=["current", "multi", "cple"],
        default="cple"
    )
    # ap.add_argument("--seed", type=int, default=1)
    ap.add_argument(
        "--seed",
        type=int,
        nargs="+",
        default=[1, 3, 4, 7, 8, 6, 11, 15, 17, 19, 21, 22, 23, 24, 28, 30, 31, 32, 33, 44, 55, 66, 77, 88, 99, 111, 123, 124, 150, 200],
        help="Manually specified random seeds"
    )
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--out", default="results_main")
    ap.add_argument("--plots", action="store_true")
    ap.add_argument(
        "--equal-evals",
        action="store_true",
        help="Use a comparable fitness evaluation budget"
    )
    ap.add_argument(
        "--t-op",
        type=float,
        default=None,
        help="Operation interval for hover energy (default 0)"
    )

    a = ap.parse_args()

    kw = {
        "fitness_mode": a.fitness_mode
    }

    if a.equal_evals:
        kw["equal_evals"] = True

    if a.t_op is not None:
        kw["t_op"] = a.t_op

    cfg = replace(Config(), **kw)

    os.makedirs(a.out, exist_ok=True)

    # seeds = [a.seed + t for t in range(a.trials)]
    seeds = a.seed

    t0 = time.time()

    print(
        f"N={cfg.n_uav} M={cfg.n_users} "
        f"P={cfg.pop} G={cfg.gens} "
        f"R_cov={cfg.r_cov:.2f} m "
        f"trials={len(seeds)} init=Hybrid:priority_kmeans,CCO:pccahi,EnhancedCCO:pccahi "
        f"fitness={a.fitness_mode} "
        f"T_op={cfg.t_op}"
    )

    exp_main(
        cfg,
        seeds,
        a.workers,
        a.out,
        a.plots,
        "method_specific"
    )

    print(
        f"\nTotal time {time.time() - t0:.1f}s"
        f" ; results in ./{a.out}/"
    )



if __name__ == "__main__":
    main()
