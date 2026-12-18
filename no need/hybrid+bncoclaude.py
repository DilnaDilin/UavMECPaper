#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
UAV-assisted MEC: base-paper model + proposed model with random-key encoding, solved with the
Black-necked Crane Optimizer (BNCO) and baseline metaheuristics.   Self-contained (numpy only).
No optimisation library is used: every update equation of every algorithm is written out explicitly.

MODELS
  base      Irshad et al., Phys. Commun. 79 (2026) 103307: SINR with interference (Eq. 7), nearest feasible UAV rule,
            priority-proportional CPU allocation (Alg. 4), objective J (Eq. 14).  Chromosome: 2U UAV coordinates.
            The faulty step of Alg. 4 (scale, THEN clip) is reproduced as published; `--fix-alg4` replaces it by a
            capacity-preserving allocation (see `alloc_fixed`).
  proposed  Same scenario as the base paper (every task is served by a UAV or left unserved; NO local execution), with
            FDMA bandwidth sharing, deadlines, exact convex CPU allocation, key-ordered decoder and fitness F.
            Chromosome  X = [x_1,y_1,...,x_U,y_U, k_1,...,k_M],  D = 2U + M.

KEY-ORDERED DECODER (proposed model)
  pi = argsort(k) (ascending, ties by task index).  Tasks are processed once, in the order pi: task j is assigned to the
  eligible UAV with the minimum incremental surrogate cost among those whose WHOLE task set stays feasible (bandwidth
  share B/n, deadline-derived CPU lower bounds, capacity); if there is none, the task is not served.  No repair stage.
  Capacity constraint C5 therefore holds by construction.

INITIALISATION (PWCG = priority-weighted coverage-greedy, `--init pwcg`, default)
  A fraction of the initial swarm (default 1/3, the rest stays uniformly random for exploration) is built by
    1. Positions: GRASP-style randomised greedy MAXIMUM WEIGHTED COVERAGE of the tasks (weights = priorities,
       discs of radius R_eff_j, candidate positions = grid + task locations, per-UAV capacity cap on the counted gain),
       followed by a move to the priority-weighted centroid of the newly covered tasks when that keeps them covered;
       the UAVs are then sorted by x (symmetry breaking).  The greedy rule has the (1-1/e) guarantee for the
       uncapacitated weighted maximum-coverage objective (Nemhauser, Wolsey, Fisher 1978).
    2. Keys (proposed model): fail-first ordering conditioned on these positions: tasks with FEWER eligible UAVs first,
       then higher priority, then lower index; uncovered tasks last.
  `--init kmeans` reproduces the priority-weighted k-means seed of the base paper; `--init random` is the plain BNCO start.

OPTIMISERS (all explicit):  PSO, GA, DE, HYBRID (base paper's GA-PSO with clustering seed), BNCO, ECO (extension point),
  and DDQN (optional; needs base_paper_hybrid_gapso.py next to this file).

BNCO = Black-necked Crane Optimizer, El Menbawy, El-Gendy, Abdelsalam, Cluster Computing 29:312 (2026):
  Eq.(1) init, Eq.(4)-(5) searching, Eq.(6)-(7) pouncing, Eq.(8) CF, Eq.(9)-(10) weighted Levy, Eq.(11)-(14) migration with
  Cauchy steps, Eq.(15)-(16) mutation of the worst 20 %; Algorithm 1 order of the phases; EF = 0.5.
  Eqs.(4) and (15) as printed only add NON-NEGATIVE steps; by default a random sign is applied to those two steps
  (`signed_moves=True`, see --literal-moves).

USAGE
  python uav_mec_crane_final.py --selftest
  python uav_mec_crane_final.py --exp alg4                                   # demonstrates the Alg. 4 capacity flaw
  python uav_mec_crane_final.py --model base --algos hybrid,pso,ga,bnco --trials 30
  python uav_mec_crane_final.py --model proposed --algos bnco,hybrid,pso,ga,de --trials 30 --workers 4
  python uav_mec_crane_final.py --model both --algos bnco,pso --trials 5
  python uav_mec_crane_final.py --exp init --model base --trials 10          # random vs k-means vs PWCG initialisation
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from typing import Dict, List, Optional, Tuple

import numpy as np

C_LIGHT = 3.0e8
GHZ = 1.0e9


# =============================================================================
# 1. Configuration
# =============================================================================
@dataclass
class Config:
    # ---------------- Table 3 of the base paper ----------------
    area: float = 500.0
    n_uav: int = 5
    n_users: int = 60
    n_hotspots: int = 5
    hotspot_dmin: float = 120.0
    hotspot_sigma: float = 50.0
    altitude: float = 100.0
    beamwidth_deg: float = 70.0
    c_min: float = 1.6e7
    c_max: float = 1.6e9
    d_min: float = 81_920.0
    d_max: float = 8_192_000.0
    n_prio: int = 5
    p_t: float = 2.0                  # device transmit power [W] (base: P_t)
    p_hover: float = 1000.0           # hovering power P_0 [W]
    bandwidth: float = 10e6
    f_carrier: float = 2.4e9
    n0: float = 1e-20
    alpha_pl: float = 2.0
    gamma_min_db: float = -5.0
    f_min: float = 1e8
    f_max: float = 2e9
    f_tot: float = 3e9
    k1: float = 1e-27                 # UAV capacitance coefficient
    # base objective J (Eq. 14)
    w1: float = 0.5
    w2: float = 0.3
    w3: float = 0.2
    phi1: float = 1e3
    phi2: float = 1e2
    t_op_base: float = 0.0            # hover offset of the base model (paper: not given, implied ~0)
    fix_alg4: bool = False            # True: capacity-preserving CPU allocation in the base model

    # ---------------- proposed model: deadlines, UAV energy (assumptions; the base paper has neither) ----------------
    t_max_low: float = 6.0            # deadlines T_max ~ U(low, high) [s]
    t_max_high: float = 12.0          # T_op = t_max_high
    p_fly: float = 1000.0
    speed: float = 30.0
    depot: Optional[Tuple[float, float]] = None
    w_svc: float = 0.35
    w_pri: float = 0.25
    w_L: float = 0.15
    w_E: float = 0.15
    w_gap: float = 0.10
    E0: float = 2000.0
    E_ref: float = 1.0
    nominal_serve_frac: float = 0.8

    # ---------------- optimisers ----------------
    pop: int = 30
    gens: int = 60
    omega: float = 0.7
    c1: float = 1.5
    c2: float = 1.5
    vmax_frac: float = 0.2
    p_c: float = 0.8
    p_m: float = 0.15
    mut_sigma_frac: float = 0.05
    tournament_k: int = 3
    elite_count: int = 2
    de_F: float = 0.5
    de_CR: float = 0.9
    ls_copies: int = 3
    ls_sigma_frac: float = 0.02
    kmeans_iters: int = 25
    init_method: str = "pwcg"         # "random" | "kmeans" (base paper) | "pwcg" (priority-weighted coverage-greedy)
    seed_fraction: float = 1.0 / 3.0  # share of the initial swarm built by the init method (rest uniform random)
    seed_noise_frac: float = 0.02     # Gaussian jitter of the seeded positions [x A]
    seed_key_noise: float = 0.02      # Gaussian jitter of the seeded keys
    seed_grid_step: float = 10.0      # candidate grid of the coverage-greedy seeder [m]
    seed_rcl: float = 0.15            # GRASP restricted-candidate-list parameter (0 = pure greedy)
    equal_evals: bool = False
    # BNCO
    EF: float = 0.5
    s_levy: float = 0.01
    tau: float = 1.5
    mut_frac: float = 0.20
    mut_coef: float = 0.1
    signed_moves: bool = True
    # DDQN (optional, from base_paper_hybrid_gapso.py)
    ddqn_report: str = "best"

    def __post_init__(self):
        if self.depot is None:
            self.depot = (self.area / 2.0, self.area / 2.0)
        ws = np.array([self.w_svc, self.w_pri, self.w_L, self.w_E, self.w_gap], float)
        if np.any(ws < 0) or ws.sum() <= 0:
            raise ValueError("weights must be non-negative with a positive sum")
        ws = ws / ws.sum()
        self.w_svc, self.w_pri, self.w_L, self.w_E, self.w_gap = [float(x) for x in ws]

    @property
    def beta0(self) -> float:
        return (C_LIGHT / (4.0 * math.pi * self.f_carrier)) ** 2

    @property
    def gamma_min(self) -> float:
        return 10.0 ** (self.gamma_min_db / 10.0)

    @property
    def r_cov(self) -> float:
        return self.altitude * math.tan(math.radians(self.beamwidth_deg) / 2.0)

    @property
    def t_op(self) -> float:
        return self.t_max_high

    @property
    def diag(self) -> float:
        return math.sqrt(2.0) * self.area


# =============================================================================
# 2. Algorithm 1 (task generation) + data of the proposed model
# =============================================================================
@dataclass
class Scenario:
    g: np.ndarray
    C: np.ndarray
    D: np.ndarray
    alpha: np.ndarray                 # priorities (also used as p_j)
    hotspots: np.ndarray
    tmax: np.ndarray
    ptx: np.ndarray
    reff: np.ndarray                  # eligibility radius R_eff_j
    lam_L: float = 0.0                # surrogate weights nu_L, nu_E of the CPU problem
    lam_E: float = 0.0


def generate_scenario(cfg: Config, rng: np.random.Generator) -> Scenario:
    A, M = cfg.area, cfg.n_users
    H: List[np.ndarray] = []
    tries, dmin = 0, cfg.hotspot_dmin
    while len(H) < cfg.n_hotspots:
        h = rng.uniform(0.0, A, size=2)
        if all(np.linalg.norm(h - o) >= dmin for o in H):
            H.append(h)
        tries += 1
        if tries > 20000:
            dmin *= 0.9
            tries = 0
    H = np.array(H)
    k = rng.integers(0, cfg.n_hotspots, size=M)
    g = np.clip(H[k] + rng.normal(0.0, cfg.hotspot_sigma, (M, 2)), 0.0, A)
    alpha = rng.integers(1, cfg.n_prio + 1, size=M).astype(float)
    C = rng.uniform(cfg.c_min, cfg.c_max, M)
    D = rng.uniform(cfg.d_min, cfg.d_max, M)
    tmax = rng.uniform(cfg.t_max_low, cfg.t_max_high, M)
    ptx = np.full(M, cfg.p_t)
    dmax = (ptx * cfg.beta0 / (cfg.gamma_min * cfg.n0 * cfg.bandwidth)) ** (1.0 / cfg.alpha_pl)
    reff = np.where(dmax > cfg.altitude,
                    np.minimum(cfg.r_cov, np.sqrt(np.maximum(dmax ** 2 - cfg.altitude ** 2, 0.0))), -1.0)
    sc = Scenario(g=g, C=C, D=D, alpha=alpha, hotspots=H, tmax=tmax, ptx=ptx, reff=reff)
    p_nom, n_nom = cfg.nominal_serve_frac * alpha.sum(), cfg.nominal_serve_frac * M
    sc.lam_L = cfg.w_L / p_nom
    sc.lam_E = cfg.w_E * cfg.E0 * cfg.E_ref / (n_nom * (2.0 * cfg.E0) ** 2)
    return sc


def weighted_kmeans(w, alpha, k, rng, iters=25):
    """Priority-weighted k-means, Eq. (15) of the base paper."""
    M = w.shape[0]
    cent = w[rng.choice(M, size=k, replace=False)].copy()
    lab = -np.ones(M, int)
    for _ in range(iters):
        d = ((w[:, None, :] - cent[None, :, :]) ** 2).sum(-1)
        new = np.argmin(d, axis=1)
        if np.array_equal(new, lab):
            break
        lab = new
        for i in range(k):
            m = lab == i
            cent[i] = (alpha[m, None] * w[m]).sum(0) / alpha[m].sum() if m.any() else w[rng.integers(0, M)]
    return cent


# =============================================================================
# 3. CPU allocation of the base model: Alg. 4 as published, and the corrected version
# =============================================================================
def alloc_flawed(alpha: np.ndarray, cfg: Config) -> np.ndarray:
    """Algorithm 4 exactly as published: f = f_min + (f_max - f_min) rho ; if sum > cap: scale ; then clip.
    The final clip can raise the total above the capacity again, so C5 is NOT guaranteed."""
    rho = alpha / alpha.sum()
    f = cfg.f_min + (cfg.f_max - cfg.f_min) * rho                      # Eq. (19)
    s = f.sum()
    if s > cfg.f_tot:
        f = f * (cfg.f_tot / s)                                         # proportional scaling ...
    return np.clip(f, cfg.f_min, cfg.f_max)                             # ... then clipping (may break C5)


def alloc_fixed(alpha: np.ndarray, cfg: Config) -> Tuple[np.ndarray, np.ndarray]:
    """Capacity-preserving allocation.  Returns (f, kept).
       1) raw_j = f_min + (f_max - f_min) rho_j ; if sum(raw) <= cap : done.
       2) else find theta in [0,1] with  sum_j max(f_min, theta raw_j) = cap  (bisection, monotone) ;
          this keeps every f_j in [f_min, f_max] and the total <= cap.
       3) if n f_min > cap even the minimum cannot be granted: admission control keeps the highest-priority tasks
          (ties by index) until n f_min <= cap ; the others are dropped (kept = False)."""
    n = len(alpha)
    kept = np.ones(n, bool)
    max_n = int(cfg.f_tot // cfg.f_min)
    if n > max_n:
        order = np.lexsort((np.arange(n), -alpha))                       # highest priority first
        kept[:] = False
        kept[order[:max_n]] = True
    a = alpha[kept]
    rho = a / a.sum()
    raw = cfg.f_min + (cfg.f_max - cfg.f_min) * rho
    if raw.sum() <= cfg.f_tot:
        f = raw
    else:
        lo, hi = 0.0, 1.0
        for _ in range(100):
            th = 0.5 * (lo + hi)
            if np.maximum(cfg.f_min, th * raw).sum() > cfg.f_tot:
                hi = th
            else:
                lo = th
        f = np.maximum(cfg.f_min, lo * raw)                               # feasible side: sum <= cap
    out = np.zeros(n)
    out[kept] = f
    return out, kept


# =============================================================================
# 4. Base model evaluator (Eqs. (6)-(14), Algorithms 3 and 4)
# =============================================================================
class BaseEvaluator:
    def __init__(self, cfg: Config, sc: Scenario):
        self.cfg, self.sc = cfg, sc
        self.pl_const = (4.0 * math.pi * cfg.f_carrier / C_LIGHT) ** 2
        self.noise = cfg.n0 * cfg.bandwidth
        self.evals = 0

    def _compute(self, z):
        cfg, sc = self.cfg, self.sc
        N, M = cfg.n_uav, cfg.n_users
        U = np.clip(np.asarray(z, float)[:2 * N], 0.0, cfg.area).reshape(N, 2)
        h2 = ((U[:, None, :] - sc.g[None, :, :]) ** 2).sum(-1)
        d2 = h2 + cfg.altitude ** 2
        PL = self.pl_const * d2 ** (cfg.alpha_pl / 2.0)                    # Eq. (6)
        S = cfg.p_t / PL
        gamma = S / (self.noise + S.sum(0, keepdims=True) - S)             # Eq. (7)
        rate = cfg.bandwidth * np.log2(1.0 + gamma)                        # Eq. (8)
        ok = (gamma >= cfg.gamma_min) & (np.sqrt(h2) <= cfg.r_cov)         # C3, C4
        has = ok.any(0)
        assign = np.where(has, np.argmin(np.where(ok, d2, np.inf), axis=0), -1)
        f = np.zeros(M)
        for i in range(N):
            idx = np.flatnonzero(assign == i)
            if idx.size == 0:
                continue
            if cfg.fix_alg4:
                fi, kept = alloc_fixed(sc.alpha[idx], cfg)
                f[idx] = fi
                assign[idx[~kept]] = -1                                     # admission control
            else:
                f[idx] = alloc_flawed(sc.alpha[idx], cfg)
        loads = np.array([f[assign == i].sum() for i in range(N)])
        c5 = int((loads > cfg.f_tot * (1 + 1e-9)).sum())                    # C5 as counted in Algorithm 3
        served = (assign >= 0) & (f >= cfg.f_min * (1 - 1e-12)) & (f <= cfg.f_max * (1 + 1e-12))
        si = np.flatnonzero(served)
        sa = assign[si]
        R = rate[sa, si]
        T = sc.D[si] / R + sc.C[si] / f[si]                                 # Eq. (9)
        Etx = cfg.p_t * sc.D[si] / R
        Ec = cfg.k1 * sc.C[si] * f[si] ** 2                                 # Eq. (10)
        F1 = float(T.sum())
        F2 = float((Etx + Ec).sum() + N * cfg.p_hover * cfg.t_op_base)
        F3 = float((M - served.sum()) + c5)
        J = cfg.w1 * F1 / cfg.phi1 + cfg.w2 * F2 / cfg.phi2 + cfg.w3 * F3   # Eq. (14)
        return dict(J=J, F2=F2, served=served, T=T, R=R, gamma_s=gamma[sa, si], has=has, c5=c5, loads=loads)

    def fitness(self, z):
        self.evals += 1
        return self._compute(z)["J"]

    def metrics(self, z):
        r = self._compute(z)
        n, M = int(r["served"].sum()), self.cfg.n_users
        return dict(fitness=r["J"], completion=100.0 * n / M,
                    coverage=100.0 * float(r["has"].mean()),
                    latency=float(r["T"].mean()) if n else float("nan"),
                    energy_dev=r["F2"], energy_total=r["F2"],
                    throughput=float(r["R"].mean() / 1e6) if n else float("nan"),
                    sinr_db=float(np.mean(10 * np.log10(r["gamma_s"]))) if n else float("nan"),
                    violations=float(r["c5"]))


# =============================================================================
# 5. Proposed model: exact CPU solver + key-ordered decoder
# =============================================================================
def _stationary_root(a, b, mu):
    c = np.cbrt(a / b)
    if mu <= 0.0:
        return c
    f = np.minimum(c, np.sqrt(a / mu))
    for _ in range(100):
        g = b * f ** 3 + mu * f ** 2 - a
        fn = f - g / (3.0 * b * f ** 2 + 2.0 * mu * f)
        if np.all(np.abs(fn - f) <= 1e-12 * fn):
            return fn
        f = fn
    return f


def solve_cpu(a, b, lo, hi, cap):
    """min sum a_j/f_j + (b_j/2) f_j^2  s.t.  lo <= f <= hi, sum f <= cap   (convex, exact; units GHz)."""
    f0 = np.clip(_stationary_root(a, b, 0.0), lo, hi)
    if f0.sum() <= cap * (1 + 1e-12):
        return f0
    mu_lo, mu_hi = 0.0, float(np.max(a / lo ** 2))
    f_hi = lo.copy()
    mu = (np.sum(np.sqrt(a)) / cap) ** 2
    if not (mu_lo < mu < mu_hi):
        mu = 0.5 * (mu_lo + mu_hi)
    for _ in range(200):
        fr = _stationary_root(a, b, mu)
        f = np.clip(fr, lo, hi)
        s = float(f.sum())
        if s <= cap:
            mu_hi, f_hi = mu, f
            if cap - s <= 1e-10 * cap:
                break
        else:
            mu_lo = mu
        free = (fr > lo) & (fr < hi)
        ds = -float(np.sum(fr[free] / (3.0 * b[free] * fr[free] + 2.0 * mu))) if np.any(free) else 0.0
        mun = mu - (s - cap) / ds if ds < 0.0 else float("nan")
        if not (mu_lo < mun < mu_hi):
            mun = 0.5 * (mu_lo + mu_hi)
        if mu_hi - mu_lo <= 1e-15 * mu_hi:
            break
        mu = mun
    return f_hi


class ProposedDecoder:
    UAV, NONE = 1, -1

    def __init__(self, cfg: Config, sc: Scenario):
        self.cfg, self.sc = cfg, sc
        self.U, self.M = cfg.n_uav, cfg.n_users
        self.depot = np.asarray(cfg.depot, float)
        self.nb = cfg.n0 * cfg.bandwidth
        self.fcap = np.full(self.U, cfg.f_tot)
        self.dim = 2 * self.U + self.M
        self.evals = 0

    def split(self, z):
        z = np.asarray(z, float)
        W = np.clip(z[: 2 * self.U].reshape(self.U, 2), 0.0, self.cfg.area)
        keys = np.clip(z[2 * self.U: 2 * self.U + self.M], 0.0, 1.0)
        return W, keys

    def decode(self, z) -> Dict:
        self.evals += 1
        cfg, sc, U, M = self.cfg, self.sc, self.U, self.M
        W, keys = self.split(z)
        rho = np.sqrt(((W[:, None, :] - sc.g[None, :, :]) ** 2).sum(-1))
        beta = cfg.beta0 * (rho ** 2 + cfg.altitude ** 2) ** (-cfg.alpha_pl / 2.0)
        elig = rho <= sc.reff[None, :]
        q = elig.sum(0)
        p, C, D, tmax, ptx = sc.alpha, sc.C, sc.D, sc.tmax, sc.ptx
        lamL, lamE, Eref, k1 = sc.lam_L, sc.lam_E, cfg.E_ref, cfg.k1
        feas_c, g_c = {}, {}

        def check(u, lst):                                   # feasibility Phi_u of a whole task set
            key = (u, frozenset(lst))
            if key in feas_c:
                return feas_c[key]
            res = None
            if not lst:
                res = (np.empty(0, int), np.empty(0), np.empty(0), np.empty(0))
            else:
                idx = np.asarray(lst, int)
                n = len(idx)
                R = (cfg.bandwidth / n) * np.log2(1.0 + n * ptx[idx] * beta[u, idx] / self.nb)
                Ttx = D[idx] / R
                slack = tmax[idx] - Ttx
                if np.all(slack > 0.0):
                    ft = np.maximum(cfg.f_min, C[idx] / slack)         # effective lower bound
                    if np.all(ft <= cfg.f_max * (1 + 1e-12)) and ft.sum() <= self.fcap[u] * (1 + 1e-12):
                        res = (idx, R, Ttx, ft)
            feas_c[key] = res
            return res

        def gstar(u, lst):                                   # optimal surrogate cost of a set
            key = (u, frozenset(lst))
            if key in g_c:
                return g_c[key]
            chk = check(u, lst)
            if chk is None:
                g_c[key] = None
                return None
            idx, R, Ttx, ft = chk
            if len(idx) == 0:
                out = (0.0, idx, np.empty(0), R, Ttx)
            else:
                Cg = C[idx] / GHZ
                a = lamL * p[idx] * Cg / tmax[idx]
                b = np.maximum(2.0 * lamE * k1 * 1e27 * Cg / Eref, 1e-30)
                f = solve_cpu(a, b, ft / GHZ, np.full(len(idx), cfg.f_max / GHZ), self.fcap[u] / GHZ) * GHZ
                G = float(np.sum(lamL * p[idx] * (Ttx + C[idx] / f) / tmax[idx]
                                 + lamE * (ptx[idx] * Ttx + k1 * C[idx] * f ** 2) / Eref))
                out = (G, idx, f, R, Ttx)
            g_c[key] = out
            return out

        T: List[List[int]] = [[] for _ in range(U)]
        Gcur = np.zeros(U)
        assign = -np.ones(M, int)
        order = np.argsort(keys, kind="stable")              # ascending keys, ties by task index
        for j in order:
            best = None
            for u in np.flatnonzero(elig[:, j]):
                res = gstar(int(u), T[u] + [int(j)])
                if res is None:
                    continue
                dG = res[0] - Gcur[u]
                if best is None or dG < best[0] - 1e-15:
                    best = (dG, int(u), res[0])
            if best is None:
                continue                                      # no feasible UAV: the task is not served
            _, u, G = best
            T[u] = T[u] + [int(j)]
            Gcur[u] = G
            assign[j] = u
        mode = np.where(assign >= 0, self.UAV, self.NONE)
        f_all, T_all, E_all, R_all, sinr = np.zeros(M), np.zeros(M), np.zeros(M), np.zeros(M), np.zeros(M)
        for u in range(U):
            if not T[u]:
                continue
            _, idx, f, R, Ttx = gstar(u, T[u])                # final CPU allocation of the final set
            f_all[idx], R_all[idx] = f, R
            T_all[idx] = Ttx + C[idx] / f
            E_all[idx] = ptx[idx] * Ttx + k1 * C[idx] * f ** 2
            sinr[idx] = len(idx) * ptx[idx] * beta[u, idx] / self.nb
        comp = mode >= 0
        N = int(comp.sum())
        Pc = float(p[comp].sum())
        Fsvc, Fpri = (M - N) / M, 1.0 - Pc / float(p.sum())
        E_fly = float(np.sum(cfg.p_fly * np.linalg.norm(W - self.depot[None, :], axis=1) / cfg.speed))
        E_hov = float(U * cfg.p_hover * cfg.t_op)
        E_dev = float(E_all[comp].sum())                       # device transmission + UAV computing energy
        E_tot = E_dev + E_fly + E_hov
        if N > 0:
            Lbar = float((p * T_all / tmax)[comp].sum() / Pc)
            Ebar = E_tot / N
            Ehat = Ebar / (Ebar + cfg.E0)
        else:
            Lbar, Ehat = 1.0, 1.0
        gap = np.maximum(rho.min(0) - sc.reff, 0.0)
        gap[sc.reff < 0.0] = 0.0
        Fgap = float(gap.sum() / (M * cfg.diag))
        F = cfg.w_svc * Fsvc + cfg.w_pri * Fpri + cfg.w_L * Lbar + cfg.w_E * Ehat + cfg.w_gap * Fgap
        return dict(fitness=float(F), W=W, keys=keys, order=order, mode=mode, assign=assign, f=f_all, T=T_all, E=E_all,
                    R=R_all, sinr=sinr, comp=comp, q=q, N=N, E_dev=E_dev, E_fly=E_fly,
                    E_hov=E_hov, E_tot=E_tot)

    def fitness(self, z) -> float:
        return self.decode(z)["fitness"]


def verify_solution(cfg: Config, sc: Scenario, dec: Dict, tol=1e-6) -> List[str]:
    errs = []
    W, mode, assign, f, T = dec["W"], dec["mode"], dec["assign"], dec["f"], dec["T"]
    for u in range(cfg.n_uav):
        idx = np.flatnonzero(assign == u)
        if idx.size == 0:
            continue
        rho = np.linalg.norm(sc.g[idx] - W[u], axis=1)
        if np.any(rho > sc.reff[idx] + 1e-9):
            errs.append(f"UAV {u}: not eligible")
        if f[idx].sum() > cfg.f_tot * (1 + tol):
            errs.append(f"UAV {u}: capacity C5 violated")
        if np.any(f[idx] < cfg.f_min * (1 - tol)) or np.any(f[idx] > cfg.f_max * (1 + tol)):
            errs.append(f"UAV {u}: per-task bounds violated")
        n = idx.size
        beta = cfg.beta0 * (rho ** 2 + cfg.altitude ** 2) ** (-cfg.alpha_pl / 2.0)
        R = (cfg.bandwidth / n) * np.log2(1 + n * sc.ptx[idx] * beta / (cfg.n0 * cfg.bandwidth))
        Tc = sc.D[idx] / R + sc.C[idx] / f[idx]
        if np.any(Tc > sc.tmax[idx] * (1 + tol)):
            errs.append(f"UAV {u}: deadline violated")
    return errs


# =============================================================================
# 6. Problem adapters: variables with per-gene bounds
# =============================================================================
class CoverageSeeder:
    """Priority-weighted coverage-greedy (PWCG) seeding of the UAV positions: GRASP-style randomised greedy maximum
    weighted coverage with discs of radius R_eff_j, candidate positions = grid + task locations."""

    def __init__(self, cfg: Config, sc: Scenario):
        self.cfg, self.sc = cfg, sc
        ax = np.arange(0.0, cfg.area + 1e-9, cfg.seed_grid_step)
        gx, gy = np.meshgrid(ax, ax)
        self.cand = np.vstack([np.column_stack([gx.ravel(), gy.ravel()]), sc.g])
        d = np.sqrt(((self.cand[:, None, :] - sc.g[None, :, :]) ** 2).sum(-1))
        self.cover = d <= sc.reff[None, :]                               # (candidates, tasks)
        self.max_tasks = int(cfg.f_tot // cfg.f_min)                     # a UAV cannot host more than this many tasks

    def positions(self, rng, rcl: float) -> np.ndarray:
        cfg, sc = self.cfg, self.sc
        M, U = cfg.n_users, cfg.n_uav
        covered = np.zeros(M, bool)
        pos = []
        for _ in range(U):
            wn = sc.alpha[None, :] * (self.cover & ~covered[None, :])
            gain = np.sort(wn, axis=1)[:, -self.max_tasks:].sum(1) if self.max_tasks < M else wn.sum(1)
            gmax = float(gain.max())
            if gmax <= 0.0:                                               # everything covered: spread over the demand
                p = sc.g[rng.integers(0, M)].copy()
            else:
                pool = np.flatnonzero(gain >= (1.0 - rcl) * gmax - 1e-12)  # restricted candidate list
                c = int(rng.choice(pool))
                p = self.cand[c].copy()
                newly = self.cover[c] & ~covered
                if newly.any():                                           # move to the weighted centroid if it still covers them
                    w = sc.alpha[newly]
                    ctr = (w[:, None] * sc.g[newly]).sum(0) / w.sum()
                    if np.all(np.linalg.norm(sc.g[newly] - ctr, axis=1) <= sc.reff[newly]):
                        p = ctr
            covered |= np.linalg.norm(sc.g - p, axis=1) <= sc.reff
            pos.append(p)
        pos = np.array(pos)
        return pos[np.lexsort((pos[:, 1], pos[:, 0]))]                    # canonical order (symmetry breaking)


def failfirst_keys(cfg: Config, sc: Scenario, W: np.ndarray, rng) -> np.ndarray:
    """Keys conditioned on a placement: fewer eligible UAVs first (fail-first), then higher priority, then lower index;
    uncovered tasks last.  Smaller key = considered earlier."""
    d = np.sqrt(((W[:, None, :] - sc.g[None, :, :]) ** 2).sum(-1))
    q = (d <= sc.reff[None, :]).sum(0)
    primary = np.where(q == 0, 10 ** 6, q)
    order = np.lexsort((np.arange(cfg.n_users), -sc.alpha, primary))
    rank = np.empty(cfg.n_users)
    rank[order] = np.arange(cfg.n_users)
    return (rank + 0.5) / cfg.n_users + rng.normal(0.0, cfg.seed_key_noise, cfg.n_users)


class BaseProblem:
    model = "base"

    def __init__(self, cfg, sc, rng=None):
        self.cfg, self.sc = cfg, sc
        self.ev = BaseEvaluator(cfg, sc)
        self.dim = 2 * cfg.n_uav
        self.lb = np.zeros(self.dim)
        self.ub = np.full(self.dim, cfg.area)
        self._seeder = None

    def fitness(self, z):
        return self.ev.fitness(z)

    def seed_positions(self, rng, idx, method):
        cfg = self.cfg
        if method == "kmeans":                                              # base paper: priority-weighted k-means
            pos = weighted_kmeans(self.sc.g, self.sc.alpha, cfg.n_uav, rng, cfg.kmeans_iters).reshape(-1)
            return pos + rng.normal(0.0, cfg.seed_noise_frac * cfg.area, self.dim)
        if self._seeder is None:
            self._seeder = CoverageSeeder(cfg, self.sc)
        pos = self._seeder.positions(rng, 0.0 if idx == 0 else cfg.seed_rcl).reshape(-1)
        return pos + (rng.normal(0.0, cfg.seed_noise_frac * cfg.area, self.dim) if idx > 0 else 0.0)

    def seed_individual(self, rng, idx, method):
        return np.clip(self.seed_positions(rng, idx, method), self.lb, self.ub)

    def metrics(self, z):
        return self.ev.metrics(z)


class ProposedProblem:
    model = "proposed"

    def __init__(self, cfg, sc, rng=None):
        self.cfg, self.sc = cfg, sc
        self.dec = ProposedDecoder(cfg, sc)
        self.dim = self.dec.dim
        self.lb = np.zeros(self.dim)
        self.ub = np.concatenate([np.full(2 * cfg.n_uav, cfg.area), np.ones(cfg.n_users)])   # positions [0,A], keys [0,1]
        self._seeder = None

    def fitness(self, z):
        return self.dec.fitness(z)

    def seed_individual(self, rng, idx, method):
        """Seeded positions (k-means or PWCG) + fail-first keys conditioned on those positions."""
        cfg, sc = self.cfg, self.sc
        n2 = 2 * cfg.n_uav
        if method == "kmeans":
            pos = weighted_kmeans(sc.g, sc.alpha, cfg.n_uav, rng, cfg.kmeans_iters).reshape(-1)
            pos = pos + rng.normal(0.0, cfg.seed_noise_frac * cfg.area, n2)
        else:
            if self._seeder is None:
                self._seeder = CoverageSeeder(cfg, sc)
            pos = self._seeder.positions(rng, 0.0 if idx == 0 else cfg.seed_rcl).reshape(-1)
            if idx > 0:
                pos = pos + rng.normal(0.0, cfg.seed_noise_frac * cfg.area, n2)
        pos = np.clip(pos, 0.0, cfg.area)
        keys = failfirst_keys(cfg, sc, pos.reshape(-1, 2), rng)
        return np.clip(np.concatenate([pos, keys]), self.lb, self.ub)

    def metrics(self, z):
        cfg, sc = self.cfg, self.sc
        out = self.dec.decode(z)
        errs = verify_solution(cfg, sc, out)
        comp, N, M = out["comp"], out["N"], cfg.n_users
        return dict(fitness=out["fitness"], completion=100.0 * N / M,
                    coverage=100.0 * float(np.mean(out["q"] > 0)),
                    latency=float(out["T"][comp].mean()) if N else float("nan"),
                    energy_dev=out["E_dev"], energy_total=out["E_tot"],
                    throughput=float(out["R"][comp].mean() / 1e6) if N else float("nan"),
                    sinr_db=float(np.mean(10 * np.log10(out["sinr"][comp]))) if N else float("nan"),
                    violations=float(len(errs)))


# =============================================================================
# 7. Optimisers
# =============================================================================
class Optimizer:
    name = "opt"

    def __init__(self, prob, cfg: Config, rng, gens: int):
        self.prob, self.cfg, self.rng, self.gens = prob, cfg, rng, gens
        self.n_eval = 0

    @staticmethod
    def per_gen(P, cfg):
        return float(P)

    def f(self, z):
        self.n_eval += 1
        return self.prob.fitness(z)

    def clip(self, z):
        return np.clip(z, self.prob.lb, self.prob.ub)

    def init_population(self, frac: Optional[float] = None, method: Optional[str] = None) -> np.ndarray:
        """Eq. (1): x = lb + r (ub - lb) for the whole swarm; then a fraction of it is replaced by seeded individuals
        (`kmeans`: base paper; `pwcg`: priority-weighted coverage-greedy + fail-first keys; `random`: no seeding)."""
        prob, cfg, rng = self.prob, self.cfg, self.rng
        P = cfg.pop
        X = prob.lb + rng.random((P, prob.dim)) * (prob.ub - prob.lb)
        frac = cfg.seed_fraction if frac is None else frac
        method = cfg.init_method if method is None else method
        if method != "random":
            for p in range(int(round(frac * P))):
                X[p] = prob.seed_individual(rng, p, method)
        return X

    def evaluate_all(self, X):
        return np.array([self.f(X[i]) for i in range(X.shape[0])])


class BNCO(Optimizer):
    """Black-necked Crane Optimizer (Eqs. (1)-(16), Algorithm 1)."""
    name = "BNCO"

    @staticmethod
    def per_gen(P, cfg):
        return 2.0 * P + math.ceil(cfg.mut_frac * P)

    def __init__(self, prob, cfg, rng, gens):
        super().__init__(prob, cfg, rng, gens)
        t = cfg.tau                                                           # Eq. (10)
        self.sigma = ((math.gamma(1 + t) * math.sin(math.pi * t / 2)) /
                      (t * math.gamma((1 + t) / 2) * 2 ** ((t - 1) / 2))) ** (1 / t)
        self.xb, self.fb = None, float("inf")

    def _sign(self, D):
        return np.where(self.rng.random(D) < 0.5, -1.0, 1.0) if self.cfg.signed_moves else 1.0

    # ---- move hooks (override these in the enhanced crane optimizer) ----
    def searching_move(self, X, FC, i, t):                                   # Eq. (4)
        P, D, rng = X.shape[0], X.shape[1], self.rng
        r1, r2 = rng.choice([k for k in range(P) if k != i], size=2, replace=False)
        return X[i] + self._sign(D) * np.abs(X[r1] - X[r2]) * rng.random(D)

    def pouncing_move(self, X, FC, i, t):                                    # Eqs. (6), (8), (9)
        D, rng, cfg, T = X.shape[1], self.rng, self.cfg, self.gens
        CF = (1.0 - t / T) ** (2.0 * t / T)
        mu, v = rng.random(D), rng.random(D)
        WL = 0.5 * cfg.s_levy * mu * self.sigma / np.power(np.abs(v) + 1e-300, 1.0 / cfg.tau)
        return self.xb + X[i] * CF * WL

    def migration_move(self, X, FC, i, t):                                   # Eqs. (11)-(12), Cauchy C(0,1)
        P, D, rng = X.shape[0], X.shape[1], self.rng
        k = int(rng.choice([j for j in range(P) if j != i]))
        C = rng.standard_cauchy(D)
        if FC[i] < FC[k]:
            return X[i] + (X[i] - self.xb) * C                               # C1
        n = 2.0 * math.sin(rng.random() + math.pi / 2.0)                     # Eq. (12)
        return X[i] + (self.xb - n * X[i]) * C                               # C2

    def mutation_move(self, X, FC, i, t):                                    # Eq. (15)
        D, rng, prob = X.shape[1], self.rng, self.prob
        return X[i] + self._sign(D) * self.cfg.mut_coef * rng.random(D) * (prob.ub - prob.lb)

    def _greedy(self, X, FC, i, new):                                        # Eqs. (5), (7), (13), (16)
        new = self.clip(new)
        fn = self.f(new)
        if fn < FC[i]:
            X[i], FC[i] = new, fn

    def run(self):
        cfg = self.cfg
        X = self.init_population()
        FC = self.evaluate_all(X)
        b = int(np.argmin(FC))
        self.xb, self.fb = X[b].copy(), float(FC[b])
        hist = [self.fb]
        P = X.shape[0]
        n_mut = int(math.ceil(cfg.mut_frac * P))
        for t in range(1, self.gens + 1):
            for i in range(P):
                if t <= cfg.EF * self.gens:                                  # searching for prey
                    self._greedy(X, FC, i, self.searching_move(X, FC, i, t))
                else:                                                        # pouncing on prey
                    self._greedy(X, FC, i, self.pouncing_move(X, FC, i, t))
                self._greedy(X, FC, i, self.migration_move(X, FC, i, t))     # migration
            for i in np.argsort(FC)[::-1][:n_mut]:                           # mutation of the worst 20 %
                self._greedy(X, FC, i, self.mutation_move(X, FC, i, t))
            b = int(np.argmin(FC))
            if FC[b] < self.fb:
                self.xb, self.fb = X[b].copy(), float(FC[b])
            hist.append(self.fb)
        return self.xb, self.fb, np.array(hist)


class EnhancedCraneOptimizer(BNCO):
    """Extension point for the enhanced crane optimizer; currently identical to BNCO."""
    name = "ECO"


class PSO(Optimizer):
    """Canonical PSO, Eqs. (17)-(18) of the base paper."""
    name = "PSO"

    def run(self):
        cfg, rng, prob = self.cfg, self.rng, self.prob
        P, D = cfg.pop, prob.dim
        vmax = cfg.vmax_frac * (prob.ub - prob.lb)
        z = self.init_population()
        v = rng.uniform(-1.0, 1.0, (P, D)) * vmax
        fit = self.evaluate_all(z)
        pbest, pfit = z.copy(), fit.copy()
        g = int(np.argmin(pfit))
        gbest, gfit = pbest[g].copy(), float(pfit[g])
        hist = [gfit]
        for _ in range(self.gens):
            r1, r2 = rng.random((P, D)), rng.random((P, D))
            v = cfg.omega * v + cfg.c1 * r1 * (pbest - z) + cfg.c2 * r2 * (gbest[None, :] - z)     # Eq. (17)
            v = np.clip(v, -vmax, vmax)
            z = self.clip(z + v)                                                                   # Eq. (18)
            fit = self.evaluate_all(z)
            better = fit < pfit
            pbest[better], pfit[better] = z[better], fit[better]
            g = int(np.argmin(pfit))
            if pfit[g] < gfit:
                gfit, gbest = float(pfit[g]), pbest[g].copy()
            hist.append(gfit)
        return gbest, gfit, np.array(hist)


class GA(Optimizer):
    """Canonical GA: tournament selection, uniform crossover, Gaussian mutation, elitism."""
    name = "GA"

    @staticmethod
    def per_gen(P, cfg):
        return float(P - cfg.elite_count)

    def run(self):
        cfg, rng, prob = self.cfg, self.rng, self.prob
        P, D = cfg.pop, prob.dim
        z = self.init_population()
        fit = self.evaluate_all(z)
        g = int(np.argmin(fit))
        gbest, gfit = z[g].copy(), float(fit[g])
        hist = [gfit]
        for _ in range(self.gens):
            order = np.argsort(fit)
            nz = [z[order[e]].copy() for e in range(cfg.elite_count)]
            nf = [fit[order[e]] for e in range(cfg.elite_count)]
            while len(nz) < P:
                pars = []
                for _p in range(2):
                    c = rng.integers(0, P, size=cfg.tournament_k)
                    pars.append(z[c[np.argmin(fit[c])]])
                child = pars[0].copy()
                if rng.random() < cfg.p_c:
                    child = np.where(rng.random(D) < 0.5, pars[0], pars[1])
                mut = rng.random(D) < cfg.p_m
                child = self.clip(child + mut * rng.normal(0.0, 1.0, D) * cfg.mut_sigma_frac * (prob.ub - prob.lb))
                nz.append(child)
                nf.append(self.f(child))
            z, fit = np.array(nz), np.array(nf)
            g = int(np.argmin(fit))
            if fit[g] < gfit:
                gfit, gbest = float(fit[g]), z[g].copy()
            hist.append(gfit)
        return gbest, gfit, np.array(hist)


class DE(Optimizer):
    """Classic DE/rand/1/bin."""
    name = "DE"

    def run(self):
        cfg, rng, prob = self.cfg, self.rng, self.prob
        P, D = cfg.pop, prob.dim
        X = self.init_population()
        FC = self.evaluate_all(X)
        g = int(np.argmin(FC))
        gbest, gfit = X[g].copy(), float(FC[g])
        hist = [gfit]
        for _ in range(self.gens):
            for i in range(P):
                r1, r2, r3 = rng.choice([k for k in range(P) if k != i], size=3, replace=False)
                vdon = X[r1] + cfg.de_F * (X[r2] - X[r3])
                mask = rng.random(D) < cfg.de_CR
                mask[rng.integers(0, D)] = True
                u = self.clip(np.where(mask, vdon, X[i]))
                fu = self.f(u)
                if fu < FC[i]:
                    X[i], FC[i] = u, fu
            g = int(np.argmin(FC))
            if FC[g] < gfit:
                gfit, gbest = float(FC[g]), X[g].copy()
            hist.append(gfit)
        return gbest, gfit, np.array(hist)


class HybridGAPSO(Optimizer):
    """Hybrid GA-PSO of the base paper (Algorithm 2): clustering seed (P/3), PSO phase, GA phase, local search."""
    name = "HYBRID"

    @staticmethod
    def per_gen(P, cfg):
        return float(P + (P - P // 2) + cfg.ls_copies)

    def run(self):
        cfg, rng, prob = self.cfg, self.rng, self.prob
        P, D = cfg.pop, prob.dim
        span = prob.ub - prob.lb
        vmax = cfg.vmax_frac * span
        z = self.init_population()
        v = rng.uniform(-1.0, 1.0, (P, D)) * vmax
        fit = self.evaluate_all(z)
        pbest, pfit = z.copy(), fit.copy()
        g = int(np.argmin(pfit))
        gbest, gfit = pbest[g].copy(), float(pfit[g])
        hist = [gfit]
        half = P // 2
        for _ in range(self.gens):
            r1, r2 = rng.random((P, D)), rng.random((P, D))
            v = cfg.omega * v + cfg.c1 * r1 * (pbest - z) + cfg.c2 * r2 * (gbest[None, :] - z)
            v = np.clip(v, -vmax, vmax)
            z = self.clip(z + v)
            fit = self.evaluate_all(z)
            better = fit < pfit
            pbest[better], pfit[better] = z[better], fit[better]
            g = int(np.argmin(pfit))
            if pfit[g] < gfit:
                gfit, gbest = float(pfit[g]), pbest[g].copy()
            order = np.argsort(fit)
            keep, worse = order[:half], order[half:]
            for idx in worse:
                p1, p2 = rng.choice(keep, size=2, replace=False)
                child = z[p1].copy()
                if rng.random() < cfg.p_c:
                    child = np.where(rng.random(D) < 0.5, z[p1], z[p2])
                mut = rng.random(D) < cfg.p_m
                z[idx] = self.clip(child + mut * rng.normal(0.0, 1.0, D) * cfg.mut_sigma_frac * span)
            for _c in range(cfg.ls_copies):
                cand = self.clip(gbest + rng.normal(0.0, 1.0, D) * cfg.ls_sigma_frac * span)
                fc = self.f(cand)
                if fc < gfit:
                    gfit, gbest = fc, cand
            fit[worse] = self.evaluate_all(z[worse])
            better = fit < pfit
            pbest[better], pfit[better] = z[better], fit[better]
            g = int(np.argmin(pfit))
            if pfit[g] < gfit:
                gfit, gbest = float(pfit[g]), pbest[g].copy()
            hist.append(gfit)
        return gbest, gfit, np.array(hist)


class HybridPaper(HybridGAPSO):
    """The base paper's hybrid exactly: P/3 individuals near the priority-weighted k-means centroids."""
    name = "HYBRID-PAPER"

    def init_population(self, frac=None, method=None):
        return Optimizer.init_population(self, 1.0 / 3.0, "kmeans")


class DDQNAdapter(Optimizer):
    """Optional DDQN baseline of the base paper (needs base_paper_hybrid_gapso.py; base model only)."""
    name = "DDQN"

    def run(self):
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import base_paper_hybrid_gapso as bp
        bcfg = bp.Config(dq_report=self.cfg.ddqn_report, area=self.cfg.area, n_uav=self.cfg.n_uav, n_users=self.cfg.n_users,
                         altitude=self.cfg.altitude, pop=self.cfg.pop, gens=self.gens)
        ev = bp.Evaluator(bcfg, bp.generate_scenario(bcfg, np.random.default_rng(0)))
        ev.sc = _to_bp_scenario(bp, self.prob.sc)
        z, j, hist = bp.DDQN(ev, bcfg, self.rng, self.cfg.pop * self.gens).run()
        self.n_eval = ev.evals
        return z, self.prob.fitness(z), hist


def _to_bp_scenario(bp, sc):
    return bp.Scenario(g=sc.g, C=sc.C, D=sc.D, alpha=sc.alpha, hotspots=sc.hotspots)


ALGOS = {"bnco": BNCO, "eco": EnhancedCraneOptimizer, "pso": PSO, "ga": GA, "de": DE, "hybrid": HybridGAPSO,
         "hybrid_paper": HybridPaper, "ddqn": DDQNAdapter}


def gens_for(cls, cfg: Config) -> int:
    if not cfg.equal_evals or cls in (BNCO, EnhancedCraneOptimizer):
        return cfg.gens
    P = cfg.pop
    return max(1, int(round((P + cfg.gens * BNCO.per_gen(P, cfg) - P) / cls.per_gen(P, cfg))))


# =============================================================================
# 8. Trials, tables, experiments
# =============================================================================
def run_trial(job) -> Dict:
    cfg, model, algos, seed = job
    sc = generate_scenario(cfg, np.random.default_rng(seed))
    Prob = BaseProblem if model == "base" else ProposedProblem
    out = {}
    for k, name in enumerate(algos):
        cls = ALGOS[name]
        prob = Prob(cfg, sc)
        opt = cls(prob, cfg, np.random.default_rng(seed * 7919 + 101 * (k + 1)), gens_for(cls, cfg))
        t0 = time.time()
        z, fb, hist = opt.run()
        dt = time.time() - t0
        m = prob.metrics(z)
        m.update(evals=float(opt.n_eval), runtime=dt)
        out[name] = dict(metrics=m, hist=hist, z=z)
    return dict(seed=seed, sc=sc, out=out)


def run_trials(cfg, model, algos, seeds, workers):
    jobs = [(cfg, model, algos, s) for s in seeds]
    res = []

    def log(i, r):
        print(f"[{model}] trial {i + 1:2d}/{len(jobs)}  " +
              "  ".join(f"{a}: {r['out'][a]['metrics']['completion']:5.1f}%" for a in algos), flush=True)

    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for i, r in enumerate(ex.map(run_trial, jobs)):
                res.append(r); log(i, r)
    else:
        for i, j in enumerate(jobs):
            r = run_trial(j); res.append(r); log(i, r)
    return res


COLS = [("fitness", "Fitness (J / F)"), ("completion", "Completion (%)"),
        ("coverage", "Coverage score (%)"), ("latency", "Avg latency (s)"),
        ("energy_dev", "Device+compute energy (J)"), ("energy_total", "Total energy (J)"),
        ("throughput", "Mean rate (Mbps)"), ("sinr_db", "Avg SINR (dB)"), ("violations", "Constraint violations"),
        ("evals", "Fitness evaluations"), ("runtime", "Runtime / trial (s)")]


def ms(res, a, key):
    v = np.array([r["out"][a]["metrics"][key] for r in res], float)
    return float(np.nanmean(v)), float(np.nanstd(v))


def print_table(res, algos, model):
    w = 28 + 19 * len(algos)
    print("\n" + "=" * w)
    print(f"Model: {model}   (mean +- std over {len(res)} trials)")
    print(f"{'Metric':<28}" + "".join(f"{a.upper():>19}" for a in algos))
    for key, name in COLS:
        print(f"{name:<28}" + "".join(f"{ms(res, a, key)[0]:>11.3f} +-{ms(res, a, key)[1]:>5.2f}" for a in algos))
    ranks = np.zeros(len(algos))
    for r in res:
        f = np.array([r["out"][a]["metrics"]["fitness"] for a in algos])
        ranks += np.argsort(np.argsort(f)) + 1
    print(f"{'Average rank (fitness)':<28}" + "".join(f"{x / len(res):>19.2f}" for x in ranks))
    print("=" * w)
    try:
        from scipy.stats import wilcoxon
        ref = "bnco" if "bnco" in algos else algos[0]
        for key in ("fitness", "completion"):
            for o in algos:
                if o == ref or len(res) < 6:
                    continue
                a = np.array([r["out"][ref]["metrics"][key] for r in res])
                b = np.array([r["out"][o]["metrics"][key] for r in res])
                if not np.allclose(a, b):
                    print(f"  Wilcoxon {key:<10} {ref.upper()} vs {o.upper():<6} p = {wilcoxon(a, b).pvalue:.2e}")
    except Exception:
        pass


def save_csv(res, algos, path):
    keys = [k for k, _ in COLS]
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["seed", "algorithm"] + keys)
        for r in res:
            for a in algos:
                w.writerow([r["seed"], a] + [r["out"][a]["metrics"][k] for k in keys])


def plot_all(res, algos, model, outdir):
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    except Exception as e:
        print("matplotlib not available:", e); return
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    for a in algos:
        ax.plot(np.array([r["out"][a]["hist"] for r in res]).mean(0), label=a.upper())
    ax.set_xlabel("Iteration"); ax.set_ylabel("Best fitness (mean)"); ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(os.path.join(outdir, f"convergence_{model}.png"), dpi=200); plt.close(fig)


def exp_init(cfg: Config, model, seeds, workers):
    """Ablation of the initialisation: plain random start vs the base paper's k-means seed vs PWCG (proposed)."""
    algos = ["bnco", "pso"]
    print(f"\nInitialisation study ({model} model, {len(seeds)} trials, seeded share {cfg.seed_fraction:.2f})")
    print(f"{'init':<8}{'algo':<6}{'best initial':>14}{'final fitness':>16}{'completion %':>16}{'coverage %':>14}")
    for m in ("random", "kmeans", "pwcg"):
        res = run_trials(replace(cfg, init_method=m), model, algos, seeds, workers)
        for a in algos:
            ini = np.mean([r["out"][a]["hist"][0] for r in res])
            f, fs = ms(res, a, "fitness"); c, cs = ms(res, a, "completion"); cv, _ = ms(res, a, "coverage")
            print(f"{m:<8}{a:<6}{ini:>14.4f}{f:>10.4f}+-{fs:<5.3f}{c:>10.1f}+-{cs:<4.1f}{cv:>14.1f}")


def exp_alg4(cfg: Config, n_draw=2000, seed=1):
    """Demonstrates the capacity flaw of Algorithm 4 (scale, THEN clip) and the corrected allocation."""
    rng = np.random.default_rng(seed)
    print("\nAlgorithm 4 capacity check  (cap = %.1f GHz, f_min = %.1f GHz, %d random priority draws per row)"
          % (cfg.f_tot / 1e9, cfg.f_min / 1e9, n_draw))
    print(f"{'tasks/UAV':>10}{'published: viol. rate':>24}{'mean overload [%]':>20}{'fixed: viol. rate':>20}{'fixed: tasks dropped':>22}")
    for n in (10, 15, 20, 25, 28, 30, 32, 35, 40):
        viol, over, fviol, dropped = 0, [], 0, 0
        for _ in range(n_draw):
            al = rng.integers(1, cfg.n_prio + 1, n).astype(float)
            s = alloc_flawed(al, cfg).sum()
            if s > cfg.f_tot * (1 + 1e-9):
                viol += 1
                over.append(100.0 * (s / cfg.f_tot - 1.0))
            f, kept = alloc_fixed(al, cfg)
            if f.sum() > cfg.f_tot * (1 + 1e-9) or np.any(f[kept] < cfg.f_min * (1 - 1e-9)) or np.any(f > cfg.f_max * (1 + 1e-9)):
                fviol += 1
            dropped += int((~kept).sum())
        print(f"{n:>10}{100.0 * viol / n_draw:>23.1f}%{(np.mean(over) if over else 0.0):>20.2f}"
              f"{100.0 * fviol / n_draw:>19.1f}%{dropped / n_draw:>22.2f}")


class _Bench:
    def __init__(self, fn, dim, lb, ub):
        self.fn, self.dim, self.evals = fn, dim, 0
        self.lb, self.ub = np.full(dim, lb), np.full(dim, ub)

    def fitness(self, z):
        self.evals += 1
        return float(self.fn(z))

    def seed_individual(self, rng):
        return self.lb + rng.random(self.dim) * (self.ub - self.lb)


def selftest():
    print("Self-test: D = 10, P = 30, 500 iterations, 10 runs (mean best value; lower is better)")
    shift = np.linspace(-30, 30, 10)
    fns = {"Sphere": lambda z: np.sum((z - shift) ** 2),
           "Rastrigin": lambda z: 10 * len(z) + np.sum((z - shift) ** 2 - 10 * np.cos(2 * np.pi * (z - shift)))}
    variants = [("bnco_literal", BNCO, False), ("bnco", BNCO, True), ("pso", PSO, True), ("de", DE, True)]
    print(f"{'function':<12}" + "".join(f"{n:>14}" for n, _, _ in variants))
    for nm, fn in fns.items():
        row = f"{nm:<12}"
        for _, cls, signed in variants:
            cfg = Config(pop=30, gens=500, signed_moves=signed)
            vals = [cls(_Bench(fn, 10, -100.0, 100.0), cfg, np.random.default_rng(s), 500).run()[1] for s in range(10)]
            row += f"{np.mean(vals):>14.3e}"
        print(row)


def main():
    warnings.simplefilter("ignore", RuntimeWarning)
    ap = argparse.ArgumentParser(description="UAV-MEC: base model + proposed random-key model, solved with BNCO and baselines")
    ap.add_argument("--model", choices=["proposed", "base", "both"], default="proposed")
    ap.add_argument("--algos", default="bnco,hybrid,pso,ga,de", help="comma list of: bnco,eco,pso,ga,de,hybrid,ddqn(base only)")
    ap.add_argument("--exp", choices=["compare", "alg4", "ef", "init"], default="compare")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--pop", type=int, default=None)
    ap.add_argument("--gens", type=int, default=None)
    ap.add_argument("--ef", type=float, default=None)
    ap.add_argument("--literal-moves", action="store_true", help="BNCO: Eqs. (4),(15) with non-negative steps exactly as printed")
    ap.add_argument("--init", choices=["random", "kmeans", "pwcg"], default=None,
                    help="initialisation of the seeded share: random | kmeans (base paper) | pwcg (proposed, default)")
    ap.add_argument("--seed-fraction", type=float, default=None, help="share of the swarm built by --init (default 1/3)")
    ap.add_argument("--equal-evals", action="store_true")
    ap.add_argument("--fix-alg4", action="store_true", help="base model: capacity-preserving CPU allocation instead of Alg. 4")
    ap.add_argument("--tmax", type=float, nargs=2, default=None, metavar=("LOW", "HIGH"), help="deadline range [s] (proposed; default 6 12)")
    ap.add_argument("--ftot", type=float, default=None, help="UAV CPU capacity [GHz]")
    ap.add_argument("--altitude", type=float, default=None)
    ap.add_argument("--out", default="results_final")
    ap.add_argument("--plots", action="store_true")
    a = ap.parse_args()

    kw = {}
    if a.pop is not None: kw["pop"] = a.pop
    if a.gens is not None: kw["gens"] = a.gens
    if a.ef is not None: kw["EF"] = a.ef
    if a.literal_moves: kw["signed_moves"] = False
    if a.seed_fraction is not None: kw["seed_fraction"] = a.seed_fraction
    if a.equal_evals: kw["equal_evals"] = True
    if a.fix_alg4: kw["fix_alg4"] = True
    if a.init is not None: kw["init_method"] = a.init
    if a.tmax is not None: kw["t_max_low"], kw["t_max_high"] = a.tmax
    if a.ftot is not None: kw["f_tot"] = a.ftot * 1e9
    if a.altitude is not None: kw["altitude"] = a.altitude
    cfg = replace(Config(), **kw) if kw else Config()

    if a.selftest:
        selftest(); return
    if a.exp == "alg4":
        exp_alg4(cfg); return
    algos = [x.strip().lower() for x in a.algos.split(",") if x.strip()]
    for x in algos:
        if x not in ALGOS:
            ap.error(f"unknown algorithm {x}")
    if "eco" in algos:
        print("NOTE: `eco` is currently identical to BNCO (extension point).")
    os.makedirs(a.out, exist_ok=True)
    seeds = [a.seed + t for t in range(a.trials)]
    models = ["base", "proposed"] if a.model == "both" else [a.model]
    print(f"P={cfg.pop} G={cfg.gens} EF={cfg.EF} trials={a.trials} algos={algos} equal_evals={cfg.equal_evals} "
          f"fix_alg4={cfg.fix_alg4} signed_moves={cfg.signed_moves} init={cfg.init_method}({cfg.seed_fraction:.2f})")
    t0 = time.time()
    for model in models:
        al = [x for x in algos if not (x == "ddqn" and model != "base")]
        if a.exp == "init":
            exp_init(cfg, model, seeds, a.workers)
            continue
        if a.exp == "ef":
            print(f"\nBNCO sensitivity to EF ({model})")
            for ef in (0.25, 0.33, 0.5, 0.67):
                res = run_trials(replace(cfg, EF=ef), model, ["bnco"], seeds, a.workers)
                print(f"  EF = {ef:4.2f}  fitness {ms(res, 'bnco', 'fitness')[0]:8.4f}  completion {ms(res, 'bnco', 'completion')[0]:5.1f}%")
            continue
        res = run_trials(cfg, model, al, seeds, a.workers)
        print_table(res, al, model)
        save_csv(res, al, os.path.join(a.out, f"results_{model}.csv"))
        if a.plots:
            plot_all(res, al, model, a.out)
    print(f"\ntotal time {time.time() - t0:.1f}s ; results in ./{a.out}/")


if __name__ == "__main__":
    main()
