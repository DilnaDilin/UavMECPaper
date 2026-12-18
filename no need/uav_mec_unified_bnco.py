#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Unified UAV-MEC benchmark
=========================
Base paper  : Irshad, Aslam, Ejaz, Phys. Commun. 79 (2026) 103307 (hybrid GA-PSO, PSO, GA, DDQN, k-means seed)
Our method  : Black-necked Crane Optimizer (BNCO, El Menbawy et al., Cluster Comput. 29:312, 2026) with the
              random-key encoding  X = [x_1,y_1,...,x_U,y_U, kappa_1..kappa_M]  (D = 2U + M).

ONE system model for ALL algorithms (this is what makes the comparison fair):
  * same scenario generator, same channel (SNR on orthogonal sub-channels), same deadline model,
  * same decoder / admission control, same CPU allocation (floor + water-filling, C5 holds by construction),
  * same fitness (--fitness proposed | base), same evaluation budget (--nfe, counted per fitness call).
What differs between methods is only (i) the optimiser and (ii) the encoding / initialisation:
  spec = algo[:opt...]   algo in {bnco, hybrid, pso, ga, ddqn, kmeans}
         opt  in {rk (random-key encoding, D=2U+M), 2u (positions only, D=2U), seed, noseed}
  defaults: bnco -> rk+seed ; hybrid -> 2u+seed ; pso, ga, ddqn -> 2u+noseed ; kmeans -> 2u
  Positions-only encodings consider tasks in a FIXED order (descending priority, --base-order).

Fixes of base-paper weaknesses implemented here
  * Alg. 4 (scale -> clip) may violate C5 -> replaced by  deadline floors + priority water-filling,
    which satisfies C2, C5 and the deadline BY CONSTRUCTION  (python this.py --exp c5check  shows the flaw).
  * the base paper gives every user the full bandwidth -> here each UAV has n_ch orthogonal sub-channels.
  * transmission energy is charged to the IoT device, not to the UAV.
  * a per-task deadline is part of the model (completion = admitted AND deadline met).
Things NOT specified in your text are marked  # ASSUMPTION.

Examples
  python uav_mec_unified_bnco.py --exp main --trials 10 --workers 4
  python uav_mec_unified_bnco.py --exp ablation --trials 30
  python uav_mec_unified_bnco.py --exp weights --trials 10
  python uav_mec_unified_bnco.py --exp sweep --param n_ch --values 8 10 12 14 --trials 10
  python uav_mec_unified_bnco.py --exp c5check
Only numpy is required (scipy: Wilcoxon tests, matplotlib: plots).
"""
from __future__ import annotations

import argparse
import csv
import math
import os
import time
import warnings
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from typing import Dict, List, Optional, Tuple

import numpy as np

C_LIGHT = 3.0e8


# =============================================================================
# 1. Configuration
# =============================================================================
@dataclass
class Cfg:
    # ---- scenario (Table 3 of the base paper) ----
    A: float = 500.0
    U: int = 5
    M: int = 60
    Hs: int = 5
    hs_dmin: float = 120.0
    hs_sigma: float = 50.0
    H: float = 100.0
    theta_deg: float = 70.0
    C_min: float = 1.6e7
    C_max: float = 1.6e9
    D_min: float = 81_920.0
    D_max: float = 8_192_000.0
    L: int = 5
    # ---- radio (ASSUMPTION: uplink SNR on orthogonal sub-channels; device transmit power) ----
    p_tx: float = 0.2                # IoT device transmit power [W]
    B: float = 10e6                  # UAV bandwidth [Hz]
    n_ch: int = 12                   # orthogonal sub-channels per UAV  (max admitted tasks per UAV)
    fc: float = 2.4e9
    N0: float = 1e-20
    alpha_pl: float = 2.0
    gamma_min_db: float = -5.0
    # ---- computing ----
    f_min: float = 1e8
    f_max: float = 2e9
    F_max: float = 3e9               # per-UAV CPU capacity
    k1: float = 1e-27
    use_waterfill: bool = True       # distribute residual CPU in proportion to priority (else minimal floors)
    # ---- deadline (ASSUMPTION; not in the base paper) ----
    deadline_mode: str = "priority"  # "priority" | "uniform" | "none"
    dl_min: float = 3.0              # [s] tightest deadline (priority L in "priority" mode)
    dl_max: float = 6.0              # [s] loosest deadline  (priority 1)
    # ---- UAV energy (ASSUMPTION; depot, speeds and powers are not given in the text) ----
    P_hov: float = 1000.0            # hover power [W]       (base paper: P_0)
    P_fly: float = 500.0             # flight power [W]
    v_uav: float = 20.0              # flight speed [m/s]
    T_op: float = 1.0                # service interval [s]
    depot_frac: Tuple[float, float] = (0.5, 0.5)   # depot position as a fraction of A
    # ---- proposed fitness  F = w_svc F_svc + w_pri F_pri + w_L Lhat + w_E Ehat + w_gap F_gap ----
    w: Tuple[float, float, float, float, float] = (0.35, 0.30, 0.10, 0.10, 0.15)
    L0: float = 6.0                  # reference latency [s]  (keep >= max deadline so that Lhat <= 1)
    E0: float = 1000.0               # reference energy per completed task [J]
    # ---- base-paper fitness  J = w1 F1/phi1 + w2 F2/phi2 + w3 F3 (used when fitness == "base") ----
    base_w: Tuple[float, float, float] = (0.5, 0.3, 0.2)
    phi1: float = 1e3
    phi2: float = 1e2
    fitness: str = "proposed"        # "proposed" | "base"
    base_order: str = "priority"     # task order for positions-only encodings: "priority" | "index"
    # ---- search budget ----
    nfe: int = 3000                  # fitness evaluations per run (identical for every method)
    P: int = 30                      # population size
    # PSO / GA / hybrid (base paper)
    omega: float = 0.7
    c1: float = 1.5
    c2: float = 1.5
    pc: float = 0.8
    pm: float = 0.15
    vmax: float = 0.2                # in normalised units (= A/5)
    mut_sigma: float = 0.05          # (= 0.05 A)
    ls_sigma: float = 0.02           # (= 0.02 A)
    n_local: int = 3
    n_elite: int = 2
    tourn_k: int = 3
    # seeding (priority-weighted k-means)
    seed_fraction: float = 1.0 / 3.0
    seed_noise: float = 0.02         # normalised
    kmeans_iters: int = 25
    seed_keys: bool = True           # ASSUMPTION: seeded individuals get priority-biased random keys
    key_noise: float = 0.10
    # BNCO
    EF: float = 0.5
    bnco_mut_frac: float = 0.20
    levy_s: float = 0.01
    levy_tau: float = 1.5
    bnco_signed: bool = False        # False = exactly Eq. (4)/(15) of BNCO (|x_r1-x_r2| >= 0, only +steps)
    # DDQN (all ASSUMPTIONS)
    dq_grid: int = 20
    dq_episode: int = 30
    dq_hidden: int = 64
    dq_lr: float = 1e-3
    dq_gamma: float = 0.95
    dq_batch: int = 32
    dq_buffer: int = 5000
    dq_sync: int = 100
    dq_eps_end: float = 0.05
    dq_reward_scale: float = 5.0
    dq_report: str = "best"          # "best" (best state seen) | "final" (greedy roll-out)

    @property
    def R_ant(self) -> float:
        return self.H * math.tan(math.radians(self.theta_deg) / 2.0)

    @property
    def B_sub(self) -> float:
        return self.B / self.n_ch

    @property
    def gamma_min(self) -> float:
        return 10.0 ** (self.gamma_min_db / 10.0)


# =============================================================================
# 2. Scenario (Algorithm 1 of the base paper + deadlines)
# =============================================================================
@dataclass
class Scenario:
    w: np.ndarray      # (M,2) task positions
    C: np.ndarray      # cycles
    D: np.ndarray      # bits
    p: np.ndarray      # priority 1..L (larger = more urgent)
    Tmax: np.ndarray   # deadline [s]
    hotspots: np.ndarray


def generate_scenario(cfg: Cfg, rng: np.random.Generator) -> Scenario:
    hot, tries, dmin = [], 0, cfg.hs_dmin
    while len(hot) < cfg.Hs:
        h = rng.uniform(0, cfg.A, 2)
        if all(np.linalg.norm(h - o) >= dmin for o in hot):
            hot.append(h)
        tries += 1
        if tries > 20000:
            dmin *= 0.9
            tries = 0
    hot = np.array(hot)
    k = rng.integers(0, cfg.Hs, cfg.M)
    w = np.clip(hot[k] + rng.normal(0, cfg.hs_sigma, (cfg.M, 2)), 0, cfg.A)
    p = rng.integers(1, cfg.L + 1, cfg.M).astype(float)
    C = rng.uniform(cfg.C_min, cfg.C_max, cfg.M)
    D = rng.uniform(cfg.D_min, cfg.D_max, cfg.M)
    if cfg.deadline_mode == "priority":
        Tmax = cfg.dl_max - (cfg.dl_max - cfg.dl_min) * (p - 1) / max(cfg.L - 1, 1)
    elif cfg.deadline_mode == "uniform":
        Tmax = rng.uniform(cfg.dl_min, cfg.dl_max, cfg.M)
    else:
        Tmax = np.full(cfg.M, np.inf)
    return Scenario(w, C, D, p, Tmax, hot)


# =============================================================================
# 3. CPU allocation
# =============================================================================
def alg4_scale_clip(alpha: np.ndarray, cfg: Cfg) -> np.ndarray:
    """Algorithm 4 of the base paper, Eq. (19): proportional shares, scale down, THEN clip.  (kept for the C5 check)"""
    rho = alpha / alpha.sum()
    f = cfg.f_min + (cfg.f_max - cfg.f_min) * rho
    if f.sum() > cfg.F_max:
        f = f * (cfg.F_max / f.sum())
    return np.clip(f, cfg.f_min, cfg.f_max)


def waterfill(f0: np.ndarray, p: np.ndarray, f_max: float, F_max: float) -> np.ndarray:
    """Start from the feasible floors f0 (sum(f0) <= F_max, f0 <= f_max) and share the residual capacity in
    proportion to the priorities p; tasks that hit f_max are frozen and their excess is re-distributed.
    The result keeps f0 <= f <= f_max and sum(f) <= F_max, i.e. C2, C5 and the deadline hold by construction."""
    f = f0.astype(float).copy()
    active = np.ones(len(f), bool)
    resid = F_max - f.sum()
    tol = 1e-9 * F_max
    while resid > tol and active.any():
        idx = np.flatnonzero(active)
        newf = f[idx] + resid * p[idx] / p[idx].sum()
        over = newf > f_max
        if not over.any():
            f[idx] = newf
            break
        cap = idx[over]
        resid -= float((f_max - f[cap]).sum())
        f[cap] = f_max
        active[cap] = False
    return f


# =============================================================================
# 4. Problem: encoding, decoder, system model, fitness
# =============================================================================
class Problem:
    """z in [0,1]^dim ; z[:2U] = UAV (x,y)/A ; optional z[2U:] = random keys kappa_j (ascending = consideration order)."""

    def __init__(self, cfg: Cfg, sc: Scenario, use_keys: bool):
        self.cfg, self.sc, self.keys = cfg, sc, use_keys
        self.dim = 2 * cfg.U + (cfg.M if use_keys else 0)
        self.pl_const = (4 * math.pi * cfg.fc / C_LIGHT) ** 2
        self.noise = cfg.N0 * cfg.B_sub
        # effective coverage radius R_eff = min(antenna radius, SNR radius)
        d_max = (cfg.p_tx / (self.pl_const * self.noise * cfg.gamma_min)) ** (1.0 / cfg.alpha_pl)
        self.R_snr = math.sqrt(max(d_max ** 2 - cfg.H ** 2, 0.0))
        self.R_eff = min(cfg.R_ant, self.R_snr)
        self.diag = cfg.A * math.sqrt(2.0)
        self.depot = np.array(cfg.depot_frac) * cfg.A
        self.idx = np.arange(cfg.M)
        self.fixed_order = (np.lexsort((self.idx, -sc.p)) if cfg.base_order == "priority" else self.idx.copy())
        self.nfe = 0

    # ---------------------------------------------------------------- decoder
    def decode(self, z: np.ndarray) -> Dict:
        cfg, sc = self.cfg, self.sc
        U, M = cfg.U, cfg.M
        pos = np.clip(z[:2 * U], 0.0, 1.0).reshape(U, 2) * cfg.A
        dxy2 = ((pos[:, None, :] - sc.w[None, :, :]) ** 2).sum(-1)
        rho = np.sqrt(dxy2)                                              # horizontal distance
        d2 = dxy2 + cfg.H ** 2
        snr = cfg.p_tx / (self.pl_const * d2 ** (cfg.alpha_pl / 2.0) * self.noise)
        rate = cfg.B_sub * np.log2(1.0 + snr)
        t_up = sc.D[None, :] / rate
        slack = sc.Tmax[None, :] - t_up                                  # time left for computing
        with np.errstate(divide="ignore", invalid="ignore"):
            f_req = np.where(slack > 0, sc.C[None, :] / slack, np.inf)   # CPU needed to meet the deadline
        f0 = np.maximum(cfg.f_min, f_req)                                # floor allocation
        feas = (rho <= self.R_eff) & (snr >= cfg.gamma_min) & (f0 <= cfg.f_max)
        # task consideration order
        order = np.argsort(z[2 * U:], kind="stable") if self.keys else self.fixed_order
        # preferred UAV of each task = nearest eligible one
        pref = np.argsort(np.where(feas, rho, np.inf), axis=0, kind="stable").T.tolist()   # (M, U)
        nel = feas.sum(0).tolist()
        f0l = f0.T.tolist()
        n_used, load, owner, ffl = [0] * U, [0.0] * U, [-1] * M, [0.0] * M
        cap = cfg.F_max * (1 + 1e-12)
        for j in order.tolist():                                          # sequential admission control
            pj, fj0 = pref[j], f0l[j]
            for k in range(nel[j]):
                u = pj[k]
                if n_used[u] < cfg.n_ch and load[u] + fj0[u] <= cap:
                    owner[j], ffl[j] = u, fj0[u]
                    n_used[u] += 1
                    load[u] += fj0[u]
                    break
        owner = np.array(owner)
        f = np.array(ffl)
        if cfg.use_waterfill:
            for u in range(U):
                m = np.flatnonzero(owner == u)
                if m.size:
                    f[m] = waterfill(f[m], sc.p[m], cfg.f_max, cfg.F_max)
        ok = owner >= 0
        r_own = rate[np.where(ok, owner, 0), self.idx]
        f_safe = np.where(ok, f, 1.0)
        T = sc.D / r_own + sc.C / f_safe
        E_off = cfg.p_tx * sc.D / r_own                                   # device transmission energy
        E_comp = cfg.k1 * sc.C * f_safe ** 2
        return dict(pos=pos, rho=rho, owner=owner, f=f, ok=ok, T=T, E_off=E_off, E_comp=E_comp,
                    load=np.array(load), n_used=np.array(n_used), snr=snr, r_own=r_own)

    # ---------------------------------------------------------------- fitness
    def evaluate(self, z: np.ndarray, detail: bool = False):
        self.nfe += 0 if detail else 1
        cfg, sc = self.cfg, self.sc
        M, U = cfg.M, cfg.U
        d = self.decode(z)
        ok, T = d["ok"], d["T"]
        n_comp = int(ok.sum())
        p_comp = float(sc.p[ok].sum())
        E_dev = float((d["E_off"] + d["E_comp"])[ok].sum())               # offload + computation
        E_fly = cfg.P_fly * float(np.linalg.norm(d["pos"] - self.depot, axis=1).sum()) / cfg.v_uav
        E_hov = U * cfg.P_hov * cfg.T_op
        E_tot = E_dev + E_fly + E_hov
        if cfg.fitness == "proposed":
            F_svc = (M - n_comp) / M
            F_pri = 1.0 - p_comp / float(sc.p.sum())
            if n_comp > 0:
                L_hat = min(1.0, float((sc.p[ok] * T[ok]).sum() / p_comp) / cfg.L0)
                e_bar = E_tot / n_comp
                E_hat = e_bar / (e_bar + cfg.E0)
            else:
                L_hat, E_hat = 1.0, 1.0                                    # worst values (limit cases)
            F_gap = float(np.maximum(d["rho"].min(0) - self.R_eff, 0.0).sum()) / (M * self.diag)
            terms = np.array([F_svc, F_pri, L_hat, E_hat, F_gap])
            F = float(np.dot(cfg.w, terms))
        else:                                                              # base-paper objective J (same decoder)
            terms = np.array([float(T[ok].sum()), E_dev, float(M - n_comp)])
            F = float(cfg.base_w[0] * terms[0] / cfg.phi1 + cfg.base_w[1] * terms[1] / cfg.phi2
                      + cfg.base_w[2] * terms[2])
        if not detail:
            return F
        w = np.array(cfg.w if cfg.fitness == "proposed" else cfg.base_w)
        contrib = w * terms if cfg.fitness == "proposed" else np.array(
            [cfg.base_w[0] * terms[0] / cfg.phi1, cfg.base_w[1] * terms[1] / cfg.phi2, cfg.base_w[2] * terms[2]])
        return dict(F=F, terms=terms, contrib=contrib,
                    completion=100.0 * n_comp / M, wcompletion=100.0 * p_comp / float(sc.p.sum()),
                    coverage=100.0 * float((d["rho"].min(0) <= self.R_eff).mean()),
                    latency=float(T[ok].mean()) if n_comp else float("nan"),
                    slack=float((sc.Tmax - T)[ok].mean()) if n_comp and np.isfinite(sc.Tmax).all() else float("nan"),
                    E_tot_kJ=E_tot / 1e3, E_dev=E_dev, E_per_task=E_tot / n_comp if n_comp else float("nan"),
                    cpu_util=100.0 * float(d["load"].mean() / cfg.F_max),
                    slot_util=100.0 * float(d["n_used"].mean() / cfg.n_ch),
                    c5_viol=int((d["load"] > cfg.F_max * (1 + 1e-9)).sum()),
                    dl_viol=int((ok & (T > sc.Tmax + 1e-9)).sum()))


# =============================================================================
# 5. Priority-weighted k-means (base paper Eq. 15) and population initialisation
# =============================================================================
def weighted_kmeans(w, p, k, rng, iters=25):
    M = w.shape[0]
    cent = w[rng.choice(M, size=k, replace=False)].copy()
    lab = -np.ones(M, int)
    for _ in range(iters):
        new_lab = ((w[:, None, :] - cent[None]) ** 2).sum(-1).argmin(1)
        if np.array_equal(new_lab, lab):
            break
        lab = new_lab
        for i in range(k):
            m = lab == i
            cent[i] = (p[m, None] * w[m]).sum(0) / p[m].sum() if m.any() else w[rng.integers(0, M)]
    return cent


def init_population(prob: Problem, rng, seeded: bool) -> np.ndarray:
    cfg, U, M = prob.cfg, prob.cfg.U, prob.cfg.M
    pop = rng.random((cfg.P, prob.dim))
    if seeded:
        cen = (weighted_kmeans(prob.sc.w, prob.sc.p, U, rng, cfg.kmeans_iters) / cfg.A).ravel()
        n = int(round(cfg.seed_fraction * cfg.P))
        pop[:n, :2 * U] = np.clip(cen[None, :] + rng.normal(0, cfg.seed_noise, (n, 2 * U)), 0, 1)
        if prob.keys and cfg.seed_keys:                  # high priority -> small key -> considered first
            base = 1.0 - (prob.sc.p - 1) / max(cfg.L - 1, 1)
            pop[:n, 2 * U:] = np.clip(0.1 + 0.8 * base[None, :] + rng.normal(0, cfg.key_noise, (n, M)), 0, 1)
    return pop


def _fit_all(prob, X):
    return np.array([prob.evaluate(x) for x in X])


# =============================================================================
# 6. Optimisers (all run for the same number of fitness evaluations)
# =============================================================================
def run_kmeans(prob, rng, seeded=True, budget=None):
    cfg, U = prob.cfg, prob.cfg.U
    z = np.zeros(prob.dim)
    z[:2 * U] = (weighted_kmeans(prob.sc.w, prob.sc.p, U, rng, cfg.kmeans_iters) / cfg.A).ravel()
    if prob.keys:
        z[2 * U:] = 1.0 - (prob.sc.p - 1) / max(cfg.L - 1, 1)
    f = prob.evaluate(z)
    return z, [(prob.nfe, f)]


def run_pso(prob, rng, seeded=False, budget=None):
    cfg = prob.cfg
    budget = budget or cfg.nfe
    P, D = cfg.P, prob.dim
    z = init_population(prob, rng, seeded)
    v = rng.uniform(-0.1, 0.1, z.shape)
    fit = _fit_all(prob, z)
    pb, pf = z.copy(), fit.copy()
    g = pf.argmin()
    gb, gf = pb[g].copy(), pf[g]
    tr = [(prob.nfe, gf)]
    for _ in range(max(0, (budget - prob.nfe) // P)):
        r1, r2 = rng.random(z.shape), rng.random(z.shape)
        v = np.clip(cfg.omega * v + cfg.c1 * r1 * (pb - z) + cfg.c2 * r2 * (gb[None] - z), -cfg.vmax, cfg.vmax)
        z = np.clip(z + v, 0, 1)
        fit = _fit_all(prob, z)
        b = fit < pf
        pb[b], pf[b] = z[b], fit[b]
        g = pf.argmin()
        if pf[g] < gf:
            gb, gf = pb[g].copy(), pf[g]
        tr.append((prob.nfe, gf))
    return gb, tr


def run_ga(prob, rng, seeded=False, budget=None):
    cfg = prob.cfg
    budget = budget or cfg.nfe
    P, D = cfg.P, prob.dim
    z = init_population(prob, rng, seeded)
    fit = _fit_all(prob, z)
    n_child = P - cfg.n_elite
    tr = [(prob.nfe, fit.min())]
    for _ in range(max(0, (budget - prob.nfe) // n_child)):
        o = np.argsort(fit)
        z, fit = z[o], fit[o]
        elite, ef = z[:cfg.n_elite].copy(), fit[:cfg.n_elite].copy()

        def tour(n):
            c = rng.integers(0, P, (n, cfg.tourn_k))
            return c[np.arange(n), fit[c].argmin(1)]

        p1, p2 = z[tour(n_child)], z[tour(n_child)]
        cx = (rng.random(n_child) < cfg.pc)[:, None] & (rng.random((n_child, D)) < 0.5)
        ch = np.where(cx, p2, p1)
        mu = rng.random((n_child, D)) < cfg.pm
        ch = np.clip(ch + mu * rng.normal(0, cfg.mut_sigma, (n_child, D)), 0, 1)
        cf = _fit_all(prob, ch)
        z, fit = np.vstack([elite, ch]), np.concatenate([ef, cf])
        tr.append((prob.nfe, fit.min()))
    return z[fit.argmin()].copy(), tr


def run_hybrid(prob, rng, seeded=True, budget=None):
    """Base paper Algorithm 2: PSO phase -> GA regeneration of the worse half -> local search around gbest."""
    cfg = prob.cfg
    budget = budget or cfg.nfe
    P, D = cfg.P, prob.dim
    half, n_new = P // 2, P - P // 2
    z = init_population(prob, rng, seeded)
    v = rng.uniform(-0.1, 0.1, z.shape)
    fit = _fit_all(prob, z)
    pb, pf = z.copy(), fit.copy()
    g = pf.argmin()
    gb, gf = pb[g].copy(), pf[g]
    tr = [(prob.nfe, gf)]
    per_gen = P + n_new + cfg.n_local
    for _ in range(max(0, (budget - prob.nfe) // per_gen)):
        r1, r2 = rng.random(z.shape), rng.random(z.shape)
        v = np.clip(cfg.omega * v + cfg.c1 * r1 * (pb - z) + cfg.c2 * r2 * (gb[None] - z), -cfg.vmax, cfg.vmax)
        z = np.clip(z + v, 0, 1)
        fit = _fit_all(prob, z)
        b = fit < pf
        pb[b], pf[b] = z[b], fit[b]
        o = np.argsort(fit)
        z, v, fit, pb, pf = z[o], v[o], fit[o], pb[o], pf[o]
        p1, p2 = z[rng.integers(0, half, n_new)], z[rng.integers(0, half, n_new)]
        cx = (rng.random(n_new) < cfg.pc)[:, None] & (rng.random((n_new, D)) < 0.5)
        ch = np.where(cx, p2, p1)
        mu = rng.random((n_new, D)) < cfg.pm
        ch = np.clip(ch + mu * rng.normal(0, cfg.mut_sigma, (n_new, D)), 0, 1)
        cf = _fit_all(prob, ch)
        z[half:], fit[half:], pb[half:], pf[half:], v[half:] = ch, cf, ch, cf, 0.0   # ASSUMPTION: reset new ones
        g = pf.argmin()
        if pf[g] < gf:
            gb, gf = pb[g].copy(), pf[g]
        for _ in range(cfg.n_local):
            cand = np.clip(gb + rng.normal(0, cfg.ls_sigma, D), 0, 1)
            fc = prob.evaluate(cand)
            if fc < gf:
                gb, gf = cand, fc
        tr.append((prob.nfe, gf))
    return gb, tr


def _levy_sigma(tau: float) -> float:
    return (math.gamma(1 + tau) * math.sin(math.pi * tau / 2)
            / (tau * math.gamma((1 + tau) / 2) * 2 ** ((tau - 1) / 2))) ** (1.0 / tau)       # Eq. (10)


def run_bnco(prob, rng, seeded=True, budget=None):
    """Black-necked Crane Optimizer, Eqs. (1)-(16), Algorithm 1 (agents are updated sequentially, greedy acceptance).
    Cost per iteration = S (foraging) + S (migration) + ceil(0.2 S) (mutation) fitness calls, so T_max is derived
    from the common evaluation budget."""
    cfg = prob.cfg
    budget = budget or cfg.nfe
    S, D = cfg.P, prob.dim
    n_worst = max(1, math.ceil(cfg.bnco_mut_frac * S))
    T = max(1, (budget - S) // (2 * S + n_worst))
    sig = _levy_sigma(cfg.levy_tau)
    X = init_population(prob, rng, seeded)                     # Eq. (1) when seeded=False
    fit = _fit_all(prob, X)
    b = fit.argmin()
    xb, fb = X[b].copy(), fit[b]
    tr = [(prob.nfe, fb)]

    def try_move(i, new):
        new = np.clip(new, 0.0, 1.0)
        f = prob.evaluate(new)
        if f < fit[i]:                                         # Eqs. (5), (7), (13), (16)
            X[i], fit[i] = new, f

    for t in range(1, T + 1):
        CF = (1.0 - t / T) ** (2.0 * t / T)                    # Eq. (8)
        for i in range(S):
            # ---- foraging ----
            if t <= cfg.EF * T:                                # searching for prey, Eq. (4)
                r1, r2 = rng.choice(S, 2, replace=False)
                diff = (X[r1] - X[r2]) if cfg.bnco_signed else np.abs(X[r1] - X[r2])
                new = X[i] + diff * rng.random(D)
            else:                                              # pouncing on prey, Eq. (6)
                mu, v = rng.random(D), np.maximum(rng.random(D), 1e-12)
                WL = 0.5 * cfg.levy_s * mu * sig / v ** (1.0 / cfg.levy_tau)           # Eq. (9)
                new = xb + X[i] * CF * WL
            try_move(i, new)
            # ---- migration, Eqs. (11)-(13); leader = best crane so far ----
            r = rng.integers(S)
            cau = rng.standard_cauchy(D)
            if fit[i] < fit[r]:
                new = X[i] + (X[i] - xb) * cau                                         # C1
            else:
                n = 2.0 * math.sin(rng.random() + math.pi / 2.0)                       # Eq. (12)
                new = X[i] + (xb - n * X[i]) * cau                                     # C2
            try_move(i, new)
            if fit[i] < fb:
                xb, fb = X[i].copy(), fit[i]
        # ---- mutation of the worst 20 %, Eqs. (15)-(16) ----
        for i in np.argsort(fit)[-n_worst:]:
            step = 0.1 * rng.random(D)
            if cfg.bnco_signed:
                step = 0.1 * (2 * rng.random(D) - 1)
            try_move(i, X[i] + step)
            if fit[i] < fb:
                xb, fb = X[i].copy(), fit[i]
        tr.append((prob.nfe, fb))
    return xb, tr


# ---------------- DDQN baseline (numpy MLP; the base paper gives no details) ----------------
class _MLP:
    def __init__(self, sizes, rng, lr):
        self.W = [rng.normal(0, math.sqrt(2.0 / a), (a, b)) for a, b in zip(sizes[:-1], sizes[1:])]
        self.b = [np.zeros(b) for b in sizes[1:]]
        self.mW = [np.zeros_like(w) for w in self.W]; self.vW = [np.zeros_like(w) for w in self.W]
        self.mb = [np.zeros_like(b) for b in self.b]; self.vb = [np.zeros_like(b) for b in self.b]
        self.lr, self.t = lr, 0

    def forward(self, x):
        acts = [x]
        for l in range(len(self.W)):
            x = x @ self.W[l] + self.b[l]
            if l < len(self.W) - 1:
                x = np.maximum(x, 0.0)
            acts.append(x)
        return acts

    def fit(self, x, a, y):
        acts = self.forward(x)
        n = len(x)
        d = np.zeros_like(acts[-1])
        d[np.arange(n), a] = 2.0 * (acts[-1][np.arange(n), a] - y) / n
        self.t += 1
        for l in reversed(range(len(self.W))):
            gW, gb = acts[l].T @ d, d.sum(0)
            if l > 0:
                d = (d @ self.W[l].T) * (acts[l] > 0)
            for P_, g_, m, v in ((self.W, gW, self.mW, self.vW), (self.b, gb, self.mb, self.vb)):
                m[l] = 0.9 * m[l] + 0.1 * g_
                v[l] = 0.999 * v[l] + 0.001 * g_ ** 2
                P_[l] = P_[l] - self.lr * (m[l] / (1 - 0.9 ** self.t)) / (np.sqrt(v[l] / (1 - 0.999 ** self.t)) + 1e-8)

    def copy_from(self, o):
        self.W = [w.copy() for w in o.W]
        self.b = [b.copy() for b in o.b]


def run_ddqn(prob, rng, seeded=False, budget=None):
    cfg = prob.cfg
    assert not prob.keys, "DDQN only supports the positions-only encoding"
    budget = budget or cfg.nfe
    N, G = cfg.U, cfg.dq_grid
    nA = 5 * N
    net, tgt = _MLP([2 * N, cfg.dq_hidden, cfg.dq_hidden, nA], rng, cfg.dq_lr), _MLP([2 * N, cfg.dq_hidden, cfg.dq_hidden, nA], rng, cfg.dq_lr)
    tgt.copy_from(net)
    cap = cfg.dq_buffer
    bS, bS2, bA, bR, bD = np.zeros((cap, 2 * N)), np.zeros((cap, 2 * N)), np.zeros(cap, int), np.zeros(cap), np.zeros(cap)
    nb, ptr = 0, 0
    mv = np.array([[0, 0], [1, 0], [-1, 0], [0, 1], [0, -1]])

    def step(pos, a):
        new = pos.copy()
        u, m = divmod(int(a), 5)
        new[u] = np.clip(new[u] + mv[m], 0, G)
        return new

    fz = lambda pos: (pos / G).reshape(-1)
    best, best_z, tr, t = float("inf"), None, [], 0
    eps_steps = max(1, int(0.7 * budget))
    while prob.nfe < budget:
        pos = rng.integers(0, G + 1, (N, 2))
        s, jprev = fz(pos), prob.evaluate(fz(pos))
        for k in range(cfg.dq_episode):
            if prob.nfe >= budget:
                break
            eps = max(cfg.dq_eps_end, 1.0 - (1.0 - cfg.dq_eps_end) * t / eps_steps)
            a = int(rng.integers(nA)) if rng.random() < eps else int(np.argmax(net.forward(s[None])[-1][0]))
            pos2 = step(pos, a)
            jn = prob.evaluate(fz(pos2))
            s2 = fz(pos2)
            bS[ptr], bA[ptr], bR[ptr], bS2[ptr], bD[ptr] = s, a, cfg.dq_reward_scale * (jprev - jn), s2, float(k == cfg.dq_episode - 1)
            ptr, nb = (ptr + 1) % cap, min(nb + 1, cap)
            if nb >= 2 * cfg.dq_batch:
                ix = rng.integers(0, nb, cfg.dq_batch)
                a_star = net.forward(bS2[ix])[-1].argmax(1)
                qn = tgt.forward(bS2[ix])[-1][np.arange(cfg.dq_batch), a_star]
                net.fit(bS[ix], bA[ix], bR[ix] + cfg.dq_gamma * (1 - bD[ix]) * qn)
            t += 1
            if t % cfg.dq_sync == 0:
                tgt.copy_from(net)
            if jn < best:
                best, best_z = jn, fz(pos2).copy()
            if t % cfg.P == 0:
                tr.append((prob.nfe, best))
            pos, s, jprev = pos2, s2, jn
    if cfg.dq_report == "final":
        pos = rng.integers(0, G + 1, (N, 2))
        for _ in range(cfg.dq_episode):
            pos = step(pos, int(np.argmax(net.forward(fz(pos)[None])[-1][0])))
        return fz(pos), tr
    tr.append((prob.nfe, best))
    return best_z, tr


ALGOS = {"bnco": run_bnco, "hybrid": run_hybrid, "pso": run_pso, "ga": run_ga, "ddqn": run_ddqn, "kmeans": run_kmeans}
DEFAULTS = {"bnco": (True, True), "hybrid": (False, True), "pso": (False, False), "ga": (False, False),
            "ddqn": (False, False), "kmeans": (False, True)}          # (random keys?, seeded?)


def parse_spec(spec: str):
    parts = spec.split(":")
    algo = parts[0]
    keys, seeded = DEFAULTS[algo]
    for o in parts[1:]:
        if o == "rk": keys = True
        elif o == "2u": keys = False
        elif o == "seed": seeded = True
        elif o == "noseed": seeded = False
        else: raise ValueError(f"unknown option {o} in {spec}")
    return algo, keys, seeded


# =============================================================================
# 7. Self-checks
# =============================================================================
def selfcheck(cfg: Cfg, n: int = 300, seed: int = 123):
    rng = np.random.default_rng(seed)
    bad = 0
    for _ in range(n):
        sc = generate_scenario(cfg, rng)
        for keys in (False, True):
            prob = Problem(cfg, sc, keys)
            z = rng.random(prob.dim)
            m = prob.evaluate(z, detail=True)
            d = prob.decode(z)
            ok = d["ok"]
            if m["c5_viol"] or m["dl_viol"]:
                bad += 1
            if ok.any():
                if (d["f"][ok] < cfg.f_min - 1) .any() or (d["f"][ok] > cfg.f_max + 1).any():
                    bad += 1
                if (d["rho"][d["owner"][ok], np.flatnonzero(ok)] > prob.R_eff + 1e-9).any():
                    bad += 1
            if (d["n_used"] > cfg.n_ch).any():
                bad += 1
    print(f"selfcheck: {n} random scenarios x 2 encodings -> {'OK (C1-C6 always satisfied)' if bad == 0 else f'{bad} VIOLATIONS'}")
    return bad == 0


def c5_check(cfg: Cfg, trials: int = 20000, seed: int = 0):
    print("\nC5 feasibility of the base-paper Algorithm 4 (scale -> clip)")
    alpha = np.array([1.0] * 29 + [5.0])
    f = alg4_scale_clip(alpha, cfg)
    print(f"  counterexample: 30 tasks on one UAV (29 x priority 1, 1 x priority 5)")
    print(f"    sum of Eq.(19) shares   = {(cfg.f_min + (cfg.f_max - cfg.f_min) * alpha / alpha.sum()).sum():.4e} Hz")
    print(f"    after scaling           = {cfg.F_max:.4e} Hz  (= F_max)")
    print(f"    after clipping to f_min = {f.sum():.4e} Hz  > F_max = {cfg.F_max:.1e}  -> C5 VIOLATED by {100 * (f.sum() / cfg.F_max - 1):.1f} %")
    rng = np.random.default_rng(seed)
    viol, tot = 0, 0
    for _ in range(trials):
        n = int(rng.integers(12, 31))
        a = rng.integers(1, cfg.L + 1, n).astype(float)
        viol += alg4_scale_clip(a, cfg).sum() > cfg.F_max * (1 + 1e-9)
        tot += 1
    print(f"  random loads (12..30 tasks, random priorities): Algorithm 4 violates C5 in {100 * viol / tot:.1f} % of {tot} cases")
    worst = 0.0
    for _ in range(trials):
        n = int(rng.integers(1, 31))
        a = rng.integers(1, cfg.L + 1, n).astype(float)
        ff = waterfill(np.full(n, cfg.f_min), a, cfg.f_max, cfg.F_max)
        worst = max(worst, ff.sum() / cfg.F_max)
    print(f"  floor + water-filling: max total / F_max over {trials} random loads = {worst:.6f}  (<= 1, C2/C5 hold)")
    print("  note: if n * f_min > F_max (n >= 31) NO allocation is feasible -> admission control is required (decoder does it).")


# =============================================================================
# 8. Experiments
# =============================================================================
def run_trial(args):
    cfg, seed, specs = args
    sc = generate_scenario(cfg, np.random.default_rng(seed))
    out = {}
    for k, spec in enumerate(specs):
        algo, keys, seeded = parse_spec(spec)
        prob = Problem(cfg, sc, keys)
        rng = np.random.default_rng([seed, k + 1])
        t0 = time.time()
        z, tr = ALGOS[algo](prob, rng, seeded=seeded, budget=cfg.nfe)
        rt = time.time() - t0
        n = prob.nfe
        m = prob.evaluate(z, detail=True)
        m["nfe"], m["runtime"] = n, rt
        out[spec] = dict(m=m, trace=np.array(tr), z=z)
    return dict(seed=seed, sc=sc, out=out)


def run_trials(cfg, specs, seeds, workers=1, tag=""):
    jobs = [(cfg, s, specs) for s in seeds]
    res = []
    it = ProcessPoolExecutor(max_workers=workers).map(run_trial, jobs) if workers > 1 else map(run_trial, jobs)
    for i, r in enumerate(it):
        res.append(r)
        print(f"{tag}trial {i + 1}/{len(jobs)}  " + "  ".join(f"{s}:{r['out'][s]['m']['completion']:.0f}%" for s in specs), end="\r", flush=True)
    print(" " * 100, end="\r")
    return res


ROWS = [("F", "fitness (lower is better)"), ("completion", "completion rate (%)"), ("wcompletion", "priority-weighted completion (%)"),
        ("coverage", "coverage (%)"), ("latency", "mean latency (s)"), ("slack", "mean deadline slack (s)"),
        ("E_tot_kJ", "total energy (kJ)"), ("E_per_task", "energy per completed task (J)"),
        ("cpu_util", "CPU utilisation (%)"), ("slot_util", "sub-channel utilisation (%)"), ("nfe", "fitness evaluations"),
        ("runtime", "run time (s)")]
TERM_NAMES = {"proposed": ["svc", "pri", "lat", "ene", "gap"], "base": ["F1", "F2", "F3"]}


def stat(res, spec, key):
    a = np.array([r["out"][spec]["m"][key] for r in res], float)
    return float(np.nanmean(a)), float(np.nanstd(a, ddof=1)) if len(a) > 1 else 0.0


def print_table(res, specs, cfg, title):
    W = 17
    print("\n" + "=" * (34 + W * len(specs)))
    print(title)
    print(f"{'':34}" + "".join(f"{s:>{W}}" for s in specs))
    for key, name in ROWS:
        row = f"{name:34}"
        for s in specs:
            mu, sd = stat(res, s, key)
            row += f"{mu:>{W - 8}.3f}±{sd:<6.3f}" if key not in ("nfe",) else f"{mu:>{W}.0f}"
        print(row)
    names = TERM_NAMES[cfg.fitness]
    print("-" * (34 + W * len(specs)))
    print("share of the fitness contributed by each term (mean):")
    for i, nm in enumerate(names):
        row = f"  w*{nm:<30}"
        for s in specs:
            c = np.array([r["out"][s]["m"]["contrib"] for r in res])
            row += f"{100 * np.mean(c[:, i] / c.sum(1)):>{W - 1}.1f}%"
        print(row)
    print(f"  (c5 violations: {sum(r['out'][s]['m']['c5_viol'] for r in res for s in specs)}, "
          f"deadline violations: {sum(r['out'][s]['m']['dl_viol'] for r in res for s in specs)})")
    print("=" * (34 + W * len(specs)))


def holm(pvals):
    order = np.argsort(pvals)
    adj, run = np.empty(len(pvals)), 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(pvals) - rank) * pvals[i]))
        adj[i] = run
    return adj


def significance(res, ref, others):
    try:
        from scipy.stats import wilcoxon
    except Exception:
        print("(scipy missing: no significance tests)")
        return
    print(f"\nWilcoxon signed-rank, {ref} vs others (paired by scenario; Holm-adjusted over the {len(others)} comparisons)")
    for key, alt, nm in (("F", "less", "fitness"), ("completion", "greater", "completion"), ("wcompletion", "greater", "weighted compl.")):
        a = np.array([r["out"][ref]["m"][key] for r in res])
        ps = []
        for o in others:
            b = np.array([r["out"][o]["m"][key] for r in res])
            ps.append(1.0 if np.allclose(a, b) else wilcoxon(a, b, alternative=alt).pvalue)
        adj = holm(np.array(ps))
        print(f"  {nm:<16}" + "  ".join(f"{o}: p={p:.1e}/{q:.1e}" for o, p, q in zip(others, ps, adj)))
    print(f"  (H1: {ref} better; first number raw p, second Holm-adjusted)")


def save_csv(res, specs, path):
    keys = [k for k, _ in ROWS] + ["c5_viol", "dl_viol"]
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["seed", "method"] + keys)
        for r in res:
            for s in specs:
                w.writerow([r["seed"], s] + [r["out"][s]["m"][k] for k in keys])


def exp_compare(cfg, specs, seeds, workers, out, plots, title, ref="bnco"):
    res = run_trials(cfg, specs, seeds, workers)
    print_table(res, specs, cfg, title)
    if ref in specs and len(specs) > 1 and len(seeds) >= 6:
        significance(res, ref, [s for s in specs if s != ref])
    save_csv(res, specs, os.path.join(out, title.split(":")[0].replace(" ", "_") + ".csv"))
    if plots:
        plot_results(cfg, res, specs, out)
    return res


def plot_results(cfg, res, specs, out):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:
        print("matplotlib missing:", e)
        return
    grid = np.linspace(cfg.P, cfg.nfe, 120)
    fig, ax = plt.subplots(figsize=(5.6, 3.8))
    for s in specs:
        curves = []
        for r in res:
            t = r["out"][s]["trace"]
            curves.append([t[t[:, 0] <= g][-1, 1] if (t[:, 0] <= g).any() else np.nan for g in grid])
        ax.plot(grid, np.nanmean(curves, 0), label=s)
    ax.set_xlabel("fitness evaluations"); ax.set_ylabel("best fitness (raw, mean)"); ax.legend(fontsize=7); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(os.path.join(out, "convergence.png"), dpi=200); plt.close(fig)
    r = res[0]
    fig, ax = plt.subplots(figsize=(5.2, 5.2))
    ax.scatter(*r["sc"].w.T, s=6 * r["sc"].p, c="tab:blue")
    for s, mk in zip(specs[:4], "*^sD"):
        prob = Problem(cfg, r["sc"], parse_spec(s)[1])
        U = prob.decode(r["out"][s]["z"])["pos"]
        ax.scatter(*U.T, marker=mk, s=90, label=s)
        for u in U:
            ax.add_patch(plt.Circle(u, prob.R_eff, fill=False, ls=":", lw=.7))
    ax.set_xlim(0, cfg.A); ax.set_ylim(0, cfg.A); ax.set_aspect("equal"); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(out, "deployment.png"), dpi=200); plt.close(fig)
    print(f"plots saved in {out}/")


def exp_weights(cfg, seeds, workers, out):
    print("\nWeight sensitivity of the proposed fitness (BNCO)   w = (svc, pri, lat, ene, gap)")
    vecs = [(0.35, 0.30, 0.10, 0.10, 0.15), (0.50, 0.30, 0.05, 0.05, 0.10), (0.20, 0.40, 0.10, 0.10, 0.20),
            (0.25, 0.25, 0.25, 0.15, 0.10), (0.25, 0.25, 0.10, 0.30, 0.10), (0.40, 0.30, 0.10, 0.10, 0.10), (0.25, 0.25, 0.10, 0.10, 0.30)]
    rows = []
    for v in vecs:
        res = run_trials(replace(cfg, w=v), ["bnco"], seeds, workers)
        r = [stat(res, "bnco", k)[0] for k in ("completion", "wcompletion", "coverage", "latency", "E_tot_kJ")]
        rows.append((v, *r))
        print(f"  {v}  completion {r[0]:5.1f}%  weighted {r[1]:5.1f}%  coverage {r[2]:5.1f}%  latency {r[3]:.2f}s  energy {r[4]:.2f} kJ")
    with open(os.path.join(out, "weights.csv"), "w", newline="") as fh:
        wr = csv.writer(fh); wr.writerow(["w", "completion", "wcompletion", "coverage", "latency", "E_kJ"]); wr.writerows(rows)


def exp_sweep(cfg, specs, param, values, seeds, workers, out):
    print(f"\nSweep of {param} over {values}")
    rows = []
    for v in values:
        typ = type(getattr(cfg, param))
        val = typ(float(v)) if typ in (int, float) else v
        res = run_trials(replace(cfg, **{param: val}), specs, seeds, workers)
        line = f"  {param}={val:<8}" + "".join(f"  {s}: {stat(res, s, 'completion')[0]:5.1f}% (w {stat(res, s, 'wcompletion')[0]:5.1f}%, F {stat(res, s, 'F')[0]:.3f})" for s in specs)
        print(line)
        rows.append([val] + [stat(res, s, k)[0] for s in specs for k in ("completion", "wcompletion", "F")])
    with open(os.path.join(out, f"sweep_{param}.csv"), "w", newline="") as fh:
        wr = csv.writer(fh); wr.writerow([param] + [f"{s}_{k}" for s in specs for k in ("completion", "wcompletion", "F")]); wr.writerows(rows)


# =============================================================================
# 9. Command line
# =============================================================================
def main():
    warnings.simplefilter("ignore", RuntimeWarning)
    ap = argparse.ArgumentParser(description="Unified UAV-MEC benchmark: base paper + BNCO")
    ap.add_argument("--exp", default="main", choices=["main", "ablation", "weights", "sweep", "c5check", "selfcheck"])
    ap.add_argument("--methods", nargs="+", default=None, help="specs like bnco hybrid pso ga ddqn kmeans bnco:2u pso:rk ...")
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--nfe", type=int, default=None, help="fitness evaluations per run (same for all methods)")
    ap.add_argument("--fitness", choices=["proposed", "base"], default=None)
    ap.add_argument("--deadline", choices=["priority", "uniform", "none"], default=None)
    ap.add_argument("--base-order", choices=["priority", "index"], default=None)
    ap.add_argument("--no-waterfill", action="store_true")
    ap.add_argument("--bnco-signed", action="store_true", help="signed DE / mutation steps instead of the |x_r1-x_r2| of Eq.(4)")
    ap.add_argument("--param"); ap.add_argument("--values", nargs="+")
    ap.add_argument("--out", default="results_unified")
    ap.add_argument("--plots", action="store_true")
    a = ap.parse_args()

    kw = {}
    if a.nfe: kw["nfe"] = a.nfe
    if a.fitness: kw["fitness"] = a.fitness
    if a.deadline: kw["deadline_mode"] = a.deadline
    if a.base_order: kw["base_order"] = a.base_order
    if a.no_waterfill: kw["use_waterfill"] = False
    if a.bnco_signed: kw["bnco_signed"] = True
    cfg = replace(Cfg(), **kw)
    os.makedirs(a.out, exist_ok=True)
    seeds = [a.seed + t for t in range(a.trials)]
    print(f"U={cfg.U} M={cfg.M} n_ch={cfg.n_ch} R_eff={Problem(cfg, generate_scenario(cfg, np.random.default_rng(0)), False).R_eff:.1f} m "
          f"deadline={cfg.deadline_mode}[{cfg.dl_min},{cfg.dl_max}]s fitness={cfg.fitness} NFE={cfg.nfe} trials={a.trials}")
    if a.exp == "c5check":
        c5_check(cfg)
        return
    selfcheck(cfg)
    if a.exp == "selfcheck":
        return
    t0 = time.time()
    if a.exp == "main":
        specs = a.methods or ["bnco", "hybrid", "pso", "ga", "ddqn", "kmeans"]
        exp_compare(cfg, specs, seeds, a.workers, a.out, a.plots, "main: all methods, same model, same NFE")
    elif a.exp == "ablation":
        specs = a.methods or ["bnco", "bnco:2u", "bnco:noseed", "hybrid", "hybrid:rk", "hybrid:noseed", "pso:seed", "ga:seed", "pso", "ga", "kmeans"]
        exp_compare(cfg, specs, seeds, a.workers, a.out, a.plots, "ablation: encoding and seeding effects")
    elif a.exp == "weights":
        exp_weights(cfg, seeds, a.workers, a.out)
    elif a.exp == "sweep":
        exp_sweep(cfg, a.methods or ["bnco", "hybrid", "ga"], a.param, a.values, seeds, a.workers, a.out)
    print(f"\ntotal time {time.time() - t0:.1f} s ; results in ./{a.out}/")


if __name__ == "__main__":
    main()
