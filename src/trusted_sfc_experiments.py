#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Trusted SFC (V/E/S) experiments

This script is derived from trusted_sfc_experiments_v2.py, with one key change:
- Default experiment & model parameters are loaded from a JSON config file.
  CLI flags can still override config values.

Usage:
  python src/trusted_sfc_experiments.py --config configs/default.json all
  python src/trusted_sfc_experiments.py --config configs/default.json validity --repeats 500

Note:
  With argparse + subcommands, global flags (e.g., --config) should appear BEFORE the subcommand.
"""

from __future__ import annotations
import argparse
import csv
import json
import math
import os
from dataclasses import dataclass
from typing import Dict, List, Tuple, Any

import numpy as np
import matplotlib.pyplot as plt


# ----------------------------
# Utilities
# ----------------------------
def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def geom_mean(x: np.ndarray, eps: float = 1e-12) -> float:
    x = np.asarray(x, dtype=float)
    if x.size == 0:
        return 1.0
    x = np.clip(x, eps, 1.0)
    return float(np.exp(np.mean(np.log(x))))


def rankdata(a: np.ndarray) -> np.ndarray:
    """Stable rankdata without scipy dependency."""
    a = np.asarray(a)
    temp = np.argsort(a, kind="mergesort")
    ranks = np.empty_like(temp, dtype=float)
    ranks[temp] = np.arange(1, len(a) + 1, dtype=float)

    sorted_a = a[temp]
    n = len(a)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_a[j] == sorted_a[i]:
            j += 1
        if j - i > 1:
            avg = (i + 1 + j) / 2.0
            ranks[temp[i:j]] = avg
        i = j
    return ranks


def auc_roc(scores: np.ndarray, labels: np.ndarray) -> float:
    labels = np.asarray(labels).astype(int)
    scores = np.asarray(scores, dtype=float)
    pos = labels == 1
    neg = labels == 0
    n_pos = int(pos.sum())
    n_neg = int(neg.sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = rankdata(scores)
    sum_ranks_pos = float(ranks[pos].sum())
    auc = (sum_ranks_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    return float(auc)


def f1_at_threshold(scores: np.ndarray, labels: np.ndarray, thr: float = 0.5) -> float:
    labels = np.asarray(labels).astype(int)
    pred = (np.asarray(scores, dtype=float) >= thr).astype(int)
    tp = int(((pred == 1) & (labels == 1)).sum())
    fp = int(((pred == 1) & (labels == 0)).sum())
    fn = int(((pred == 0) & (labels == 1)).sum())
    if tp == 0:
        return 0.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def parse_list_int(s: str) -> List[int]:
    return [int(x.strip()) for x in s.split(",") if x.strip()]


def parse_list_float(s: str) -> List[float]:
    return [float(x.strip()) for x in s.split(",") if x.strip()]


def load_json(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# ----------------------------
# Model + simulation
# ----------------------------
@dataclass
class ModelParams:
    # weights
    W_V: float = 0.6
    W_E: float = 0.3
    W_S: float = 0.1

    # length penalty
    alpha_len: float = 0.02

    # V composition
    w_att: float = 0.5
    w_vul: float = 0.25
    w_beh: float = 0.25

    # QoS -> used ONLY for Perf-only baseline
    gamma_d: float = 2.0
    gamma_p: float = 8.0
    gamma_q: float = 2.0

    # PoT threshold for "bad"
    tau_pot_bad: float = 0.7

    # packet sample size for chain PoT verification
    n_pkt: int = 60

    # base distributions (normalized [0,1])
    d_beta: Tuple[float, float] = (2, 25)
    p_beta: Tuple[float, float] = (1, 60)
    q_beta: Tuple[float, float] = (2, 25)
    pot_beta: Tuple[float, float] = (25, 2)

    # path risk (cross-domain / unknown) for E
    risk_beta: Tuple[float, float] = (2, 8)

    # QoS congestion impact
    link_add_d: Tuple[float, float] = (0.15, 0.55)
    link_add_p: Tuple[float, float] = (0.05, 0.30)
    link_add_q: Tuple[float, float] = (0.15, 0.55)


def apply_model_param_overrides(params: ModelParams, overrides: Dict[str, Any]) -> ModelParams:
    """Apply overrides from config to dataclass safely."""
    for k, v in overrides.items():
        if not hasattr(params, k):
            continue
        # Convert JSON lists to tuples for tuple-typed fields
        if isinstance(getattr(params, k), tuple) and isinstance(v, list):
            v = tuple(v)
        setattr(params, k, v)
    return params


def sample_attestation(rng: np.random.Generator, size: int) -> np.ndarray:
    """
    Add small background failure so r=0 won't make AUC=NaN:
      pass=1.0, local=0.8, none=0.5, fail=0.0
    """
    probs = (0.73, 0.22, 0.04, 0.01)
    values = (1.0, 0.8, 0.5, 0.0)
    cat = rng.choice(4, size=size, p=probs)
    return np.array([values[c] for c in cat], dtype=float)


def simulate_chain(L: int, anomaly_ratio: float, rng: np.random.Generator, params: ModelParams) -> Dict[str, float]:
    # ---- base generation ----
    A = sample_attestation(rng, L)
    R_vul = rng.beta(2, 8, size=L)
    R_beh = rng.beta(2, 8, size=L)

    n_links = max(0, L - 1)
    d = rng.beta(*params.d_beta, size=n_links)
    p = rng.beta(*params.p_beta, size=n_links)
    q = rng.beta(*params.q_beta, size=n_links)
    POT = rng.beta(*params.pot_beta, size=n_links)
    X = rng.beta(*params.risk_beta, size=n_links)  # trust-related path risk

    bypass = 0
    alarm_rate = float(rng.beta(1, 35))  # small base

    # ---- anomaly injection (DECOUPLED) ----
    # vnf: trust; link_trust: POT or risk; link_qos: congestion only; sys: bypass
    targets: List[Tuple[str, int]] = [("vnf", i) for i in range(L)] \
        + [("link_trust", j) for j in range(n_links)] \
        + [("link_qos", j) for j in range(n_links)] \
        + [("sys", 0)]

    n_anom = int(round(anomaly_ratio * len(targets)))
    if n_anom > 0:
        chosen = rng.choice(len(targets), size=n_anom, replace=False)
        for idx in chosen:
            kind, k = targets[idx]
            if kind == "vnf":
                t = rng.choice(["att_fail", "vul_high", "beh_high"], p=[0.35, 0.35, 0.30])
                if t == "att_fail":
                    A[k] = 0.0
                elif t == "vul_high":
                    R_vul[k] = rng.beta(8, 2)
                else:
                    R_beh[k] = rng.beta(8, 2)

            elif kind == "link_trust":
                # stealthy trust attack: change POT or risk, keep QoS ~normal
                if rng.random() < 0.6:
                    POT[k] = float(rng.beta(2, 8))   # low verifiability
                else:
                    X[k] = float(rng.beta(8, 2))     # high path risk

            elif kind == "link_qos":
                # QoS congestion: change QoS only, keep POT/X
                d[k] = float(np.clip(d[k] + rng.uniform(*params.link_add_d), 0, 1))
                p[k] = float(np.clip(p[k] + rng.uniform(*params.link_add_p), 0, 1))
                q[k] = float(np.clip(q[k] + rng.uniform(*params.link_add_q), 0, 1))

            else:  # sys
                bypass = int(rng.integers(1, max(2, L // 5 + 1)))
                alarm_rate = float(rng.beta(5, 2))

    # ---- S: policy + chain PoT verification + OAM health (tied to trust violations, not QoS) ----
    L_hit = max(0, L - bypass)
    C_pol = L_hit / L

    pot_chain = geom_mean(POT) if n_links > 0 else 1.0
    pass_prob = float(np.clip(C_pol * pot_chain, 0, 1))
    C_pot = float(rng.binomial(params.n_pkt, pass_prob) / params.n_pkt)

    # OAM alarms respond to bypass and verifiability failures, not congestion
    alarm_rate = float(np.clip(alarm_rate + (1.0 - C_pol) * 0.6 + (1.0 - pot_chain) * 0.4, 0, 1))
    C_oam = 1.0 - alarm_rate

    S = float(np.clip(C_pol * C_pot * C_oam, 0, 1))

    # ---- V: VNF trust ----
    V_i = params.w_att * A + params.w_vul * (1.0 - R_vul) + params.w_beh * (1.0 - R_beh)
    V_chain = float(np.min(V_i))

    # ---- E: trust-related environment/path trust (exclude QoS) ----
    if n_links > 0:
        E_j = POT * (1.0 - X)
        E_chain = geom_mean(E_j)

        # QoS-only baseline feature
        perf_term = np.exp(-params.gamma_d * d - params.gamma_p * p - params.gamma_q * q)
        perf_only = geom_mean(perf_term)
    else:
        E_chain = 1.0
        perf_only = 1.0

    # ---- Total trust ----
    T_raw = params.W_V * V_chain + params.W_E * E_chain + params.W_S * S
    len_penalty = math.exp(-params.alpha_len * L)

    T_proposed = float(np.clip(T_raw * len_penalty, 0, 1))
    T_vnf_only = float(np.clip(V_chain * len_penalty, 0, 1))
    T_perf_only = float(np.clip(perf_only, 0, 1))

    # ---- Ablations ----
    T_no_E = float(np.clip((params.W_V * V_chain + params.W_S * S) * len_penalty / (params.W_V + params.W_S), 0, 1))
    T_no_S = float(np.clip((params.W_V * V_chain + params.W_E * E_chain) * len_penalty / (params.W_V + params.W_E), 0, 1))
    T_no_len = float(np.clip(T_raw, 0, 1))

    # ---- Ground truth (Bad=1) ----
    critical = {0, L // 2, L - 1}
    att_fail_critical = any(A[i] == 0.0 for i in critical if 0 <= i < L)
    bad = (C_pol < 1.0 - 1e-9) or (C_pot < params.tau_pot_bad) or att_fail_critical

    return {
        "T_proposed": T_proposed,
        "T_vnf_only": T_vnf_only,
        "T_perf_only": T_perf_only,
        "T_no_E": T_no_E,
        "T_no_S": T_no_S,
        "T_no_len": T_no_len,
        "label_bad": int(bad),
        "V_chain": V_chain,
        "E_chain": float(E_chain),
        "S": S,
        "C_pol": float(C_pol),
        "C_pot": float(C_pot),
        "C_oam": float(C_oam),
    }


METHODS = [
    ("Proposed", "T_proposed"),
    ("VNF-only", "T_vnf_only"),
    ("Perf-only", "T_perf_only"),
]
ABLATIONS = [
    ("Proposed", "T_proposed"),
    ("No-E", "T_no_E"),
    ("No-S", "T_no_S"),
    ("No-length-penalty", "T_no_len"),
]


# ----------------------------
# Experiments
# ----------------------------
def run_validity(outdir: str, seed: int, repeats: int, L_list: List[int], r_list: List[float], params: ModelParams) -> str:
    ensure_dir(outdir)
    csv_path = os.path.join(outdir, "validity_results.csv")
    rng = np.random.default_rng(seed)

    rows = []
    for L in L_list:
        for r in r_list:
            samples = [simulate_chain(L, r, rng, params) for _ in range(repeats)]
            labels = np.array([s["label_bad"] for s in samples], dtype=int)

            for name, key in METHODS:
                trust = np.array([s[key] for s in samples], dtype=float)
                bad_score = 1.0 - trust
                rows.append({
                    "L": L,
                    "anomaly_ratio": r,
                    "method": name,
                    "AUC": auc_roc(bad_score, labels),
                    "F1@0.5": f1_at_threshold(bad_score, labels, thr=0.5),
                    "bad_rate": float(labels.mean()),
                })

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    return csv_path


def plot_auc_vs_r(outdir: str, csv_path: str, L_list: List[int], r_list: List[float]) -> str:
    ensure_dir(outdir)
    data = []
    with open(csv_path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            data.append(row)

    fig_paths = []
    for L in L_list:
        plt.figure()
        for method, _ in METHODS:
            xs, ys = [], []
            for r in r_list:
                match = [d for d in data if int(d["L"]) == L and float(d["anomaly_ratio"]) == float(r) and d["method"] == method]
                if match:
                    xs.append(r)
                    ys.append(float(match[0]["AUC"]))
            plt.plot(xs, ys, marker="o", label=method)
        plt.xlabel("Anomaly ratio r")
        plt.ylabel("AUC (Bad vs Good)")
        plt.title(f"AUC vs anomaly ratio (L={L})")
        plt.ylim(0.0, 1.0)
        plt.grid(True, alpha=0.3)
        plt.legend()
        fig_path = os.path.join(outdir, f"robustness_auc_L{L}.png")
        plt.tight_layout()
        plt.savefig(fig_path, dpi=200)
        plt.close()
        fig_paths.append(fig_path)
    return fig_paths[0] if fig_paths else ""


def run_decision(outdir: str, seed: int, trials: int, K: int, L_list: List[int], r_list: List[float], params: ModelParams) -> str:
    ensure_dir(outdir)
    csv_path = os.path.join(outdir, "decision_results.csv")
    rng = np.random.default_rng(seed)

    rows = []
    for L in L_list:
        for r in r_list:
            for method, key in METHODS:
                sel_bad, sel_trust = [], []
                for _ in range(trials):
                    candidates = [simulate_chain(L, r, rng, params) for _ in range(K)]
                    trusts = np.array([c[key] for c in candidates], dtype=float)
                    idx = int(np.argmax(trusts))
                    sel_bad.append(candidates[idx]["label_bad"])
                    sel_trust.append(float(trusts[idx]))
                rows.append({
                    "L": L,
                    "anomaly_ratio": r,
                    "method": method,
                    "K": K,
                    "selected_bad_rate": float(np.mean(sel_bad)),
                    "selected_trust_mean": float(np.mean(sel_trust)),
                })

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    return csv_path


def plot_selected_bad_rate(outdir: str, csv_path: str, L_list: List[int], r_list: List[float]) -> str:
    ensure_dir(outdir)
    data = []
    with open(csv_path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            data.append(row)

    fig_paths = []
    for L in L_list:
        plt.figure()
        for method, _ in METHODS:
            xs, ys = [], []
            for r in r_list:
                match = [d for d in data if int(d["L"]) == L and float(d["anomaly_ratio"]) == float(r) and d["method"] == method]
                if match:
                    xs.append(r)
                    ys.append(float(match[0]["selected_bad_rate"]))
            plt.plot(xs, ys, marker="o", label=method)

        plt.xlabel("Anomaly ratio r")
        plt.ylabel("Selected chain bad-rate (lower is better)")
        plt.title(f"Decision benefit: bad-rate vs anomaly ratio (L={L})")
        plt.ylim(0.0, 1.0)
        plt.grid(True, alpha=0.3)
        plt.legend()
        fig_path = os.path.join(outdir, f"decision_bad_rate_L{L}.png")
        plt.tight_layout()
        plt.savefig(fig_path, dpi=200)
        plt.close()
        fig_paths.append(fig_path)
    return fig_paths[0] if fig_paths else ""


def run_ablation(outdir: str, seed: int, repeats: int, L: int, r: float, params: ModelParams) -> str:
    ensure_dir(outdir)
    csv_path = os.path.join(outdir, f"ablation_L{L}_r{r}.csv")
    rng = np.random.default_rng(seed)

    samples = [simulate_chain(L, r, rng, params) for _ in range(repeats)]
    labels = np.array([s["label_bad"] for s in samples], dtype=int)

    rows = []
    for name, key in ABLATIONS:
        trust = np.array([s[key] for s in samples], dtype=float)
        bad_score = 1.0 - trust
        rows.append({
            "L": L,
            "anomaly_ratio": r,
            "variant": name,
            "AUC": auc_roc(bad_score, labels),
            "F1@0.5": f1_at_threshold(bad_score, labels, thr=0.5),
            "bad_rate": float(labels.mean()),
            "trust_mean": float(trust.mean()),
        })

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    plt.figure()
    plt.bar([r["variant"] for r in rows], [r["AUC"] for r in rows])
    plt.ylabel("AUC (Bad vs Good)")
    plt.title(f"Ablation AUC (L={L}, r={r})")
    plt.ylim(0.0, 1.0)
    plt.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    fig_path = os.path.join(outdir, f"ablation_auc_L{L}_r{r}.png")
    plt.savefig(fig_path, dpi=200)
    plt.close()

    return csv_path


# ----------------------------
# CLI
# ----------------------------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Trusted SFC (V/E/S) experiments")
    p.add_argument("--config", type=str, default="configs/default.json",
                   help="JSON config for defaults. Put this flag BEFORE the subcommand.")
    sub = p.add_subparsers(dest="cmd", required=True)

    def add_common(sp: argparse.ArgumentParser):
        # NOTE: use None defaults so config can supply them.
        sp.add_argument("--outdir", type=str, default=None)
        sp.add_argument("--seed", type=int, default=None)
        sp.add_argument("--L", type=str, default=None)
        sp.add_argument("--r", type=str, default=None)
        sp.add_argument("--alpha_len", type=float, default=None)
        sp.add_argument("--W_V", type=float, default=None)
        sp.add_argument("--W_E", type=float, default=None)
        sp.add_argument("--W_S", type=float, default=None)

    sp = sub.add_parser("validity")
    add_common(sp)
    sp.add_argument("--repeats", type=int, default=None)

    sp = sub.add_parser("robustness")
    add_common(sp)
    sp.add_argument("--repeats", type=int, default=None)

    sp = sub.add_parser("decision")
    add_common(sp)
    sp.add_argument("--trials", type=int, default=None)
    sp.add_argument("--K", type=int, default=None)

    sp = sub.add_parser("ablation")
    sp.add_argument("--outdir", type=str, default=None)
    sp.add_argument("--seed", type=int, default=None)
    sp.add_argument("--L", type=int, default=None)
    sp.add_argument("--r", type=float, default=None)
    sp.add_argument("--repeats", type=int, default=None)
    sp.add_argument("--alpha_len", type=float, default=None)
    sp.add_argument("--W_V", type=float, default=None)
    sp.add_argument("--W_E", type=float, default=None)
    sp.add_argument("--W_S", type=float, default=None)

    sp = sub.add_parser("all")
    add_common(sp)
    sp.add_argument("--repeats", type=int, default=None)
    sp.add_argument("--trials", type=int, default=None)
    sp.add_argument("--K", type=int, default=None)
    sp.add_argument("--ablation_L", type=int, default=None)
    sp.add_argument("--ablation_r", type=float, default=None)
    sp.add_argument("--ablation_repeats", type=int, default=None)

    return p


def resolve_from_config(args: argparse.Namespace, cfg: Dict[str, Any], key: str, fallback: Any = None) -> Any:
    """Resolve value in order: CLI arg -> cmd section -> common section -> fallback."""
    v = getattr(args, key, None)
    if v is not None:
        return v
    cmd_section = cfg.get(args.cmd, {}) if getattr(args, "cmd", None) else {}
    if key in cmd_section:
        return cmd_section[key]
    common = cfg.get("common", {})
    if key in common:
        return common[key]
    return fallback


def build_params(args: argparse.Namespace, cfg: Dict[str, Any]) -> ModelParams:
    params = ModelParams()
    params = apply_model_param_overrides(params, cfg.get("model_params", {}))
    # Allow CLI / common to override key high-level weights/penalty (most used in papers)
    params.alpha_len = float(resolve_from_config(args, cfg, "alpha_len", params.alpha_len))
    params.W_V = float(resolve_from_config(args, cfg, "W_V", params.W_V))
    params.W_E = float(resolve_from_config(args, cfg, "W_E", params.W_E))
    params.W_S = float(resolve_from_config(args, cfg, "W_S", params.W_S))
    return params


def main() -> None:
    args = build_parser().parse_args()
    cfg = load_json(args.config)

    outdir = str(resolve_from_config(args, cfg, "outdir", "outputs"))
    seed = int(resolve_from_config(args, cfg, "seed", 0))
    ensure_dir(outdir)

    params = build_params(args, cfg)

    if args.cmd == "ablation":
        L = int(resolve_from_config(args, cfg, "L", 10))
        r = float(resolve_from_config(args, cfg, "r", 0.2))
        repeats = int(resolve_from_config(args, cfg, "repeats", 5000))
        csv_path = run_ablation(outdir, seed, repeats, L, r, params)
        print(f"[OK] Ablation results saved: {csv_path}")
        return

    L_list = parse_list_int(str(resolve_from_config(args, cfg, "L", "5,10,20")))
    r_list = parse_list_float(str(resolve_from_config(args, cfg, "r", "0,0.1,0.2,0.3")))

    if args.cmd == "validity":
        repeats = int(resolve_from_config(args, cfg, "repeats", 2000))
        csv_path = run_validity(outdir, seed, repeats, L_list, r_list, params)
        print(f"[OK] Validity results saved: {csv_path}")
        return

    if args.cmd == "robustness":
        repeats = int(resolve_from_config(args, cfg, "repeats", 2000))
        csv_path = run_validity(outdir, seed, repeats, L_list, r_list, params)
        fig = plot_auc_vs_r(outdir, csv_path, L_list, r_list)
        print(f"[OK] Robustness results saved: {csv_path}")
        if fig:
            print(f"[OK] Example plot saved: {fig}")
        return

    if args.cmd == "decision":
        trials = int(resolve_from_config(args, cfg, "trials", 1000))
        K = int(resolve_from_config(args, cfg, "K", 10))
        csv_path = run_decision(outdir, seed, trials, K, L_list, r_list, params)
        fig = plot_selected_bad_rate(outdir, csv_path, L_list, r_list)
        print(f"[OK] Decision results saved: {csv_path}")
        if fig:
            print(f"[OK] Example plot saved: {fig}")
        return

    if args.cmd == "all":
        repeats = int(resolve_from_config(args, cfg, "repeats", 2000))
        trials = int(resolve_from_config(args, cfg, "trials", 1000))
        K = int(resolve_from_config(args, cfg, "K", 10))
        ab_L = int(resolve_from_config(args, cfg, "ablation_L", 10))
        ab_r = float(resolve_from_config(args, cfg, "ablation_r", 0.2))
        ab_rep = int(resolve_from_config(args, cfg, "ablation_repeats", 5000))

        csv_v = run_validity(outdir, seed, repeats, L_list, r_list, params)
        plot_auc_vs_r(outdir, csv_v, L_list, r_list)
        csv_d = run_decision(outdir, seed, trials, K, L_list, r_list, params)
        plot_selected_bad_rate(outdir, csv_d, L_list, r_list)
        run_ablation(outdir, seed, ab_rep, ab_L, ab_r, params)

        print("[OK] All experiments finished.")
        print(f" - Validity CSV: {csv_v}")
        print(f" - Decision CSV: {csv_d}")
        return


if __name__ == "__main__":
    main()
