"""
Compare all zero-shot bake-off prediction JSONL files produced by kaggle_zeroshot_bakeoff.py.
Outputs:
  1. Overall leaderboard (Raw 1-Pass, PriDe 1-Pass, 3-Perm, +Selective Thinking, NLL, 10k-sample projected hrs)
  2. Pairwise McNemar significance test & 95% Bootstrap CI
  3. Per-Slice Accuracy Matrix across all 16 QA primary types
  4. Pairwise & Triple Equal-Weight Ensemble Accuracy + Oracle Ceiling
"""
import argparse
import glob
import json
import math
import os
from collections import defaultdict
from itertools import combinations

import numpy as np

LETTERS = "ABCDE"


def load_preds(path: str):
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(l) for l in f if l.strip()]
    return {r["id"]: r for r in rows}


def nll_score(rows, key="probs_3perm"):
    losses = []
    for r in rows:
        g = LETTERS.index(r["gold"])
        p = max(1e-12, float(r[key][g]))
        losses.append(-math.log(p))
    return float(np.mean(losses))


def bootstrap_ci(correct: np.ndarray, n_boot: int = 1000, seed: int = 42):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(correct), size=(n_boot, len(correct)))
    means = correct[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def mcnemar_p(c1: np.ndarray, c2: np.ndarray) -> float:
    b = int(np.sum((c1 == 1) & (c2 == 0)))
    c = int(np.sum((c1 == 0) & (c2 == 1)))
    if b + c == 0:
        return 1.0
    # Continuity-corrected chi-square (df=1) -> exact normal erfc tail
    chi2 = ((abs(b - c) - 1.0) ** 2) / (b + c)
    return float(math.erfc(math.sqrt(chi2 / 2.0)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds_dir", required=True, help="Folder containing preds_*_val500.jsonl")
    args = ap.parse_args()

    files = sorted(glob.glob(os.path.join(args.preds_dir, "preds_*_val500.jsonl")))
    if not files:
        print(f"No preds_*_val500.jsonl files found in {args.preds_dir}")
        return

    models = {}
    for fp in files:
        name = os.path.basename(fp).replace("preds_", "").replace("_val500.jsonl", "")
        models[name] = load_preds(fp)

    common_ids = sorted(set.intersection(*(set(m.keys()) for m in models.values())))
    print(f"Comparing {len(models)} models on {len(common_ids)} common validation samples.\n")

    # 1. Overall table
    print("=== 1. OVERALL ZERO-SHOT LEADERBOARD ===")
    print(f"{'Model':18s} | {'Raw1P':6s} | {'PriDe':6s} | {'3Perm':6s} | {'+Think':6s} | {'95% CI (3P)':13s} | {'NLL':5s} | {'Flip%':5s} | {'10k hrs':7s}")
    print("-" * 96)
    correct_3p = {}
    summary = []
    for name, m in models.items():
        rows = [m[i] for i in common_ids]
        g = np.array([LETTERS.index(r["gold"]) for r in rows])
        c_raw = np.array([int(np.argmax(r["probs_raw"])) == gi for r, gi in zip(rows, g)], dtype=int)
        c_prd = np.array([int(np.argmax(r.get("probs_pride", r["probs_raw"]))) == gi for r, gi in zip(rows, g)], dtype=int)
        c_3p = np.array([int(np.argmax(r["probs_3perm"])) == gi for r, gi in zip(rows, g)], dtype=int)
        c_thk = np.array([(LETTERS.index(r["pred_think"]) if isinstance(r.get("pred_think"), str) and r["pred_think"] in LETTERS else int(np.argmax(r["probs_3perm"]))) == gi for r, gi in zip(rows, g)], dtype=int)
        correct_3p[name] = c_3p
        lo, hi = bootstrap_ci(c_3p)
        nll = nll_score(rows, "probs_3perm")
        flip = 100.0 * np.mean([not r.get("perm_stable", True) for r in rows])
        # Projected 10k hours assuming DP=2 (half of per-sample latency sum)
        avg_lat = float(np.mean([r.get("latency_sec", 0.0) for r in rows]))
        hrs_10k = (avg_lat * 10000.0 / 2.0) / 3600.0
        summary.append((float(c_3p.mean()), name, c_raw.mean(), c_prd.mean(), c_3p.mean(), c_thk.mean(), lo, hi, nll, flip, hrs_10k))

    summary.sort(reverse=True)
    for _, name, r1, pr, p3, th, lo, hi, nll, flip, hrs in summary:
        print(f"{name:18s} | {100*r1:5.2f}% | {100*pr:5.2f}% | {100*p3:5.2f}% | {100*th:5.2f}% | [{100*lo:4.1f},{100*hi:4.1f}] | {nll:5.3f} | {flip:4.1f}% | {hrs:6.2f}h")

    # 2. Per-slice matrix
    ordered_names = [x[1] for x in summary]
    by_slice = defaultdict(list)
    ref_m = models[ordered_names[0]]
    for rid in common_ids:
        by_slice[ref_m[rid].get("primary_type", "UNKNOWN")].append(rid)

    print("\n=== 2. PER-SLICE ACCURACY (3-Perm) ===")
    hdr = f"{'Slice':25s} {'N':>4s} | " + " | ".join(f"{n[:10]:>10s}" for n in ordered_names)
    print(hdr)
    print("-" * len(hdr))
    for sl, ids in sorted(by_slice.items(), key=lambda x: -len(x[1])):
        vals = []
        for n in ordered_names:
            acc = np.mean([LETTERS[int(np.argmax(models[n][i]["probs_3perm"]))] == models[n][i]["gold"] for i in ids])
            vals.append(f"{100*acc:9.1f}%")
        print(f"{sl:25s} {len(ids):4d} | " + " | ".join(vals))

    # 3. Pairwise McNemar + Equal-Weight Ensemble + Oracle
    if len(ordered_names) >= 2:
        print("\n=== 3. PAIRWISE COMPLEMENTARITY & ENSEMBLE (3-Perm Log-Prob Blend) ===")
        for m1, m2 in combinations(ordered_names, 2):
            p_val = mcnemar_p(correct_3p[m1], correct_3p[m2])
            oracle = np.mean((correct_3p[m1] | correct_3p[m2]))
            blend_ok = []
            for rid in common_ids:
                p1 = np.clip(np.array(models[m1][rid]["probs_3perm"]), 1e-12, 1.0)
                p2 = np.clip(np.array(models[m2][rid]["probs_3perm"]), 1e-12, 1.0)
                pred = LETTERS[int(np.argmax(np.log(p1) + np.log(p2)))]
                blend_ok.append(pred == models[m1][rid]["gold"])
            print(f"  {m1} + {m2}: Blend={100*np.mean(blend_ok):.2f}% | Oracle={100*oracle:.2f}% | McNemar p={p_val:.4f}")


if __name__ == "__main__":
    main()
