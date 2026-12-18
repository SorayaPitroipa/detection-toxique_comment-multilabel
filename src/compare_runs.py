"""Comparaison des modèles entraînés à la baseline TF-IDF sur le test.

Pour chaque configuration de runs/, la PR-AUC macro est la moyenne sur les graines.
L'écart à la baseline est testé par bootstrap apparié (mêmes tirages d'exemples pour
les deux systèmes), puis les p-valeurs sont corrigées par la méthode de Holm.

Usage : python src/compare_runs.py D_default A_default
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from metrics import LABELS

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
N_BOOT = 1000


def pr_auc_macro(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean([average_precision_score(y[:, j], p[:, j]) for j in range(y.shape[1])]))


def holm(pvals: list[float]) -> list[float]:
    order = np.argsort(pvals)
    m, out, running = len(pvals), [0.0] * len(pvals), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvals[i]))
        out[i] = running
    return out


def load_run(name: str) -> tuple[list[np.ndarray], list[dict]]:
    probs, results = [], []
    for d in sorted((ROOT / "runs" / name).glob("seed*")):
        r = json.loads((d / "result.json").read_text(encoding="utf-8"))
        if "test" not in r:
            raise SystemExit(f"{d} : pas d'évaluation sur le test")
        results.append(r)
        probs.append(np.load(d / "probs.npz")["test"].astype(np.float64))
    if not probs:
        raise SystemExit(f"aucune graine trouvée dans runs/{name}")
    return probs, results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", default=str(ROOT / "reports" / "lot1_comparaison.json"))
    args = ap.parse_args()

    test = pd.read_parquet(DATA / "test.parquet")
    y = test[LABELS].to_numpy(np.int8)
    base = pd.read_parquet(DATA / "baseline_test_proba.parquet").set_index("id").loc[test.id, LABELS]
    p_base = base.to_numpy(np.float64)

    rng = np.random.default_rng(42)
    boots = [rng.integers(0, len(y), len(y)) for _ in range(N_BOOT)]
    boots = [b for b in boots if all(0 < y[b, j].sum() < len(b) for j in range(len(LABELS)))]
    base_boot = np.array([pr_auc_macro(y[b], p_base[b]) for b in boots])

    report = {"n_test": len(y), "n_boot": len(boots),
              "baseline": {"pr_auc_macro": pr_auc_macro(y, p_base)}, "runs": {}}
    pvals = []
    for name in args.runs:
        probs, results = load_run(name)
        per_seed = [r["test"]["macro"] for r in results]
        run_boot = np.array([np.mean([pr_auc_macro(y[b], p[b]) for p in probs]) for b in boots])
        delta = run_boot - base_boot
        p = float(min(1.0, 2 * min((delta <= 0).mean(), (delta >= 0).mean())))
        pvals.append(p)
        keys = per_seed[0].keys()
        report["runs"][name] = {
            "n_seeds": len(probs),
            "macro_mean": {k: float(np.mean([s[k] for s in per_seed])) for k in keys},
            "macro_sd": {k: float(np.std([s[k] for s in per_seed], ddof=1)) if len(per_seed) > 1 else None
                         for k in keys},
            "per_label_pr_auc_mean": {lab: float(np.mean([r["test"]["per_label"][lab]["pr_auc"] for r in results]))
                                      for lab in LABELS},
            "delta_pr_auc_vs_baseline": float(np.mean([pr_auc_macro(y, p) for p in probs]) - report["baseline"]["pr_auc_macro"]),
            "delta_ci95": [float(np.percentile(delta, 2.5)), float(np.percentile(delta, 97.5))],
            "p_value": p,
            "seconds_per_seed": float(np.mean([r["seconds_total"] for r in results])),
            "best_epochs": [r["best_epoch"] for r in results],
        }
    for name, ph in zip(args.runs, holm(pvals)):
        report["runs"][name]["p_holm"] = ph

    Path(args.out).write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8", newline="\n")
    print(f"baseline PR-AUC macro {report['baseline']['pr_auc_macro']:.4f}")
    for name, r in report["runs"].items():
        lo, hi = r["delta_ci95"]
        print(f"{name}: {r['macro_mean']['pr_auc']:.4f} (sd {r['macro_sd']['pr_auc'] or 0:.4f}), "
              f"écart {r['delta_pr_auc_vs_baseline']:+.4f} [{lo:+.4f}, {hi:+.4f}], p Holm {r['p_holm']:.3g}")


if __name__ == "__main__":
    main()
