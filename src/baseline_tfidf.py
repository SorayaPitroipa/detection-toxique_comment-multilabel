"""Baselines 0 (prédicteur constant) et 1 (TF-IDF + régression logistique).

Protocole :
  - Validation croisée à 5 plis : les 10 plis stratifiés sont regroupés par paires
    {0,1}, {2,3}, ..., {8,9}. Le vectoriseur est ajusté dans chaque pli (pas de fuite).
  - TF-IDF mots (1-2 grammes, 50 000 termes) + caractères (char_wb 2-5 grammes,
    50 000 termes), tf sous-linéaire.
  - Régression logistique L2 un contre tous, class_weight="balanced", solveur liblinear.
  - C dans {0.5, 2, 8} choisi par label sur la PR-AUC hors pli (OOF).
  - Seuil par label : maximise le F1 sur les prédictions OOF du C retenu.
  - Réentraînement sur tout le train, test officiel évalué une seule fois.

Produit : reports/baseline_results.json, data/processed/baseline_test_proba.parquet

Usage : python src/baseline_tfidf.py
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
REPORTS = ROOT / "reports"
LABELS = ["toxic", "severe_toxic", "obscene", "threat", "insult", "identity_hate"]
CS = [0.5, 2.0, 8.0]
N_BOOT, SEED = 1000, 42


def vectorize(train_text, other_texts):
    wv = TfidfVectorizer(ngram_range=(1, 2), max_features=50_000, sublinear_tf=True,
                         dtype=np.float32, strip_accents=None, lowercase=True)
    cv = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), max_features=50_000,
                         sublinear_tf=True, dtype=np.float32, lowercase=True)
    xtr = hstack([wv.fit_transform(train_text), cv.fit_transform(train_text)]).tocsr()
    others = [hstack([wv.transform(t), cv.transform(t)]).tocsr() for t in other_texts]
    for x in [xtr, *others]:  # indispensable : les workers joblib reçoivent des copies en lecture seule
        x.sum_duplicates()
        x.sort_indices()
    return xtr, others


def fit_predict(x_tr, y_tr, x_te, c):
    m = LogisticRegression(C=c, class_weight="balanced", solver="liblinear", max_iter=1000)
    m.fit(x_tr, y_tr)
    return m.predict_proba(x_te)[:, 1]


def recall_at_precision(y, p, target=0.90):
    prec, rec, _ = precision_recall_curve(y, p)
    ok = prec >= target
    return float(rec[ok].max()) if ok.any() else 0.0


def best_f1_threshold(y, p):
    prec, rec, thr = precision_recall_curve(y, p)
    f1 = 2 * prec * rec / np.clip(prec + rec, 1e-12, None)
    i = int(np.nanargmax(f1[:-1]))
    return float(thr[i]), float(f1[i])


def f1_at(y, p, t):
    pred = p >= t
    tp = float((pred & (y == 1)).sum())
    fp, fn = float((pred & (y == 0)).sum()), float((~pred & (y == 1)).sum())
    return 2 * tp / max(2 * tp + fp + fn, 1.0)


def main() -> None:
    t0 = time.time()
    tr = pd.read_parquet(DATA / "train_folds.parquet")
    te = pd.read_parquet(DATA / "test.parquet")
    smoke = os.environ.get("SMOKE") == "1"  # essai rapide sur un échantillon, résultats non sauvegardés
    if smoke:
        tr = tr.sample(8000, random_state=0).reset_index(drop=True)
        te = te.sample(4000, random_state=0).reset_index(drop=True)
    cv_fold = tr.fold.to_numpy() // 2  # 10 plis -> 5 plis
    Y = tr[LABELS].to_numpy()
    oof = {c: np.zeros(Y.shape, dtype=np.float32) for c in CS}
    timings = {}

    # 1. Validation croisée
    for k in range(5):
        tk = time.time()
        trn, val = cv_fold != k, cv_fold == k
        x_tr, (x_val,) = vectorize(tr.text[trn], [tr.text[val]])
        jobs = [(j, c) for j in range(len(LABELS)) for c in CS]
        preds = Parallel(n_jobs=3)(delayed(fit_predict)(x_tr, Y[trn, j], x_val, c) for j, c in jobs)
        for (j, c), p in zip(jobs, preds):
            oof[c][val, j] = p
        timings[f"cv_fold_{k}_s"] = round(time.time() - tk, 1)
        print(f"pli {k} : {timings[f'cv_fold_{k}_s']} s", flush=True)

    # 2. Choix de C et du seuil par label (OOF)
    chosen, cv_res = {}, {}
    for j, l in enumerate(LABELS):
        aps = {c: average_precision_score(Y[:, j], oof[c][:, j]) for c in CS}
        c = max(aps, key=aps.get)
        thr, f1 = best_f1_threshold(Y[:, j], oof[c][:, j])
        chosen[l] = {"C": c, "threshold": thr}
        cv_res[l] = {"pr_auc_by_C": {str(k): round(v, 4) for k, v in aps.items()},
                     "pr_auc": round(aps[c], 4),
                     "roc_auc": round(roc_auc_score(Y[:, j], oof[c][:, j]), 4),
                     "f1_at_threshold": round(f1, 4),
                     "recall_at_precision_0.90": round(recall_at_precision(Y[:, j], oof[c][:, j]), 4)}

    # 3. Réentraînement complet, test évalué une seule fois
    tk = time.time()
    x_all, (x_test,) = vectorize(tr.text, [te.text])
    preds = Parallel(n_jobs=3)(delayed(fit_predict)(x_all, Y[:, j], x_test, chosen[l]["C"])
                               for j, l in enumerate(LABELS))
    P = np.column_stack(preds)
    timings["final_fit_s"] = round(time.time() - tk, 1)
    Yt = te[LABELS].to_numpy()
    test_res = {}
    for j, l in enumerate(LABELS):
        test_res[l] = {"pr_auc": round(average_precision_score(Yt[:, j], P[:, j]), 4),
                       "roc_auc": round(roc_auc_score(Yt[:, j], P[:, j]), 4),
                       "f1_at_cv_threshold": round(f1_at(Yt[:, j], P[:, j], chosen[l]["threshold"]), 4),
                       "recall_at_precision_0.90": round(recall_at_precision(Yt[:, j], P[:, j]), 4)}

    def macro(res, key):
        return round(float(np.mean([res[l][key] for l in LABELS])), 4)

    # IC bootstrap à 95 % sur la PR-AUC macro du test
    rng = np.random.default_rng(SEED)
    boots = []
    for _ in range(N_BOOT):
        idx = rng.integers(0, len(Yt), len(Yt))
        boots.append(np.mean([average_precision_score(Yt[idx, j], P[idx, j]) for j in range(len(LABELS))]))

    results = {
        "protocol": __doc__.split("Produit")[0].strip(),
        "n_train": int(len(tr)), "n_test": int(len(te)),
        "baseline0_constant": {
            "test_subset_accuracy_all_zero": round(float((Yt.sum(axis=1) == 0).mean()), 4),
            "test_pr_auc_macro_equals_mean_prevalence": round(float(Yt.mean(axis=0).mean()), 4),
            "test_roc_auc": 0.5},
        "chosen": chosen,
        "cv_oof": {"per_label": cv_res, "pr_auc_macro": macro(cv_res, "pr_auc"),
                   "roc_auc_mean": macro(cv_res, "roc_auc"), "f1_macro": macro(cv_res, "f1_at_threshold"),
                   "note": "C choisi sur ces mêmes prédictions OOF : estimation légèrement optimiste"},
        "test": {"per_label": test_res, "pr_auc_macro": macro(test_res, "pr_auc"),
                 "pr_auc_macro_ci95_bootstrap": [round(float(np.percentile(boots, 2.5)), 4),
                                                 round(float(np.percentile(boots, 97.5)), 4)],
                 "roc_auc_mean": macro(test_res, "roc_auc"),
                 "f1_macro_at_cv_thresholds": macro(test_res, "f1_at_cv_threshold")},
        "timings": timings, "seconds_total": round(time.time() - t0, 1),
    }
    if smoke:
        print(json.dumps(results["test"], indent=1), results["timings"])
        return
    (REPORTS / "baseline_results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False),
                                                   encoding="utf-8")
    pd.DataFrame(P, columns=LABELS).assign(id=te.id.values).to_parquet(
        DATA / "baseline_test_proba.parquet", index=False)
    print(json.dumps({k: v for k, v in results.items() if k != "protocol"}, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
