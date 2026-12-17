"""Normalisation, dédoublonnage (exact + MinHash) et découpage en 10 plis.

Règles (fixées avant exécution) :
  - Clé N2 : NFKC, minuscules, ponctuation -> espace, espaces fusionnés.
  - Doublons exacts : même clé N2.
  - Quasi-doublons : MinHash (128 permutations) sur 3-grammes de mots de la clé N2,
    LSH seuil 0,9, puis vérification Jaccard estimée >= 0,9. Regroupement glouton :
    chaque texte est comparé aux représentants déjà retenus (pas de chaînage).
  - Groupe dont les labels divergent : groupe entier retiré (labels ambigus).
  - Fuite : groupe du train dont un membre est doublon (exact ou approché) d'un
    commentaire du test noté -> groupe retiré.
  - Texte d'entrée des modèles : NFKC, URL -> <URL>, adresses IPv4 -> <IP>, casse conservée.
  - Plis : MultilabelStratifiedKFold(n_splits=10, shuffle=True, random_state=42).

Produit :
  data/processed/train_folds.parquet, data/processed/test.parquet
  reports/preprocess_stats.json

Usage : python src/preprocess_split.py
"""
from __future__ import annotations

import json
import re
import time
import unicodedata
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from datasketch import MinHash, MinHashLSH
from iterstrat.ml_stratifiers import MultilabelStratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "jigsaw"
OUT = ROOT / "data" / "processed"
REPORTS = ROOT / "reports"
LABELS = ["toxic", "severe_toxic", "obscene", "threat", "insult", "identity_hate"]
NUM_PERM, THRESHOLD, SEED, N_FOLDS = 128, 0.9, 42, 10

URL_RE = re.compile(r"(https?://\S+|www\.\S+)", re.IGNORECASE)
IP_RE = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")


def key_n2(s: str) -> str:
    s = unicodedata.normalize("NFKC", s).lower()
    s = re.sub(r"[^\w\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def model_text(s: str) -> str:
    s = unicodedata.normalize("NFKC", s)
    s = URL_RE.sub("<URL>", s)
    return IP_RE.sub("<IP>", s)


def shingles(key: str) -> list[bytes]:
    toks = key.split()
    if len(toks) < 3:
        return [key.encode("utf-8")]
    return [" ".join(toks[i:i + 3]).encode("utf-8") for i in range(len(toks) - 2)]


def minhash_values(key: str) -> np.ndarray:
    m = MinHash(num_perm=NUM_PERM, seed=1, scheme="affine32")
    m.update_batch(shingles(key))
    return m.hashvalues


def compute_minhashes(keys: list[str]) -> list[MinHash]:
    with Pool(4) as pool:
        vals = pool.map(minhash_values, keys, chunksize=2000)
    return [MinHash(num_perm=NUM_PERM, seed=1, hashvalues=v, scheme="affine32") for v in vals]


def main() -> None:
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    train = pd.read_csv(RAW / "train.csv")
    test = pd.read_csv(RAW / "test.csv").merge(pd.read_csv(RAW / "test_labels.csv"), on="id")
    test = test[(test[LABELS] != -1).all(axis=1)].reset_index(drop=True)
    n0 = len(train)
    train["key"] = train.comment_text.map(key_n2)
    test["key"] = test.comment_text.map(key_n2)

    # 1. Groupes exacts (clé N2)
    train["exact_gid"] = train.groupby("key", sort=False).ngroup()
    reps = train.drop_duplicates("exact_gid")[["exact_gid", "key"]].reset_index(drop=True)

    # 2. MinHash sur un représentant par groupe exact, regroupement glouton
    mh_train = compute_minhashes(reps.key.tolist())
    lsh = MinHashLSH(threshold=THRESHOLD, num_perm=NUM_PERM)
    cluster_of_exact = np.empty(len(reps), dtype=np.int64)
    for i, m in enumerate(mh_train):
        best = None
        for c in lsh.query(m):
            if m.jaccard(mh_train[c]) >= THRESHOLD:
                best = c
                break
        if best is None:
            lsh.insert(i, m)
            cluster_of_exact[i] = i
        else:
            cluster_of_exact[i] = cluster_of_exact[best]
    gid_to_cluster = dict(zip(reps.exact_gid, cluster_of_exact))
    train["cluster"] = train.exact_gid.map(gid_to_cluster)
    t_mh = time.time() - t0

    # 3. Fuite train -> test (exact ou approchée)
    test_keys = set(test.key)
    leak_exact = set(train.loc[train.key.isin(test_keys), "cluster"])
    test_unique = test.drop_duplicates("key").key.tolist()
    mh_test = compute_minhashes(test_unique)
    lsh_test = MinHashLSH(threshold=THRESHOLD, num_perm=NUM_PERM)
    for j, m in enumerate(mh_test):
        lsh_test.insert(j, m)
    leak_near, leak_match = set(), {}
    for i, m in enumerate(mh_train):
        for j in lsh_test.query(m):
            if m.jaccard(mh_test[j]) >= THRESHOLD:
                leak_near.add(cluster_of_exact[i])
                leak_match.setdefault(reps.key[i], test_unique[j])
                break
    leak_clusters = leak_exact | leak_near

    # 4. Cohérence des labels par groupe
    sizes = train.groupby("cluster").size()
    multi = sizes[sizes > 1].index
    n_unique_labels = train[train.cluster.isin(multi)].groupby("cluster")[LABELS].nunique()
    contradictory = set(n_unique_labels[(n_unique_labels > 1).any(axis=1)].index)
    exact_sizes = train.groupby("exact_gid").size()

    drop_contra = train.cluster.isin(contradictory)
    drop_leak = train.cluster.isin(leak_clusters) & ~drop_contra
    keep_mask = ~(drop_contra | drop_leak)
    kept = train[keep_mask].drop_duplicates("cluster", keep="first").reset_index(drop=True)
    removed_redundant = int(keep_mask.sum() - len(kept))

    # Journal des suppressions (traçabilité)
    first_key = train.drop_duplicates("cluster").set_index("cluster").key
    reason = np.where(drop_contra, "contradictory", np.where(drop_leak, "leak_test", "redundant_copy"))
    removed = train[~train.id.isin(kept.id)].assign(reason=reason[~train.id.isin(kept.id).to_numpy()])
    removed["cluster_rep_key"] = removed.cluster.map(first_key)
    removed["matched_test_key"] = removed.key.map(leak_match)
    removed[["id", "reason", "cluster", "key", "cluster_rep_key", "matched_test_key", *LABELS]].to_csv(
        OUT / "dedup_log.csv", index=False)

    stats = {
        "rules": __doc__.split("Produit")[0].strip(),
        "n_train_raw": n0,
        "n_exact_groups_size_gt1": int((exact_sizes > 1).sum()),
        "n_rows_in_exact_groups_size_gt1": int(exact_sizes[exact_sizes > 1].sum()),
        "n_clusters_size_gt1_after_minhash": int(len(multi)),
        "n_rows_in_clusters_size_gt1": int(sizes[multi].sum()),
        "n_contradictory_clusters": len(contradictory),
        "rows_removed_contradictory": int(drop_contra.sum()),
        "positives_removed_contradictory": {l: int(train.loc[drop_contra, l].sum()) for l in LABELS},
        "n_leak_clusters_exact": len(leak_exact),
        "n_leak_clusters_near_only": len(leak_near - leak_exact),
        "rows_removed_leak": int(drop_leak.sum()),
        "rows_removed_redundant_copies": removed_redundant,
        "n_train_final": int(len(kept)),
        "n_test": int(len(test)),
        "test_duplicate_keys_within_test": int(test.key.duplicated().sum()),
        "prevalence_train_final_pct": {l: round(100 * kept[l].mean(), 3) for l in LABELS},
        "seconds_minhash_train": round(t_mh, 1),
    }

    # 5. Plis
    kept["fold"] = -1
    mskf = MultilabelStratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    for f, (_, idx) in enumerate(mskf.split(np.zeros(len(kept)), kept[LABELS].to_numpy())):
        kept.loc[idx, "fold"] = f
    glob = kept[LABELS].mean()
    per_fold = kept.groupby("fold")[LABELS].mean()
    dev = (per_fold - glob).abs() * 100
    stats["folds"] = {
        "sizes": kept.fold.value_counts().sort_index().tolist(),
        "max_abs_prevalence_deviation_pct_points": round(float(dev.to_numpy().max()), 4),
        "max_abs_deviation_per_label_pct_points": dev.max().round(4).to_dict(),
        "positives_per_fold": kept.groupby("fold")[LABELS].sum().to_dict(orient="list"),
    }

    kept["text"] = kept.comment_text.map(model_text)
    test["text"] = test.comment_text.map(model_text)
    cols = ["id", "text", *LABELS]
    kept[cols + ["fold"]].to_parquet(OUT / "train_folds.parquet", index=False)
    test[cols].to_parquet(OUT / "test.parquet", index=False)
    stats["seconds_total"] = round(time.time() - t0, 1)
    (REPORTS / "preprocess_stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False),
                                                   encoding="utf-8")
    print(json.dumps({k: v for k, v in stats.items() if k != "rules"}, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
