"""Exploration du corpus Jigsaw Toxic Comment 2018.

Produit :
  data/raw/MANIFEST.sha256        empreintes SHA-256 des fichiers bruts
  reports/eda_stats.json          toutes les statistiques, avec leur définition
  reports/figures/fig1_*.png      prévalences et termes d'identité

Usage : python src/eda_jigsaw.py
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "jigsaw"
REPORTS = ROOT / "reports"
FIG = REPORTS / "figures"
LABELS = ["toxic", "severe_toxic", "obscene", "threat", "insult", "identity_hate"]
SPECIFIC = LABELS[1:]

# Termes d'identité (liste fixée à l'avance, correspondance mot entier, insensible à la casse)
IDENTITY_TERMS = ["gay", "lesbian", "mexican", "jew", "jewish", "muslim", "islam",
                  "christian", "black", "white", "asian", "immigrant", "woman", "women"]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load() -> tuple[pd.DataFrame, pd.DataFrame, int]:
    train = pd.read_csv(RAW / "train.csv")
    test = pd.read_csv(RAW / "test.csv").merge(pd.read_csv(RAW / "test_labels.csv"), on="id")
    n_test_all = len(test)
    test = test[(test[LABELS] != -1).all(axis=1)].reset_index(drop=True)
    return train, test, n_test_all


def shouting(text: str) -> bool:
    """Définition : au moins 10 lettres et au moins 50 % de majuscules parmi les lettres."""
    letters = [c for c in text if c.isalpha()]
    if len(letters) < 10:
        return False
    return sum(c.isupper() for c in letters) / len(letters) >= 0.5


def label_stats(df: pd.DataFrame) -> dict:
    y = df[LABELS].to_numpy()
    n_lab = y.sum(axis=1)
    any_specific = df[SPECIFIC].sum(axis=1) > 0
    return {
        "n": int(len(df)),
        "prevalence_pct": {l: round(100 * df[l].mean(), 3) for l in LABELS},
        "any_label_pct": round(100 * (n_lab > 0).mean(), 3),
        "two_or_more_labels_pct": round(100 * (n_lab >= 2).mean(), 3),
        "pct_toxic_among_specific_label": round(100 * df.loc[any_specific, "toxic"].mean(), 3),
        "violations_severe_without_toxic": int(((df.severe_toxic == 1) & (df.toxic == 0)).sum()),
        "violations_any_specific_without_toxic": int((any_specific & (df.toxic == 0)).sum()),
        "label_correlation": pd.DataFrame(y, columns=LABELS).corr().round(3).to_dict(),
    }


def length_stats(text: pd.Series) -> dict:
    words = text.str.split().str.len()
    chars = text.str.len()
    return {
        "words_median": float(words.median()), "words_p95": float(words.quantile(0.95)),
        "chars_median": float(chars.median()), "chars_max": int(chars.max()),
        "empty_or_whitespace": int((text.str.strip() == "").sum()),
    }


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)

    # 1. Manifeste SHA-256
    files = sorted(p for p in RAW.iterdir() if p.is_file())
    manifest = {p.name: sha256(p) for p in files}
    (ROOT / "data" / "raw" / "MANIFEST.sha256").write_text(
        "".join(f"{h}  jigsaw/{n}\n" for n, h in manifest.items()), encoding="utf-8", newline="\n")

    train, test, n_test_all = load()
    stats: dict = {"files_sha256": manifest}

    # 2. Labels
    stats["train"] = label_stats(train)
    stats["test"] = label_stats(test)
    stats["test"]["n_rows_test_csv"] = n_test_all
    stats["test"]["n_excluded_label_minus1"] = n_test_all - len(test)

    # 3. Longueurs
    stats["length_train"] = length_stats(train.comment_text)
    stats["missing_comment_text"] = {"train": int(train.comment_text.isna().sum()),
                                     "test": int(test.comment_text.isna().sum())}

    # 4. Majuscules « criées »
    sh = train.comment_text.map(shouting)
    stats["shouting"] = {
        "definition": ">= 10 lettres et >= 50 % de majuscules parmi les lettres",
        "pct_among_toxic": round(100 * sh[train.toxic == 1].mean(), 3),
        "pct_among_non_toxic": round(100 * sh[train.toxic == 0].mean(), 3),
    }

    # 5. Termes d'identité
    lower = train.comment_text.str.lower()
    ident = {}
    for term in IDENTITY_TERMS:
        m = lower.str.contains(rf"\b{re.escape(term)}\b", regex=True)
        ident[term] = {"n": int(m.sum()),
                       "pct_toxic": round(100 * train.loc[m, "toxic"].mean(), 2) if m.any() else None}
    stats["identity_terms_train"] = {
        "definition": "commentaires du train contenant le terme (mot entier, minuscules) ; part avec toxic = 1",
        "global_toxic_pct": round(100 * train.toxic.mean(), 2),
        "terms": ident,
    }

    # 6. Doublons exacts (texte identique après suppression des espaces en début et fin)
    key = train.comment_text.str.strip()
    dup_mask = key.duplicated(keep=False)
    groups = train[dup_mask].assign(k=key[dup_mask]).groupby("k")[LABELS]
    contradictory = int((groups.nunique() > 1).any(axis=1).sum())
    test_keys = set(test.comment_text.str.strip())
    stats["exact_duplicates"] = {
        "definition": "comment_text identique après strip()",
        "train_rows_in_dup_groups": int(dup_mask.sum()),
        "train_dup_groups": int(groups.ngroups),
        "train_rows_removable_keep_first": int(key.duplicated().sum()),
        "dup_groups_with_contradictory_labels": contradictory,
        "train_rows_also_in_labeled_test": int(key.isin(test_keys).sum()),
    }

    (REPORTS / "eda_stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False),
                                            encoding="utf-8", newline="\n")

    # Figure 1a : prévalences train vs test
    fig, ax = plt.subplots(figsize=(6, 3.5))
    idx = np.arange(len(LABELS))
    tr = [stats["train"]["prevalence_pct"][l] for l in LABELS]
    te = [stats["test"]["prevalence_pct"][l] for l in LABELS]
    ax.barh(idx - 0.2, tr, 0.4, label="train")
    ax.barh(idx + 0.2, te, 0.4, label="test (labels != -1)")
    ax.set_yticks(idx, LABELS)
    ax.invert_yaxis()
    ax.set_xscale("log")
    ax.set_xlabel("commentaires positifs (%, échelle log)")
    for i, (a, b) in enumerate(zip(tr, te)):
        ax.text(a, i - 0.2, f" {a:.2f} %", va="center", fontsize=7)
        ax.text(b, i + 0.2, f" {b:.2f} %", va="center", fontsize=7)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "fig1a_prevalences.png", dpi=200)

    # Figure 1b : toxicité selon le terme d'identité
    items = sorted(((t, v) for t, v in ident.items() if v["n"] >= 50),
                   key=lambda kv: kv[1]["pct_toxic"], reverse=True)
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.barh([t for t, _ in items], [v["pct_toxic"] for _, v in items])
    g = stats["identity_terms_train"]["global_toxic_pct"]
    ax.axvline(g, ls="--", c="k", lw=1, label=f"taux global : {g:.2f} %".replace(".", ","))
    ax.legend(fontsize=8, loc="lower right", title="termes avec n >= 50", title_fontsize=7)
    for i, (_, v) in enumerate(items):
        ax.text(v["pct_toxic"], i, f" {v['pct_toxic']:.0f} % (n={v['n']})", va="center", fontsize=7)
    ax.invert_yaxis()
    ax.set_xlabel("part de toxic parmi les commentaires qui mentionnent le terme (%)")
    fig.tight_layout()
    fig.savefig(FIG / "fig1b_identity.png", dpi=200)

    print(json.dumps({k: v for k, v in stats.items() if k != "files_sha256"}, indent=1,
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
