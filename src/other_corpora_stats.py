"""Statistiques des corpus complémentaires (HateXplain, Davidson et al., YouTube Spam).

Sources (téléchargement direct, publiques) :
  HateXplain : https://raw.githubusercontent.com/hate-alert/HateXplain/master/Data/dataset.json
  Davidson   : https://raw.githubusercontent.com/t-davidson/hate-speech-and-offensive-language/master/data/labeled_data.csv
  YouTube    : https://archive.ics.uci.edu/static/public/380/youtube+spam+collection.zip

Règles :
  HateXplain : label final = vote majoritaire des annotateurs ; sans majorité -> « indécis ».
  Davidson   : colonne `class` (0 = haine, 1 = offensant, 2 = aucun).
  YouTube    : colonne `CLASS` (1 = spam), fichiers du dossier __MACOSX ignorés.

Produit : reports/other_corpora_stats.json ; ajoute les empreintes à data/raw/MANIFEST.sha256
Usage : python src/other_corpora_stats.py
"""
from __future__ import annotations

import hashlib
import io
import json
import zipfile
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
FILES = ["hatexplain/dataset.json", "davidson/labeled_data.csv", "youtube_spam/youtube_spam_collection.zip"]


def pct(counter: Counter, total: int) -> dict:
    return {k: {"n": v, "pct": round(100 * v / total, 2)} for k, v in counter.most_common()}


def main() -> None:
    stats = {}

    data = json.loads((RAW / FILES[0]).read_text(encoding="utf-8"))
    labels, sources, n_ann = Counter(), Counter(), Counter()
    for pid, post in data.items():
        votes = Counter(a["label"] for a in post["annotators"])
        n_ann[len(post["annotators"])] += 1
        top, c = votes.most_common(1)[0]
        majority = top if c > len(post["annotators"]) / 2 else "undecided"
        labels[majority] += 1
        sources[pid.rsplit("_", 1)[-1]] += 1
    decided = sum(v for k, v in labels.items() if k != "undecided")
    stats["hatexplain"] = {
        "n_posts": len(data), "by_source": dict(sources), "annotators_per_post": dict(n_ann),
        "majority_label": pct(labels, len(data)),
        "decided_only": pct(Counter({k: v for k, v in labels.items() if k != "undecided"}), decided),
    }

    dav = pd.read_csv(RAW / FILES[1])
    names = {0: "hate_speech", 1: "offensive_language", 2: "neither"}
    stats["davidson"] = {"n_tweets": int(len(dav)),
                         "class": pct(Counter(dav["class"].map(names)), len(dav))}

    frames = []
    with zipfile.ZipFile(RAW / FILES[2]) as z:
        for name in z.namelist():
            if name.endswith(".csv") and not name.startswith("__MACOSX"):
                frames.append(pd.read_csv(io.BytesIO(z.read(name))).assign(video=name))
    yt = pd.concat(frames, ignore_index=True)
    stats["youtube_spam"] = {"n_comments": int(len(yt)), "n_videos": len(frames),
                             "spam": pct(Counter(yt.CLASS.map({1: "spam", 0: "ham"})), len(yt))}

    (ROOT / "reports" / "other_corpora_stats.json").write_text(
        json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")

    manifest = RAW / "MANIFEST.sha256"
    lines = [l for l in manifest.read_text(encoding="utf-8").splitlines() if l.split("  ")[1] not in FILES]
    for f in FILES:
        lines.append(f"{hashlib.sha256((RAW / f).read_bytes()).hexdigest()}  {f}")
    manifest.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(stats, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
