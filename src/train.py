"""Entraînement et évaluation des architectures A et D.

Une configuration JSON décrit une expérience ; chaque levier de l'étude en est un champ
(voir configs/D_default.json). Le meilleur epoch est choisi sur la PR-AUC macro du pli
de validation. La température et les seuils par label sont appris sur la validation.
Le test n'est évalué que si la configuration contient "eval_test": true.

Sorties, dans runs/<nom>/seed<graine>/ :
  result.json   configuration, courbes, métriques de validation (et de test), durées
  probs.npz     probabilités calibrées de validation (et de test), en float16

Usage :
  python src/train.py configs/D_default.json --seeds 0 1 2
  python src/train.py configs/D_default.json --seeds 0 --set subsample=20000 optim.epochs=1
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import pickle
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from metrics import LABELS, best_f1_threshold, evaluate, fit_temperature, sigmoid
from models import BiGRUAtt, Hybrid
from text_encoding import BPEEncoder, WordCharEncoder

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
CACHE = DATA / "cache"


# ---------- configuration ----------

def load_config(path: str, overrides: list[str]) -> dict:
    cfg = json.loads(Path(path).read_text(encoding="utf-8"))
    for item in overrides:
        key, value = item.split("=", 1)
        node = cfg
        *parents, last = key.split(".")
        for k in parents:
            node = node[k]
        try:
            node[last] = json.loads(value)  # nombres, booléens, listes
        except json.JSONDecodeError:
            node[last] = value  # texte, ex. loss.type=focal
    return cfg


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ---------- données ----------

def load_splits(cfg: dict) -> dict:
    tr = pd.read_parquet(DATA / "train_folds.parquet")
    if cfg.get("subsample"):
        tr = tr.sample(n=cfg["subsample"], random_state=0)  # même sous-échantillon quelle que soit la graine
    train = tr[tr.fold.isin(cfg["train_folds"])].reset_index(drop=True)
    val = tr[tr.fold == cfg["val_fold"]].reset_index(drop=True)
    splits = {"train": train, "val": val}
    if cfg.get("eval_test"):
        splits["test"] = pd.read_parquet(DATA / "test.parquet")
    return splits


def encode_splits(cfg: dict, splits: dict) -> dict:
    """Vocabulaire appris sur le train seul ; résultat mis en cache par configuration d'encodage."""
    key = json.dumps({"arch": cfg["arch"], "enc": cfg["encoding"], "folds": cfg["train_folds"],
                      "val": cfg["val_fold"], "sub": cfg.get("subsample"),
                      "splits": sorted(splits)}, sort_keys=True)
    path = CACHE / f"{cfg['arch']}_{hashlib.sha1(key.encode()).hexdigest()[:12]}.pkl"
    if path.exists():
        return pickle.loads(path.read_bytes())
    enc_cfg = cfg["encoding"]
    if cfg["arch"] == "A":
        enc = BPEEncoder(enc_cfg["vocab_size"], enc_cfg["max_len"])
    else:
        enc = WordCharEncoder(enc_cfg["vocab_size"], max_len=enc_cfg["max_len"])
    enc.fit(splits["train"].text.tolist())
    out = {name: {"x": enc.encode(df.text.tolist()), "y": df[LABELS].to_numpy(np.float32)}
           for name, df in splits.items()}
    CACHE.mkdir(parents=True, exist_ok=True)
    path.write_bytes(pickle.dumps(out, protocol=4))
    return out


def batches(n: int, lengths: np.ndarray, batch_size: int, shuffle: bool, rng: np.random.Generator):
    """Lots de longueurs voisines pour limiter le remplissage ; ordre des lots aléatoire à l'entraînement."""
    idx = rng.permutation(n) if shuffle else np.arange(n)
    chunk = batch_size * 50
    out = []
    for s in range(0, n, chunk):
        c = idx[s:s + chunk]
        c = c[np.argsort(lengths[c], kind="stable")]
        out += [c[i:i + batch_size] for i in range(0, len(c), batch_size)]
    if shuffle:
        rng.shuffle(out)
    return out


def collate(arch: str, xs: list, ids: np.ndarray, device) -> tuple:
    T = max(len(xs[i]) if arch == "A" else len(xs[i][0]) for i in ids)
    if arch == "A":
        tok = np.zeros((len(ids), T), dtype=np.int64)
        for r, i in enumerate(ids):
            tok[r, : len(xs[i])] = xs[i]
        return (torch.from_numpy(tok).to(device),)
    w = np.zeros((len(ids), T), dtype=np.int64)
    c = np.zeros((len(ids), T, xs[ids[0]][1].shape[1]), dtype=np.int64)
    k = np.zeros((len(ids), T, 4), dtype=np.float32)
    for r, i in enumerate(ids):
        wi, ci, ki = xs[i]
        w[r, : len(wi)], c[r, : len(wi)], k[r, : len(wi)] = wi, ci, ki
    return tuple(torch.from_numpy(a).to(device) for a in (w, c, k))


# ---------- modèle, perte, optimisation ----------

def build_model(cfg: dict) -> torch.nn.Module:
    m = cfg["model"]
    cls = BiGRUAtt if cfg["arch"] == "A" else Hybrid
    return cls(vocab_size=cfg["encoding"]["vocab_size"], emb_dim=m["emb_dim"], hidden=m["hidden"],
               layers=m["layers"], dropout=m["dropout"], emb_dropout=m["emb_dropout"])


def pos_weights(Y: np.ndarray, kind: str) -> torch.Tensor | None:
    if kind == "none":
        return None
    pos = Y.sum(axis=0)
    ratio = (len(Y) - pos) / np.maximum(pos, 1)
    w = np.sqrt(ratio) if kind == "sqrt" else ratio
    return torch.tensor(w, dtype=torch.float32)


def loss_fn(logits, y, cfg_loss: dict, pw):
    eps = cfg_loss["label_smoothing"]
    target = y * (1 - eps) + eps / 2
    loss = F.binary_cross_entropy_with_logits(logits, target, pos_weight=pw, reduction="none")
    if cfg_loss["type"] == "focal":
        p = torch.sigmoid(logits)
        p_t = p * y + (1 - p) * (1 - y)
        loss = loss * (1 - p_t).pow(cfg_loss["gamma"])
    return loss.mean()


def optimizer_and_schedule(model, cfg_opt: dict, total_steps: int):
    decay = [p for p in model.parameters() if p.ndim > 1]
    no_decay = [p for p in model.parameters() if p.ndim <= 1]  # biais : sans weight decay
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": cfg_opt["weight_decay"]},
                             {"params": no_decay, "weight_decay": 0.0}], lr=cfg_opt["lr"])
    warm = int(cfg_opt["warmup_frac"] * total_steps)

    def factor(step: int) -> float:
        if step < warm:
            return (step + 1) / warm
        progress = (step - warm) / max(1, total_steps - warm)
        if cfg_opt["schedule"] == "cosine":
            return 0.5 * (1 + math.cos(math.pi * progress))
        if cfg_opt["schedule"] == "linear":
            return 1 - progress
        return 1.0

    return opt, torch.optim.lr_scheduler.LambdaLR(opt, factor)


@torch.no_grad()
def predict_logits(model, arch, data, batch_size, device) -> np.ndarray:
    model.eval()
    xs = data["x"]
    lengths = np.array([len(x) if arch == "A" else len(x[0]) for x in xs])
    out = np.zeros((len(xs), len(LABELS)), dtype=np.float64)
    for ids in batches(len(xs), lengths, batch_size * 4, False, np.random.default_rng(0)):
        out[ids] = model(*collate(arch, xs, ids, device)).float().cpu().numpy()
    return out


# ---------- expérience ----------

def run(cfg: dict, seed: int, out_dir: Path) -> dict:
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()
    splits = load_splits(cfg)
    data = encode_splits(cfg, splits)
    t_enc = time.time() - t0
    arch, opt_cfg = cfg["arch"], cfg["optim"]
    tr = data["train"]
    lengths = np.array([len(x) if arch == "A" else len(x[0]) for x in tr["x"]])
    model = build_model(cfg).to(device)
    pw = pos_weights(tr["y"], cfg["loss"]["class_weights"])
    pw = pw.to(device) if pw is not None else None
    steps_per_epoch = math.ceil(len(tr["x"]) / opt_cfg["batch_size"])
    opt, sched = optimizer_and_schedule(model, opt_cfg, steps_per_epoch * opt_cfg["epochs"])
    rng = np.random.default_rng(seed)

    history, best = [], {"pr_auc": -1.0}
    for epoch in range(opt_cfg["epochs"]):
        model.train()
        te = time.time()
        total, grad_norms = 0.0, []
        for ids in batches(len(tr["x"]), lengths, opt_cfg["batch_size"], True, rng):
            x = collate(arch, tr["x"], ids, device)
            y = torch.from_numpy(tr["y"][ids]).to(device)
            loss = loss_fn(model(*x), y, cfg["loss"], pw)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            clip = opt_cfg["clip"]
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), clip if clip else float("inf"))
            grad_norms.append(float(gn))
            opt.step()
            sched.step()
            total += loss.item() * len(ids)
        val_logits = predict_logits(model, arch, data["val"], opt_cfg["batch_size"], device)
        val_pr = evaluate(data["val"]["y"], sigmoid(val_logits))["macro"]["pr_auc"]
        history.append({"epoch": epoch + 1, "train_loss": total / len(tr["x"]), "val_pr_auc_macro": val_pr,
                        "grad_norm_median": float(np.median(grad_norms)),
                        "grad_norm_max": float(np.max(grad_norms)), "seconds": time.time() - te})
        print(f"  graine {seed} epoch {epoch + 1} : perte {history[-1]['train_loss']:.4f}, "
              f"PR-AUC val {val_pr:.4f}, {history[-1]['seconds']:.0f} s", flush=True)
        if val_pr > best["pr_auc"]:
            best = {"pr_auc": val_pr, "epoch": epoch + 1, "state": copy.deepcopy(model.state_dict())}

    model.load_state_dict(best["state"])
    val_logits = predict_logits(model, arch, data["val"], opt_cfg["batch_size"], device)
    temps = fit_temperature(val_logits, data["val"]["y"])
    p_val_raw, p_val = sigmoid(val_logits), sigmoid(val_logits / temps)
    thresholds = [best_f1_threshold(data["val"]["y"][:, j], p_val[:, j])[0] for j in range(len(LABELS))]
    result = {
        "config": cfg, "seed": seed, "device": str(device),
        "n_params": sum(p.numel() for p in model.parameters()),
        "n_train": len(tr["x"]), "n_val": len(data["val"]["x"]),
        "history": history, "best_epoch": best["epoch"],
        "temperatures": temps.tolist(), "thresholds": thresholds,
        "val_uncalibrated": evaluate(data["val"]["y"], p_val_raw),
        "val": evaluate(data["val"]["y"], p_val, thresholds),
        "seconds_encoding": t_enc,
    }
    arrays = {"val": p_val}
    if "test" in data:
        p_test = sigmoid(predict_logits(model, arch, data["test"], opt_cfg["batch_size"], device) / temps)
        result["test"] = evaluate(data["test"]["y"], p_test, thresholds)
        arrays["test"] = p_test
    result["seconds_total"] = time.time() - t0
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "result.json").write_text(json.dumps(result, indent=1, ensure_ascii=False),
                                         encoding="utf-8", newline="\n")
    np.savez_compressed(out_dir / "probs.npz", **arrays)
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--set", nargs="*", default=[], help="surcharges cle.sous_cle=valeur")
    ap.add_argument("--name", default=None, help="nom du dossier dans runs/")
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    name = args.name or Path(args.config).stem
    for seed in args.seeds:
        print(f"{name}, graine {seed}", flush=True)
        r = run(cfg, seed, ROOT / "runs" / name / f"seed{seed}")
        msg = f"  -> PR-AUC macro val {r['val']['macro']['pr_auc']:.4f}"
        if "test" in r:
            msg += f", test {r['test']['macro']['pr_auc']:.4f}"
        print(msg + f" ({r['seconds_total']:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
