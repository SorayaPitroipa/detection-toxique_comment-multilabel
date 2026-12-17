"""Nombre de paramètres et latence d'inférence CPU des architectures A et D.

Latence : 1 thread CPU, lot de 1, poids aléatoires (la latence ne dépend pas des
valeurs des poids), longueurs fixes de 64 et 256 positions (sous-mots pour A, mots
pour D, 16 caractères par mot pour D). 20 passes de chauffe puis 300 passes mesurées.

Produit : reports/model_measures.json
Usage : python src/measure_models.py
"""
from __future__ import annotations

import json
import platform
import time
from pathlib import Path

import numpy as np
import torch

from models import BiGRUAtt, Hybrid, N_CASE_FEATURES

ROOT = Path(__file__).resolve().parents[1]
WARMUP, RUNS, CHARS_PER_WORD = 20, 300, 16


def n_params(m: torch.nn.Module) -> dict:
    total = sum(p.numel() for p in m.parameters())
    emb = m.emb.weight.numel()
    return {"total": total, "word_embedding": emb, "excluding_word_embedding": total - emb}


def latency(fn) -> dict:
    with torch.inference_mode():
        for _ in range(WARMUP):
            fn()
        t = []
        for _ in range(RUNS):
            s = time.perf_counter()
            fn()
            t.append((time.perf_counter() - s) * 1000)
    return {"p50_ms": round(float(np.percentile(t, 50)), 2), "p95_ms": round(float(np.percentile(t, 95)), 2)}


def on_mains_power() -> bool | None:
    """Windows : True si le secteur est branché (sur batterie, le CPU est bridé)."""
    try:
        import ctypes

        class Status(ctypes.Structure):
            _fields_ = [("ACLineStatus", ctypes.c_byte), ("BatteryFlag", ctypes.c_byte),
                        ("BatteryLifePercent", ctypes.c_byte), ("SystemStatusFlag", ctypes.c_byte),
                        ("BatteryLifeTime", ctypes.c_ulong), ("BatteryFullLifeTime", ctypes.c_ulong)]
        s = Status()
        ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(s))
        return {0: False, 1: True}.get(s.ACLineStatus)
    except (AttributeError, OSError):
        return None


def main() -> None:
    mains = on_mains_power()
    if mains is False:
        raise SystemExit("Sur batterie : latence non représentative. Brancher le secteur puis relancer.")
    torch.manual_seed(0)
    torch.set_num_threads(1)
    a, d = BiGRUAtt().eval(), Hybrid().eval()
    out = {"setup": __doc__.split("Produit")[0].strip(),
           "cpu": platform.processor(), "torch": torch.__version__, "on_mains_power": mains,
           "A_BiGRUAtt": {"params": n_params(a), "latency": {}},
           "D_Hybrid": {"params": n_params(d), "latency": {}}}
    for length in (64, 256):
        tok = torch.randint(1, 32_000, (1, length))
        ch = torch.randint(1, 256, (1, length, CHARS_PER_WORD))
        case = torch.rand(1, length, N_CASE_FEATURES)
        out["A_BiGRUAtt"]["latency"][f"len_{length}"] = latency(lambda: a(tok))
        out["D_Hybrid"]["latency"][f"len_{length}"] = latency(lambda: d(tok, ch, case))
    (ROOT / "reports" / "model_measures.json").write_text(json.dumps(out, indent=2, ensure_ascii=False),
                                                          encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "setup"}, indent=1))


if __name__ == "__main__":
    main()
