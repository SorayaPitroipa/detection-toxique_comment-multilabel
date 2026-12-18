"""Tests unitaires : encodage, modèles, pertes, métriques, configuration.

Usage : python -m pytest tests -q
"""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from metrics import ece, evaluate, f1_at, fit_temperature, sigmoid  # noqa: E402
from models import BiGRUAtt, Hybrid  # noqa: E402
from text_encoding import PAD, UNK, BPEEncoder, WordCharEncoder, case_features, split_words  # noqa: E402
from train import batches, load_config, loss_fn  # noqa: E402

TEXTS = ["You are an IDIOT, f*ck off", "hello world, nice edit", "Thanks for the id1ot edit"] * 30


def test_split_words_keeps_obfuscated_words():
    assert split_words("You f*ck id1ot, don't!") == ["You", "f*ck", "id1ot", ",", "don't", "!"]


def test_case_features():
    assert case_features("IDIOT") == [1.0, 0.0, 0.0, 0.0]
    assert case_features("Hello") == [0.0, 1.0, 0.0, 0.0]
    assert case_features("id1ot") == [0.0, 0.0, 1.0, 0.0]
    assert case_features("f*ck") == [0.0, 0.0, 0.0, 1.0]


def test_bpe_reserved_ids_and_truncation():
    enc = BPEEncoder(vocab_size=200, max_len=4).fit(TEXTS)
    out = enc.encode(["you are an idiot nice edit"])
    assert len(out[0]) == 4 and PAD not in out[0]


def test_wordchar_shapes_and_unknown_word():
    enc = WordCharEncoder(vocab_size=50, max_len=10, max_word_len=6).fit(TEXTS)
    w, c, k = enc.encode_one("You zzzunknownzzz")
    assert w.shape == (2,) and c.shape == (2, 6) and k.shape == (2, 4)
    assert w[1] == UNK


@pytest.mark.parametrize("arch", ["A", "D"])
def test_padding_does_not_change_prediction(arch):
    torch.manual_seed(0)
    model = (BiGRUAtt(vocab_size=100) if arch == "A" else Hybrid(vocab_size=100)).eval()
    w = torch.randint(2, 100, (1, 7))
    w_pad = torch.cat([w, torch.zeros(1, 5, dtype=torch.long)], dim=1)
    if arch == "A":
        a, b = model(w), model(w_pad)
    else:
        c = torch.randint(2, 256, (1, 7, 16))
        k = torch.rand(1, 7, 4)
        c_pad = torch.cat([c, torch.zeros(1, 5, 16, dtype=torch.long)], dim=1)
        k_pad = torch.cat([k, torch.zeros(1, 5, 4)], dim=1)
        a, b = model(w, c, k), model(w_pad, c_pad, k_pad)
    assert torch.allclose(a, b, atol=1e-5)


def test_loss_reduces_to_bce():
    logits, y = torch.randn(8, 6), torch.randint(0, 2, (8, 6)).float()
    bce = torch.nn.functional.binary_cross_entropy_with_logits(logits, y)
    cfg = {"type": "focal", "gamma": 0.0, "label_smoothing": 0.0}
    assert torch.allclose(loss_fn(logits, y, cfg, None), bce)


def test_label_smoothing_targets():
    logits, y = torch.zeros(1, 6), torch.ones(1, 6)
    cfg = {"type": "bce", "gamma": 0.0, "label_smoothing": 0.1}
    target = torch.full((1, 6), 0.95)
    expected = torch.nn.functional.binary_cross_entropy_with_logits(logits, target)
    assert torch.allclose(loss_fn(logits, y, cfg, None), expected)


def test_ece_and_f1():
    rng = np.random.default_rng(0)
    p = rng.uniform(size=200_000)
    y = (rng.uniform(size=p.size) < p).astype(float)
    assert ece(y, p) < 0.01
    assert f1_at(np.array([1, 0, 1]), np.array([0.9, 0.1, 0.2]), 0.5) == pytest.approx(2 / 3)


def test_temperature_recovers_scale():
    rng = np.random.default_rng(0)
    z = rng.normal(0, 3, size=(50_000, 6))
    y = (rng.uniform(size=z.shape) < sigmoid(z)).astype(np.float64)
    t = fit_temperature(z * 2.0, y)  # logits trop confiants d'un facteur 2
    assert np.allclose(t, 2.0, atol=0.1)


def test_evaluate_keys():
    rng = np.random.default_rng(0)
    Y = rng.integers(0, 2, size=(100, 6))
    r = evaluate(Y, rng.uniform(size=(100, 6)), thresholds=[0.5] * 6)
    assert set(r["macro"]) >= {"pr_auc", "roc_auc", "ece", "f1_at_threshold"}


def test_batches_cover_each_index_once():
    lengths = np.random.default_rng(0).integers(1, 50, size=1003)
    b = batches(1003, lengths, 64, True, np.random.default_rng(1))
    assert sorted(np.concatenate(b).tolist()) == list(range(1003))


def test_load_config_overrides(tmp_path):
    p = tmp_path / "c.json"
    p.write_text('{"loss": {"type": "bce", "gamma": 2.0}, "optim": {"clip": 1.0}}')
    cfg = load_config(str(p), ["loss.type=focal", "loss.gamma=0.5", "optim.clip=null"])
    assert cfg["loss"] == {"type": "focal", "gamma": 0.5} and cfg["optim"]["clip"] is None
