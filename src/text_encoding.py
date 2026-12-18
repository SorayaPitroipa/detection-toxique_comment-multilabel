"""Encodage des textes pour les architectures A et D.

A : BPE appris sur les textes d'entraînement (minuscules, NFKC), vocabulaire de 32 000.
D : mots appris sur les textes d'entraînement + caractères de chaque mot + 4 indicateurs de casse.
    Découpage : un mot garde ses symboles internes (« f*ck », « id1ot », « don't ») ;
    la ponctuation isolée forme ses propres jetons.

Identifiants réservés : 0 = remplissage, 1 = inconnu. Les vocabulaires ne sont appris
que sur la partie d'entraînement : jamais sur la validation ni sur le test.
"""
from __future__ import annotations

import re
import unicodedata
from collections import Counter

import numpy as np
from tokenizers import Tokenizer, models, normalizers, pre_tokenizers, trainers

PAD, UNK = 0, 1
WORD_RE = re.compile(r"\w+(?:[^\w\s]+\w+)*|[^\w\s]")


def split_words(text: str) -> list[str]:
    return WORD_RE.findall(unicodedata.normalize("NFKC", text))


def case_features(word: str) -> list[float]:
    letters = [c for c in word if c.isalpha()]
    all_caps = len(letters) >= 2 and all(c.isupper() for c in letters)
    initial = bool(letters) and word[0].isupper() and not all_caps
    digit = any(c.isdigit() for c in word) and bool(letters)
    symbol = bool(re.search(r"\w[^\w\s]+\w", word))
    return [float(all_caps), float(initial), float(digit), float(symbol)]


class BPEEncoder:
    """Architecture A."""

    def __init__(self, vocab_size: int = 32_000, max_len: int = 256):
        self.vocab_size, self.max_len = vocab_size, max_len
        self.tok: Tokenizer | None = None

    def fit(self, texts) -> "BPEEncoder":
        tok = Tokenizer(models.BPE(unk_token="[UNK]"))
        tok.normalizer = normalizers.Sequence([normalizers.NFKC(), normalizers.Lowercase()])
        tok.pre_tokenizer = pre_tokenizers.Whitespace()
        trainer = trainers.BpeTrainer(vocab_size=self.vocab_size, special_tokens=["[PAD]", "[UNK]"],
                                      min_frequency=2, show_progress=False)
        tok.train_from_iterator(texts, trainer=trainer)
        assert tok.token_to_id("[PAD]") == PAD and tok.token_to_id("[UNK]") == UNK
        self.tok = tok
        return self

    def encode(self, texts) -> list[np.ndarray]:
        out = []
        for e in self.tok.encode_batch(list(texts)):
            ids = e.ids[: self.max_len] or [UNK]
            out.append(np.asarray(ids, dtype=np.int32))
        return out


class WordCharEncoder:
    """Architecture D."""

    def __init__(self, vocab_size: int = 32_000, n_chars: int = 256, max_len: int = 256,
                 max_word_len: int = 16):
        self.vocab_size, self.n_chars = vocab_size, n_chars
        self.max_len, self.max_word_len = max_len, max_word_len
        self.word2id: dict[str, int] = {}
        self.char2id: dict[str, int] = {}

    def fit(self, texts) -> "WordCharEncoder":
        words, chars = Counter(), Counter()
        for t in texts:
            ws = split_words(t)
            words.update(w.lower() for w in ws)
            chars.update(c for w in ws for c in w)
        self.word2id = {w: i + 2 for i, (w, _) in enumerate(words.most_common(self.vocab_size - 2))}
        self.char2id = {c: i + 2 for i, (c, _) in enumerate(chars.most_common(self.n_chars - 2))}
        return self

    def encode_one(self, text: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        ws = split_words(text)[: self.max_len] or ["?"]
        word_ids = np.array([self.word2id.get(w.lower(), UNK) for w in ws], dtype=np.int32)
        char_ids = np.zeros((len(ws), self.max_word_len), dtype=np.int16)
        for i, w in enumerate(ws):
            ids = [self.char2id.get(c, UNK) for c in w[: self.max_word_len]]
            char_ids[i, : len(ids)] = ids
        case = np.array([case_features(w) for w in ws], dtype=np.float32)
        return word_ids, char_ids, case

    def encode(self, texts) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
        return [self.encode_one(t) for t in texts]
