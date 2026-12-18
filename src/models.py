"""Architectures conçues pour l'étude (PyTorch).

A. BiGRUAtt : embedding de sous-mots -> 2 couches GRU bidirectionnelles -> pooling
   [attention additive ; max] -> MLP -> 6 logits.
D. Hybrid   : chaque mot = [embedding du mot ; CNN sur ses caractères (largeurs 2 à 5)
   + couche highway ; indicateurs de casse] -> 2 couches GRU bidirectionnelles ->
   pooling [attention ; max] -> MLP -> 6 logits.

Pooling : alpha = softmax(v^T tanh(W h_t)) ; z = [sum_t alpha_t h_t ; max_t h_t].
Les hyperparamètres par défaut sont ceux du point de départ de l'étude ; l'espace
exploré est décrit dans la note de cadrage.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

N_LABELS = 6


def run_rnn(rnn: nn.GRU, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """GRU sur séquences compactées : le remplissage n'influence pas les états cachés."""
    lengths = mask.sum(dim=1).clamp(min=1).cpu()
    packed = pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False)
    h, _ = rnn(packed)
    h, _ = pad_packed_sequence(h, batch_first=True, total_length=x.size(1))
    return h
N_CASE_FEATURES = 4  # tout en majuscules, initiale majuscule, contient un chiffre, contient un symbole


class AttnMaxPool(nn.Module):
    def __init__(self, dim: int, attn_dim: int = 128):
        super().__init__()
        self.proj = nn.Linear(dim, attn_dim)
        self.v = nn.Linear(attn_dim, 1, bias=False)

    def forward(self, h: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # h : (B, T, dim) ; mask : (B, T) booléen, True = position réelle
        scores = self.v(torch.tanh(self.proj(h))).squeeze(-1).masked_fill(~mask, float("-inf"))
        alpha = torch.softmax(scores, dim=1)
        attn = torch.bmm(alpha.unsqueeze(1), h).squeeze(1)
        mx = h.masked_fill(~mask.unsqueeze(-1), float("-inf")).max(dim=1).values
        return torch.cat([attn, mx], dim=-1)


class Head(nn.Module):
    def __init__(self, dim: int, hidden: int = 128, dropout: float = 0.3):
        super().__init__()
        self.net = nn.Sequential(nn.Dropout(dropout), nn.Linear(dim, hidden), nn.ReLU(),
                                 nn.Dropout(dropout), nn.Linear(hidden, N_LABELS))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


class BiGRUAtt(nn.Module):
    """Architecture A."""

    def __init__(self, vocab_size: int = 32_000, emb_dim: int = 200, hidden: int = 128,
                 layers: int = 2, dropout: float = 0.3, emb_dropout: float = 0.2):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.emb_drop = nn.Dropout1d(emb_dropout)  # dropout spatial : canaux entiers
        self.rnn = nn.GRU(emb_dim, hidden, num_layers=layers, batch_first=True,
                          bidirectional=True, dropout=dropout if layers > 1 else 0.0)
        self.pool = AttnMaxPool(2 * hidden)
        self.head = Head(4 * hidden, dropout=dropout)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        mask = tokens != 0
        x = self.emb_drop(self.emb(tokens).transpose(1, 2)).transpose(1, 2)
        h = run_rnn(self.rnn, x, mask)
        return self.head(self.pool(h, mask))


class Highway(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.h = nn.Linear(dim, dim)
        self.t = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        t = torch.sigmoid(self.t(x))
        return t * torch.relu(self.h(x)) + (1 - t) * x


class CharCNN(nn.Module):
    def __init__(self, n_chars: int = 256, char_dim: int = 32, filters: int = 50,
                 widths: tuple[int, ...] = (2, 3, 4, 5)):
        super().__init__()
        self.emb = nn.Embedding(n_chars, char_dim, padding_idx=0)
        self.convs = nn.ModuleList(nn.Conv1d(char_dim, filters, w, padding=w - 1) for w in widths)
        self.out_dim = filters * len(widths)
        self.highway = Highway(self.out_dim)

    def forward(self, chars: torch.Tensor) -> torch.Tensor:
        # chars : (B, T, C) -> (B, T, out_dim)
        b, t, c = chars.shape
        x = self.emb(chars.view(b * t, c)).transpose(1, 2)
        x = torch.cat([conv(x).max(dim=-1).values for conv in self.convs], dim=-1)
        return self.highway(x).view(b, t, -1)


class Hybrid(nn.Module):
    """Architecture D (proposée)."""

    def __init__(self, vocab_size: int = 32_000, emb_dim: int = 200, hidden: int = 128,
                 layers: int = 2, dropout: float = 0.3, emb_dropout: float = 0.2):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.chars = CharCNN()
        self.emb_drop = nn.Dropout1d(emb_dropout)
        in_dim = emb_dim + self.chars.out_dim + N_CASE_FEATURES
        self.rnn = nn.GRU(in_dim, hidden, num_layers=layers, batch_first=True,
                          bidirectional=True, dropout=dropout if layers > 1 else 0.0)
        self.pool = AttnMaxPool(2 * hidden)
        self.head = Head(4 * hidden, dropout=dropout)

    def forward(self, words: torch.Tensor, chars: torch.Tensor, case: torch.Tensor) -> torch.Tensor:
        mask = words != 0
        x = torch.cat([self.emb(words), self.chars(chars), case], dim=-1)
        x = self.emb_drop(x.transpose(1, 2)).transpose(1, 2)
        h = run_rnn(self.rnn, x, mask)
        return self.head(self.pool(h, mask))
