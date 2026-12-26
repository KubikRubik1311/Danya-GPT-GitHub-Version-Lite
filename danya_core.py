"""Danya GPT Core: compact decoder-only Transformer trained from scratch."""
from dataclasses import asdict, dataclass
from typing import Optional
import torch
import torch.nn as nn
import torch.nn.functional as F

class ByteTokenizer:
    """Fixed UTF-8 byte tokenizer. Vocabulary size: 256."""
    vocab_size = 256
    @staticmethod
    def encode(text: str) -> list[int]:
        return list(text.encode("utf-8"))
    @staticmethod
    def decode(tokens) -> str:
        if isinstance(tokens, torch.Tensor):
            tokens = tokens.detach().cpu().tolist()
        return bytes(int(t) for t in tokens).decode("utf-8", errors="replace")

class BPETokenizer:
    """Corpus-trained byte-level BPE tokenizer with a 256-byte fallback."""
    def __init__(self, merges=None):
        self.merges = [tuple(map(int, pair)) for pair in (merges or [])]
        self.ranks = {pair: 256 + i for i, pair in enumerate(self.merges)}
        self.vocab_size = 256 + len(self.merges)
        self.token_bytes = [bytes([i]) for i in range(256)]
        for left, right in self.merges:
            self.token_bytes.append(self.token_bytes[left] + self.token_bytes[right])

    @classmethod
    def train(cls, text, vocab_size=512, min_frequency=2):
        if not 256 <= vocab_size <= 4096:
            raise ValueError("vocab_size должен быть от 256 до 4096")
        if min_frequency < 1:
            raise ValueError("min_frequency должен быть не меньше 1")
        sequence = list(text.encode("utf-8"))
        merges = []
        while 256 + len(merges) < vocab_size and len(sequence) > 1:
            counts = {}
            for a, b in zip(sequence, sequence[1:]):
                pair = (a, b)
                counts[pair] = counts.get(pair, 0) + 1
            if not counts:
                break
            pair, frequency = max(counts.items(), key=lambda item: item[1])
            if frequency < min_frequency:
                break
            new_id = 256 + len(merges)
            merged = []
            i = 0
            while i < len(sequence):
                if i + 1 < len(sequence) and (sequence[i], sequence[i + 1]) == pair:
                    merged.append(new_id)
                    i += 2
                else:
                    merged.append(sequence[i])
                    i += 1
            sequence = merged
            merges.append(pair)
        return cls(merges)

    def encode(self, text):
        sequence = list(text.encode("utf-8"))
        for rank, (left, right) in enumerate(self.merges):
            merged = []
            i = 0
            while i < len(sequence):
                if i + 1 < len(sequence) and sequence[i] == left and sequence[i + 1] == right:
                    merged.append(256 + rank)
                    i += 2
                else:
                    merged.append(sequence[i])
                    i += 1
            sequence = merged
        return sequence

    def decode(self, tokens):
        if isinstance(tokens, torch.Tensor):
            tokens = tokens.detach().cpu().tolist()
        raw = b"".join(self.token_bytes[int(token)] for token in tokens)
        return raw.decode("utf-8", errors="replace")

    def to_dict(self):
        return {"type": "bpe", "merges": [list(pair) for pair in self.merges]}

    @classmethod
    def from_dict(cls, data):
        return cls(data.get("merges", []))


def tokenizer_from_dict(data):
    if not data or data.get("type") == "byte":
        return ByteTokenizer()
    if data.get("type") == "bpe":
        return BPETokenizer.from_dict(data)
    raise ValueError("Неизвестный формат токенизатора: " + str(data.get("type")))

@dataclass
class GPTConfig:
    vocab_size: int = 256
    block_size: int = 128
    n_layer: int = 2
    n_head: int = 4
    n_embd: int = 64
    dropout: float = 0.1
    def validate(self):
        if self.n_embd % self.n_head:
            raise ValueError("n_embd должен делиться на n_head")
        if min(self.block_size, self.n_layer, self.n_head, self.n_embd) < 1:
            raise ValueError("Размеры модели должны быть положительными")
        if not 0 <= self.dropout < 1:
            raise ValueError("dropout должен быть в диапазоне [0, 1)")

class CausalSelfAttention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.n_head = cfg.n_head
        self.head_dim = cfg.n_embd // cfg.n_head
        self.qkv = nn.Linear(cfg.n_embd, 3 * cfg.n_embd, bias=False)
        self.proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=False)
        self.attn_drop = nn.Dropout(cfg.dropout)
        self.resid_drop = nn.Dropout(cfg.dropout)
        mask = torch.tril(torch.ones(cfg.block_size, cfg.block_size))
        self.register_buffer("mask", mask.view(1, 1, cfg.block_size, cfg.block_size))
    def forward(self, x):
        b, t, c = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        def heads(z):
            return z.view(b, t, self.n_head, self.head_dim).transpose(1, 2)
        q, k, v = heads(q), heads(k), heads(v)
        scores = (q @ k.transpose(-2, -1)) * (self.head_dim ** -0.5)
        scores = scores.masked_fill(self.mask[:, :, :t, :t] == 0, float("-inf"))
        weights = self.attn_drop(F.softmax(scores, dim=-1))
        out = weights @ v
        out = out.transpose(1, 2).contiguous().view(b, t, c)
        return self.resid_drop(self.proj(out))

class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.n_embd)
        self.attn = CausalSelfAttention(cfg)
        self.ln2 = nn.LayerNorm(cfg.n_embd)
        self.ff = nn.Sequential(nn.Linear(cfg.n_embd, 4 * cfg.n_embd), nn.GELU(),
            nn.Linear(4 * cfg.n_embd, cfg.n_embd), nn.Dropout(cfg.dropout))
    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        return x + self.ff(self.ln2(x))

class DanyaGPT(nn.Module):
    """Decoder-only Transformer language model."""
    def __init__(self, config: Optional[GPTConfig] = None):
        super().__init__()
        self.config = config or GPTConfig()
        self.config.validate()
        c = self.config
        self.token_embedding = nn.Embedding(c.vocab_size, c.n_embd)
        self.position_embedding = nn.Embedding(c.block_size, c.n_embd)
        self.dropout = nn.Dropout(c.dropout)
        self.blocks = nn.Sequential(*(Block(c) for _ in range(c.n_layer)))
        self.final_norm = nn.LayerNorm(c.n_embd)
        self.lm_head = nn.Linear(c.n_embd, c.vocab_size, bias=False)
        self.lm_head.weight = self.token_embedding.weight
        self.apply(self._init_weights)
    @staticmethod
    def _init_weights(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)
    def forward(self, input_ids, targets=None):
        _, length = input_ids.shape
        if length > self.config.block_size:
            raise ValueError("Последовательность длиннее block_size")
        pos = torch.arange(length, device=input_ids.device)
        x = self.dropout(self.token_embedding(input_ids) + self.position_embedding(pos))
        logits = self.lm_head(self.final_norm(self.blocks(x)))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
        return logits, loss
    @torch.no_grad()
    def generate(self, input_ids, max_new_tokens=250, temperature=0.8, top_k=40):
        if temperature <= 0:
            raise ValueError("temperature должна быть больше нуля")
        self.eval()
        for _ in range(max_new_tokens):
            logits, _ = self(input_ids[:, -self.config.block_size:])
            logits = logits[:, -1, :] / temperature
            if top_k and 0 < top_k < logits.size(-1):
                cutoff = torch.topk(logits, top_k, dim=-1).values[:, [-1]]
                logits = logits.masked_fill(logits < cutoff, float("-inf"))
            next_id = torch.multinomial(F.softmax(logits, dim=-1), num_samples=1)
            input_ids = torch.cat((input_ids, next_id), dim=1)
        return input_ids
    def config_dict(self):
        return asdict(self.config)
