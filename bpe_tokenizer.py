"""Small dependency-free byte-level BPE tokenizer for Danya GPT."""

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
        raw = b"".join(self.token_bytes[int(token)] for token in tokens)
        return raw.decode("utf-8", errors="replace")

    def to_dict(self):
        return {"type": "bpe", "merges": [list(pair) for pair in self.merges]}

    @classmethod
    def from_dict(cls, data):
        return cls(data.get("merges", []))


