class CharTokenizer:
    """Character-level tokenizer: each unique character gets one id."""

    def __init__(self, chars):
        self.chars = list(chars)
        self.vocab_size = len(self.chars)
        self.encode_map = {ch: i for i, ch in enumerate(self.chars)}
        self.decode_map = {i: ch for i, ch in enumerate(self.chars)}

    @classmethod
    def from_text(cls, text):
        return cls(sorted(set(text)))

    def encode(self, text):
        bad = sorted({ch for ch in text if ch not in self.encode_map})
        if bad:
            raise ValueError(
                f"Unsupported character(s): {bad!r}. "
                f"Vocabulary has {self.vocab_size} characters."
            )
        return [self.encode_map[ch] for ch in text]

    def decode(self, ids):
        return "".join(self.decode_map[i] for i in ids)

    def try_encode(self, text):
        """Return (ids, unsupported_chars) without raising."""
        bad = sorted({ch for ch in text if ch not in self.encode_map})
        if bad:
            return None, bad
        return [self.encode_map[ch] for ch in text], []


def readable_label(ch):
    """Readable label for a character, so spaces and newlines are visible."""
    if ch == " ":
        return "\u2423 space"
    if ch == "\n":
        return "\u21b5 newline"
    if ch == "\t":
        return "\u21e5 tab"
    if ch == "\r":
        return "\u21b5 carriage return"
    return ch
