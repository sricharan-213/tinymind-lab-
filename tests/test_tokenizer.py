from tinymind_lab.tokenizer import CharTokenizer


def test_tokenizer_round_trip():
    text = "First Citizen: Before we proceed any further, hear me speak.\n"
    tokenizer = CharTokenizer.from_text(text)
    assert tokenizer.decode(tokenizer.encode(text)) == text
    # every character in the vocabulary round-trips
    for ch in tokenizer.chars:
        assert tokenizer.decode(tokenizer.encode(ch)) == ch


def test_tokenizer_rejects_unknown():
    tokenizer = CharTokenizer(list("abc"))
    try:
        tokenizer.encode("ab\x00")
    except ValueError as e:
        assert "Unsupported" in str(e)
    else:
        raise AssertionError("expected ValueError for unknown character")
