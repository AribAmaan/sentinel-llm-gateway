"""Property & edge-case tests for streaming PII unredaction across arbitrary chunk splits."""

from __future__ import annotations

from hypothesis import given, settings
from hypothesis import strategies as st

from sentinel.guard.pii.stream_unredact import StreamingUnredactor
from sentinel.guard.pii.tokenizer import PIITokenVault


def _build_vault() -> PIITokenVault:
    v = PIITokenVault()
    v.get_or_create_mask("PHONE_IN", "+91 9876543210")
    v.get_or_create_mask("AADHAAR", "2341 2341 2346")
    v.get_or_create_mask("EMAIL", "alice@company.in")
    v.get_or_create_mask("PAN", "ABCDE1234F")
    return v


@settings(max_examples=120)
@given(chunk_sizes=st.lists(st.integers(min_value=1, max_value=9), min_size=1, max_size=40))
def test_streaming_unredact_arbitrary_chunk_boundaries(chunk_sizes: list[int]) -> None:
    vault = _build_vault()
    template = (
        "Hello [mock/fast] user! Calling [PHONE_IN_1], KYC [[AADHAAR_1]] "
        "email [EMAIL_1] PAN [PAN_1] and trailing [literal] + [docs](https://example.com) "
        "plus partial [PHONE_IN_ end."
    )
    expected = vault.unredact_text(template)

    unred = StreamingUnredactor(vault)
    out: list[str] = []
    pos = 0
    idx = 0
    while pos < len(template):
        sz = chunk_sizes[idx % len(chunk_sizes)]
        out.append(unred.feed(template[pos : pos + sz]))
        pos += sz
        idx += 1
    out.append(unred.flush())
    assert "".join(out) == expected


def test_single_character_streaming_split() -> None:
    vault = _build_vault()
    src = "Verified [AADHAAR_1] & [PHONE_IN_1]!"
    unred = StreamingUnredactor(vault)
    assembled = "".join(unred.feed(ch) for ch in src) + unred.flush()
    assert assembled == "Verified 2341 2341 2346 & +91 9876543210!"


def test_normal_brackets_not_delayed() -> None:
    vault = _build_vault()
    unred = StreamingUnredactor(vault)
    assert unred.feed("[hello world] ") == "[hello world] "
    assert unred.feed("[123") == "[123"  # Cannot be a prefix of any vault key -> immediate flush!
    assert unred.flush() == ""


def test_trailing_incomplete_placeholder_flushed_verbatim() -> None:
    vault = _build_vault()
    unred = StreamingUnredactor(vault)
    assert unred.feed("prefix [PHONE_IN_") == "prefix "
    assert unred.flush() == "[PHONE_IN_"
