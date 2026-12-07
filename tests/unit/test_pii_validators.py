"""Unit & Hypothesis property tests for Indian PII checksum validators & tokenizer."""

from __future__ import annotations

from hypothesis import given, settings
from hypothesis import strategies as st

from sentinel.guard.pii import (
    PIIDetector,
    PIITokenizer,
    PIITokenVault,
    aadhaar_verhoeff_check_digit,
    aadhaar_verhoeff_valid,
    gstin_check_char,
    gstin_valid,
    luhn_check_digit,
    luhn_valid,
)
from sentinel.schemas import ChatMessage


@settings(max_examples=80)
@given(
    first_digit=st.sampled_from(list("23456789")),
    rest=st.text(alphabet="0123456789", min_size=10, max_size=10),
    flip_pos=st.integers(min_value=0, max_value=11),
)
def test_verhoeff_valid_and_detects_single_digit_error(first_digit: str, rest: str, flip_pos: int) -> None:
    payload = first_digit + rest
    aadhaar = payload + aadhaar_verhoeff_check_digit(payload)
    if len(set(aadhaar)) == 1:
        return
    assert aadhaar_verhoeff_valid(aadhaar)
    # Flip any single digit -> MUST fail Verhoeff!
    chars = list(aadhaar)
    chars[flip_pos] = str((int(chars[flip_pos]) + 1) % 10)
    corrupted = "".join(chars)
    assert not aadhaar_verhoeff_valid(corrupted)


@settings(max_examples=60)
@given(
    first_digit=st.sampled_from(list("23456789")),
    rest=st.text(alphabet="0123456789", min_size=10, max_size=10),
    swap_pos=st.integers(min_value=0, max_value=10),
)
def test_verhoeff_detects_adjacent_transposition(first_digit: str, rest: str, swap_pos: int) -> None:
    payload = first_digit + rest
    aadhaar = payload + aadhaar_verhoeff_check_digit(payload)
    if aadhaar[swap_pos] == aadhaar[swap_pos + 1] or len(set(aadhaar)) == 1:
        return
    chars = list(aadhaar)
    chars[swap_pos], chars[swap_pos + 1] = chars[swap_pos + 1], chars[swap_pos]
    assert not aadhaar_verhoeff_valid("".join(chars))


@settings(max_examples=60)
@given(
    prefix=st.sampled_from(["4111", "5123", "6071", "6521"]),
    middle=st.text(alphabet="0123456789", min_size=11, max_size=11),
)
def test_luhn_roundtrip_and_corruption(prefix: str, middle: str) -> None:
    body = prefix + middle
    card = body + luhn_check_digit(body)
    assert luhn_valid(card)
    bad = card[:-1] + str((int(card[-1]) + 3) % 10)
    assert not luhn_valid(bad)


def test_gstin_checksum_and_state_codes() -> None:
    assert gstin_valid("27AABCU9603R1ZN")
    # Corrupted check char fails
    assert not gstin_valid("27AABCU9603R1Z0")
    # Invalid state code 00 / 25 fails even with computed check char
    bad_st = "25AABCU9603R1Z"
    assert not gstin_valid(bad_st + gstin_check_char(bad_st))


def test_upi_vs_email_and_code_disambiguation() -> None:
    det = PIIDetector()
    text = "Email me at amaan@example.co.in, pay to amaan.c@okaxis, ignore @router.post and img@sha256."
    found = {(f.entity_type, f.value) for f in det.detect(text)}
    assert ("EMAIL", "amaan@example.co.in") in found
    assert ("UPI_ID", "amaan.c@okaxis") in found
    assert len(found) == 2


def test_gstin_not_double_counted_as_pan() -> None:
    det = PIIDetector()
    found = det.detect("Seller GSTIN: 27AABCU9603R1ZN confirmed.")
    assert [(f.entity_type, f.value) for f in found] == [("GSTIN", "27AABCU9603R1ZN")]


def test_tokenizer_mask_hash_block_and_vault_repr() -> None:
    tok = PIITokenizer()
    msg = ChatMessage(role="user", content="Phone +91 9876543210 PAN ABCDE1234F IFSC HDFC0001234")

    res_mask = tok.redact_messages([msg], mode="mask")
    assert not res_mask.blocked
    red_text = res_mask.messages[0].text_content()
    assert "9876543210" not in red_text
    assert "ABCDE1234F" not in red_text
    assert "[PHONE_IN_1]" in red_text
    assert "[PAN_1]" in red_text
    assert "[IFSC_1]" in red_text
    # Vault repr must NEVER leak raw sensitive values
    assert "9876543210" not in repr(res_mask.vault)
    assert res_mask.vault.unredact_text(red_text) == msg.content

    res_hash = tok.redact_messages([msg], mode="hash")
    assert "[PAN_HASH_" in res_hash.messages[0].text_content()
    assert "ABCDE1234F" not in res_hash.messages[0].text_content()

    res_block = tok.redact_messages([msg], mode="block")
    assert res_block.blocked is True

    # Empty vault check
    v = PIITokenVault()
    assert v.unredact_text("plain text") == "plain text"


def test_optional_contextual_ner() -> None:
    det = PIIDetector()
    txt = "My name is Rahul Sharma and delivery is Flat No 12B, MG Road, Pune - 411001."
    no_ner = det.detect(txt, ner_enabled=False)
    with_ner = det.detect(txt, ner_enabled=True)
    assert all(f.entity_type not in {"PERSON", "ADDRESS"} for f in no_ner)
    assert any(f.entity_type == "PERSON" and f.value == "Rahul Sharma" for f in with_ner)
    assert any(f.entity_type == "ADDRESS" for f in with_ner)
