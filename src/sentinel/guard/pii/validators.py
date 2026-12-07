"""Cryptographic/algebraic checksum validators for Indian PII & payment numbers.

- Aadhaar: official 12-digit Verhoeff dihedral group D5 checksum
- GSTIN: base-36 weighted mod checksum + CBIC state codes (reused from Portfolio P3 IndicDoc)
- Cards: ISO/IEC 7812 Luhn mod-10 checksum
"""

from __future__ import annotations

import re

# Official Verhoeff D5 multiplication, permutation, and inverse tables
_VERHOEFF_D: tuple[tuple[int, ...], ...] = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    (1, 2, 3, 4, 0, 6, 7, 8, 9, 5),
    (2, 3, 4, 0, 1, 7, 8, 9, 5, 6),
    (3, 4, 0, 1, 2, 8, 9, 5, 6, 7),
    (4, 0, 1, 2, 3, 9, 5, 6, 7, 8),
    (5, 9, 8, 7, 6, 0, 4, 3, 2, 1),
    (6, 5, 9, 8, 7, 1, 0, 4, 3, 2),
    (7, 6, 5, 9, 8, 2, 1, 0, 4, 3),
    (8, 7, 6, 5, 9, 3, 2, 1, 0, 4),
    (9, 8, 7, 6, 5, 4, 3, 2, 1, 0),
)

_VERHOEFF_P: tuple[tuple[int, ...], ...] = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    (1, 5, 7, 6, 2, 8, 3, 0, 9, 4),
    (5, 8, 0, 3, 7, 9, 6, 1, 4, 2),
    (8, 9, 1, 6, 0, 4, 3, 5, 2, 7),
    (9, 4, 5, 3, 1, 2, 6, 8, 7, 0),
    (4, 2, 8, 6, 5, 7, 3, 9, 0, 1),
    (2, 7, 9, 3, 8, 0, 6, 4, 1, 5),
    (7, 0, 4, 6, 9, 1, 3, 2, 5, 8),
)

_VERHOEFF_INV: tuple[int, ...] = (0, 4, 3, 2, 1, 5, 6, 7, 8, 9)


def aadhaar_verhoeff_check_digit(first11: str) -> str:
    """Compute the 12th Verhoeff check digit for an 11-digit Aadhaar payload."""
    digits = re.sub(r"\D", "", first11)
    if len(digits) != 11:
        raise ValueError(f"Expected 11 digits, got {len(digits)}")
    c = 0
    for idx, ch in enumerate(reversed(digits), start=1):
        c = _VERHOEFF_D[c][_VERHOEFF_P[idx % 8][int(ch)]]
    return str(_VERHOEFF_INV[c])


def aadhaar_verhoeff_valid(candidate: str) -> bool:
    """Validate UIDAI Aadhaar rules: 12 digits, starts with 2-9, valid Verhoeff checksum."""
    digits = re.sub(r"[\s\-]", "", candidate)
    if len(digits) != 12 or not digits.isdigit():
        return False
    if digits[0] in {"0", "1"}:
        return False
    # Reject trivial all-identical digits (e.g. 222222222222 fails Verhoeff anyway, belt & suspenders)
    if len(set(digits)) == 1:
        return False
    c = 0
    for idx, ch in enumerate(reversed(digits)):
        c = _VERHOEFF_D[c][_VERHOEFF_P[idx % 8][int(ch)]]
    return c == 0


# Official Indian GST State & UT Codes (CBIC / GSTN — shared with IndicDoc)
GST_STATE_CODES: frozenset[str] = frozenset(
    {
        "01", "02", "03", "04", "05", "06", "07", "08", "09", "10",
        "11", "12", "13", "14", "15", "16", "17", "18", "19", "20",
        "21", "22", "23", "24", "26", "27", "28", "29", "30", "31",
        "32", "33", "34", "35", "36", "37", "38", "96", "97", "99",
    }
)

_GSTIN_CHARS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
_GSTIN_STRUCT_RE = re.compile(r"^[0-9]{2}[A-Z]{5}[0-9]{4}[A-Z][1-9A-Z]Z[0-9A-Z]$")


def gstin_check_char(first14: str) -> str:
    """Compute GSTIN 15th check char using official base-36 weighted mod algorithm (IndicDoc)."""
    if len(first14) != 14:
        raise ValueError(f"Expected 14 characters, got {len(first14)}")
    s = first14.upper()
    factor, total = 2, 0
    for ch in reversed(s):
        idx = _GSTIN_CHARS.find(ch)
        if idx < 0:
            raise ValueError(f"Invalid GSTIN character: {ch!r}")
        cp = idx * factor
        factor = 1 if factor == 2 else 2
        total += cp // 36 + cp % 36
    return _GSTIN_CHARS[(36 - total % 36) % 36]


def gstin_valid(candidate: str) -> bool:
    """Verify GSTIN 15-char format, valid CBIC state code, PAN segment, 'Z', and checksum."""
    g = candidate.strip().upper()
    if not _GSTIN_STRUCT_RE.match(g):
        return False
    if g[:2] not in GST_STATE_CODES:
        return False
    return gstin_check_char(g[:14]) == g[14]


def luhn_check_digit(payload: str) -> str:
    """Compute Luhn check digit for a partial card number."""
    digits = [int(c) for c in re.sub(r"\D", "", payload)]
    if not digits:
        raise ValueError("Empty card payload")
    total = 0
    parity = (len(digits) + 1) % 2
    for i, d in enumerate(digits):
        if i % 2 == parity:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return str((10 - (total % 10)) % 10)


def luhn_valid(candidate: str) -> bool:
    """Validate 13-19 digit payment card number with Luhn mod-10 & common IIN prefix."""
    digits = re.sub(r"[\s\-]", "", candidate)
    if not (13 <= len(digits) <= 19) or not digits.isdigit():
        return False
    if len(set(digits)) == 1:
        return False
    # Common card network prefixes: Visa (4), Mastercard (51-55, 2221-2720), Amex (34, 37),
    # Discover/RuPay (60, 62, 64, 65, 81, 82), Diners (30, 36, 38)
    first1 = digits[0]
    first2 = int(digits[:2])
    first4 = int(digits[:4])
    valid_iin = (
        first1 == "4"
        or 51 <= first2 <= 55
        or 2221 <= first4 <= 2720
        or first2 in {30, 34, 36, 37, 38, 60, 62, 64, 65, 81, 82}
    )
    if not valid_iin:
        return False

    total = 0
    rev = digits[::-1]
    for idx, ch in enumerate(rev):
        d = int(ch)
        if idx % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0
