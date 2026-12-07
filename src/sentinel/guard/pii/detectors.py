"""ReDoS-safe Indian PII detectors (regex + algebraic checksums + optional NER)."""

from __future__ import annotations

import contextlib
import re
from dataclasses import dataclass

from sentinel.guard.pii.validators import aadhaar_verhoeff_valid, gstin_valid, luhn_valid

# Known Indian NPCI / bank UPI PSP handles (disambiguates UPI from emails & code tokens)
KNOWN_UPI_HANDLES: frozenset[str] = frozenset(
    {
        "upi", "okaxis", "okhdfcbank", "okicici", "oksbi", "ybl", "ibl", "axl",
        "paytm", "ptyes", "ptaxis", "pthdfc", "ptsbi", "icici", "hdfcbank", "sbi",
        "axisbank", "kotak", "kmbl", "kbl", "apl", "fbl", "federal", "indus",
        "jupiteraxis", "sliceaxis", "naviaxis", "fam", "barodampay", "pnb", "cnrb",
        "unionbank", "idbi", "rbl", "yesbank", "airtel", "jio", "postbank", "mahb",
        "waicici", "wahdfcbank", "wasbi", "waaxis", "pingpay", "freecharge", "ikwik",
        "tapicici", "aubank", "hsbc", "citi", "sc", "dbs", "boi", "cbin", "kvb",
        "sib", "tjsb", "bandhan", "equitas", "idfcfirst", "centralbank", "indianbank",
        "uboi", "uco", "bob", "myicici", "rapl", "yapl",
    }
)

# Priority order: longer / stricter compound formats first (e.g. GSTIN before PAN, CARD before AADHAAR)
_GSTIN_RE = re.compile(r"(?<![A-Z0-9])([0-9]{2}[A-Z]{5}[0-9]{4}[A-Z][1-9A-Z]Z[0-9A-Z])(?![A-Z0-9])")
_CARD_RE = re.compile(r"(?<![\d\-/])((?:\d{4}[\s\-]?){3}\d{1,7}|\d{4}[\s\-]?\d{6}[\s\-]?\d{5})(?![\d])")
_AADHAAR_RE = re.compile(r"(?<![\dA-Za-z\-\+])([2-9]\d{3}(?:[\s\-]?\d{4}){2})(?![\dA-Za-z])")
_EMAIL_RE = re.compile(
    r"(?<![A-Za-z0-9._%+\-])([A-Za-z0-9._%+\-]{1,64}@[A-Za-z0-9\-]{1,63}(?:\.[A-Za-z0-9\-]{1,63})+)(?![A-Za-z0-9])"
)
_UPI_RE = re.compile(
    r"(?<![A-Za-z0-9._\-/])([A-Za-z0-9][A-Za-z0-9._\-]{1,48}@([A-Za-z][A-Za-z0-9]{1,20}))(?![A-Za-z0-9.\-])"
)
_PAN_RE = re.compile(r"(?<![A-Za-z0-9])([A-Z]{5}[0-9]{4}[A-Z])(?![A-Za-z0-9])")
_IFSC_RE = re.compile(r"(?<![A-Za-z0-9])([A-Z]{4}0[A-Z0-9]{6})(?![A-Za-z0-9])")
_PHONE_IN_RE = re.compile(
    r"(?<![\dA-Za-z])((?:\+91[\s\-]?|0091[\s\-]?|(?<![\d])91[\s\-]|(?<![\d])0)[6-9]\d{4}[\s\-]?\d{5}|(?<![\d\-])[6-9]\d{2}[\s\-]?\d{3}[\s\-]?\d{4})(?![\dA-Za-z])"
)

_UPI_CONTEXT_RE = re.compile(
    r"\b(?:upi|vpa|gpay|google\s*pay|phonepe|paytm|bhim|payment|collect|transfer|paid)\b",
    re.IGNORECASE,
)
_ID_PREFIX_RE = re.compile(
    r"(?:order|ord|inv|invoice|txn|ref|awb|sku|po|ticket|commit|sha|build|port|id)[\s_#:\-]{0,4}$",
    re.IGNORECASE,
)
_BANK_CODE_FALSE_RE = re.compile(r"^(?:TEST|NULL|NONE|CODE|FUNC|DATA|HTTP|JSON|YAML)0")

# Lightweight optional contextual NER (fast fallback when Presidio/spaCy not installed)
_PERSON_CTX_RE = re.compile(
    r"(?:(?i:\b(?:my\s+name\s+is|i\s+am|customer\s+name\s*[:=]|account\s+holder\s*[:=]|"
    r"mera\s+naam|patient\s*[:=])\s+))([A-Z][a-z]{1,20}(?:\s+[A-Z][a-z]{1,20}){1,2})\b"
)
_ADDRESS_CTX_RE = re.compile(
    r"\b((?:Flat|House|Plot|Door|Shop|Office)\s*(?:No\.?|#)?\s*[A-Z0-9\-/]{1,10},\s*[^,\n]{3,40}(?:,\s*[^,\n]{2,30}){1,3}\s*[-–]?\s*[1-9]\d{5})\b",
    re.IGNORECASE,
)


@dataclass(slots=True)
class PIIFinding:
    entity_type: str
    start: int
    end: int
    value: str
    confidence: float = 1.0
    validator: str = "regex"


class PIIDetector:
    """Fast, ReDoS-safe Indian PII detector with checksum validation and optional NER."""

    def __init__(self, *, max_chars: int = 65_536) -> None:
        self.max_chars = max_chars
        self._presidio_analyzer: object | None = None
        self._presidio_checked = False

    def _try_load_presidio(self) -> object | None:
        if self._presidio_checked:
            return self._presidio_analyzer
        self._presidio_checked = True
        try:
            from presidio_analyzer import AnalyzerEngine  # type: ignore[import-not-found]

            self._presidio_analyzer = AnalyzerEngine()
        except Exception:
            self._presidio_analyzer = None
        return self._presidio_analyzer

    @staticmethod
    def _overlaps(start: int, end: int, claimed: list[tuple[int, int]]) -> bool:
        for cs, ce in claimed:
            if start < ce and end > cs:
                return True
        return False

    def detect(
        self,
        text: str,
        *,
        enabled_entities: set[str] | None = None,
        ner_enabled: bool = False,
    ) -> list[PIIFinding]:
        """Scan `text` and return non-overlapping `PIIFinding` spans sorted by start offset."""
        if not text:
            return []
        # Process in bounded chunks to guarantee linear O(N) runtime even on giant inputs
        if len(text) > self.max_chars:
            # Overlap slightly so entities on boundaries are not missed
            findings: list[PIIFinding] = []
            step = self.max_chars - 128
            claimed_global: list[tuple[int, int]] = []
            for offset in range(0, len(text), step):
                chunk = text[offset : offset + self.max_chars]
                for f in self._detect_chunk(chunk, enabled_entities, ner_enabled):
                    gs, ge = f.start + offset, f.end + offset
                    if not self._overlaps(gs, ge, claimed_global):
                        claimed_global.append((gs, ge))
                        findings.append(
                            PIIFinding(
                                entity_type=f.entity_type,
                                start=gs,
                                end=ge,
                                value=f.value,
                                confidence=f.confidence,
                                validator=f.validator,
                            )
                        )
            findings.sort(key=lambda x: x.start)
            return findings
        return self._detect_chunk(text, enabled_entities, ner_enabled)

    def _detect_chunk(
        self,
        text: str,
        enabled_entities: set[str] | None,
        ner_enabled: bool,
    ) -> list[PIIFinding]:
        allow = enabled_entities
        findings: list[PIIFinding] = []
        claimed: list[tuple[int, int]] = []

        def _add(entity: str, start: int, end: int, val: str, conf: float, validator: str) -> None:
            if allow is not None and entity not in allow:
                return
            if self._overlaps(start, end, claimed):
                return
            claimed.append((start, end))
            findings.append(
                PIIFinding(
                    entity_type=entity,
                    start=start,
                    end=end,
                    value=val,
                    confidence=conf,
                    validator=validator,
                )
            )

        # 1. GSTIN (15-char base-36 checksum + CBIC state code) — BEFORE PAN so embedded PAN isn't split
        for m in _GSTIN_RE.finditer(text):
            val = m.group(1)
            if gstin_valid(val):
                _add("GSTIN", m.start(1), m.end(1), val, 0.99, "base36_checksum")

        # 2. EMAIL (contains dot TLD) — BEFORE UPI_ID
        for m in _EMAIL_RE.finditer(text):
            val = m.group(1)
            _add("EMAIL", m.start(1), m.end(1), val, 0.98, "regex")

        # 3. CARD (13-19 digits + IIN + Luhn checksum) — BEFORE AADHAAR & PHONE
        for m in _CARD_RE.finditer(text):
            val = m.group(1)
            prefix_ctx = text[max(0, m.start(1) - 18) : m.start(1)]
            if _ID_PREFIX_RE.search(prefix_ctx):
                continue
            if luhn_valid(val):
                _add("CARD", m.start(1), m.end(1), val, 0.98, "luhn")

        # 4. AADHAAR (12 digits + starts 2-9 + Verhoeff checksum) — BEFORE PHONE
        for m in _AADHAAR_RE.finditer(text):
            val = m.group(1)
            prefix_ctx = text[max(0, m.start(1) - 18) : m.start(1)]
            if _ID_PREFIX_RE.search(prefix_ctx):
                continue
            if aadhaar_verhoeff_valid(val):
                _add("AADHAAR", m.start(1), m.end(1), val, 0.99, "verhoeff")

        # 5. PAN (AAAAA9999A)
        for m in _PAN_RE.finditer(text):
            val = m.group(1)
            _add("PAN", m.start(1), m.end(1), val, 0.96, "regex")

        # 6. IFSC (AAAA0BBBBBB)
        for m in _IFSC_RE.finditer(text):
            val = m.group(1)
            if _BANK_CODE_FALSE_RE.match(val):
                continue
            _add("IFSC", m.start(1), m.end(1), val, 0.95, "regex")

        # 7. UPI ID (disambiguated from email and random @words)
        for m in _UPI_RE.finditer(text):
            val = m.group(1)
            handle = m.group(2).lower()
            ctx = text[max(0, m.start(1) - 40) : min(len(text), m.end(1) + 25)]
            if handle in KNOWN_UPI_HANDLES or _UPI_CONTEXT_RE.search(ctx):
                _add("UPI_ID", m.start(1), m.end(1), val, 0.95, "psp_handle")

        # 8. Indian Phone (+91 / 0 / 10-digit [6-9]XXXXXXXXX)
        for m in _PHONE_IN_RE.finditer(text):
            val = m.group(1)
            prefix_ctx = text[max(0, m.start(1) - 18) : m.start(1)]
            if _ID_PREFIX_RE.search(prefix_ctx):
                continue
            digits = re.sub(r"\D", "", val)
            if len(digits) in {10, 11, 12, 14}:
                _add("PHONE_IN", m.start(1), m.end(1), val, 0.94, "regex")

        # 9. Optional NER (Presidio if installed, else lightweight contextual regex NER)
        if ner_enabled:
            analyzer = self._try_load_presidio()
            if analyzer is not None:
                with contextlib.suppress(Exception):
                    results = analyzer.analyze(  # type: ignore[attr-defined]
                        text=text, entities=["PERSON", "LOCATION"], language="en"
                    )
                    for r in results:
                        etype = "PERSON" if r.entity_type == "PERSON" else "ADDRESS"
                        if r.score >= 0.6:
                            _add(etype, r.start, r.end, text[r.start : r.end], float(r.score), "presidio")
            else:
                for m in _PERSON_CTX_RE.finditer(text):
                    _add("PERSON", m.start(1), m.end(1), m.group(1), 0.78, "contextual_ner")
                for m in _ADDRESS_CTX_RE.finditer(text):
                    _add("ADDRESS", m.start(1), m.end(1), m.group(1), 0.80, "contextual_ner")

        findings.sort(key=lambda x: x.start)
        return findings
