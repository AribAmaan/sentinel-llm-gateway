"""Accuracy-first semantic cache guards (numbers, dates, negation polarity, named entities).

Prevents catastrophic false hits such as:
- "refund 500 rupees" vs "refund 5000 rupees" (numeric mismatch)
- "mujhe refund chahiye" vs "mujhe refund nahi chahiye" (negation flip)
- "GST rules in Maharashtra" vs "GST rules in Gujarat" (entity mismatch)
- "invoice dated 01/04/2026" vs "invoice dated 15/04/2026" (date mismatch)
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

from sentinel.schemas import CachePolicy

_DEV_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")

# Numbers with optional Indian/Western comma grouping & shorthand multipliers (5k, 2 lakh, 1 cr)
_NUMBER_RE = re.compile(
    r"(?<![a-zA-Z])(\d{1,3}(?:,\d{2,3})+|\d+)(?:\.(\d+))?\s*(k|thousand|lakh|lac|lakhs|cr|crore|crores|million|m|billion|b|%|percent)?\b",
    re.IGNORECASE,
)

# Date formats: DD/MM/YYYY, YYYY-MM-DD, month names, FY2025-26, Q1-Q4
_DATE_RE = re.compile(
    r"\b(?:\d{4}[\-/]\d{1,2}[\-/]\d{1,2}|\d{1,2}[\-/]\d{1,2}[\-/]\d{2,4}|"
    r"(?:fy\s*\d{2,4}(?:[\-/]\d{2,4})?)|q[1-4](?:\s*\d{2,4})?|"
    r"(?:jan|january|feb|february|mar|march|apr|april|may|jun|june|jul|july|"
    r"aug|august|sep|sept|september|oct|october|nov|november|dec|december)\b(?:\s+\d{1,4})?|"
    r"(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday))\b",
    re.IGNORECASE,
)

# Multilingual negation & polarity tokens (EN, Hinglish, Hindi, Marathi)
_NEGATION_RE = re.compile(
    r"(?:\b(?:no|not|never|none|neither|nor|cannot|can't|cant|don't|dont|doesn't|doesnt|"
    r"didn't|didnt|won't|wont|wouldn't|shouldn't|couldn't|isn't|aren't|wasn't|weren't|"
    r"haven't|hasn't|without|except|exclude|excluding|unless|avoid|stop|disable|disallow|"
    r"forbid|deny|reject|refuse|nahi|nahin|nhi|na|mat|bina|band|nako|naka|shivaay)\b|"
    r"(?:नहीं|नही|मत|बिना|नाही|नको|नका|शिवाय|बंद))",
    re.IGNORECASE,
)

# High-value domain / named entity / tech / state / currency tokens (case-insensitive)
_DOMAIN_ENTITIES: frozenset[str] = frozenset(
    {
        # Indian states & major cities
        "maharashtra", "gujarat", "karnataka", "delhi", "tamil", "nadu", "telangana",
        "kerala", "rajasthan", "punjab", "haryana", "bihar", "bengal", "goa", "assam",
        "odisha", "madhya", "pradesh", "uttar", "mumbai", "pune", "bengaluru", "bangalore",
        "hyderabad", "chennai", "kolkata", "ahmedabad", "surat", "jaipur", "noida", "gurgaon",
        "महाराष्ट्र", "गुजरात", "कर्नाटक", "दिल्ली", "मुंबई", "पुणे", "केरल", "तमिलनाडु",
        # Tax regimes, forms & currencies
        "cgst", "sgst", "igst", "utgst", "cess", "tds", "tcs", "gstr1", "gstr2a", "gstr2b",
        "gstr3b", "gstr9", "itr1", "itr2", "itr3", "itr4", "usd", "inr", "eur", "gbp", "jpy",
        "sgd", "aed", "dollar", "dollars", "euro", "euros", "pound", "pounds",
        # Plan tiers / roles / directionality
        "pro", "enterprise", "starter", "basic", "plus", "premium", "free", "gold", "silver",
        "platinum", "tier1", "tier2", "tier3", "admin", "readonly", "viewer", "owner",
        "upgrade", "downgrade", "enable", "disable", "ascending", "descending", "asc", "desc",
        "import", "export", "buy", "sell", "buyer", "seller", "intra", "inter", "b2b", "b2c",
        "credit", "debit", "savings", "current", "monthly", "annual", "yearly", "daily", "weekly",
        "domestic", "international", "prepaid", "postpaid", "cod", "exchange",
        # Tech / programming / cloud providers / models
        "python", "javascript", "typescript", "rust", "golang", "java", "cpp", "csharp", "ruby",
        "php", "swift", "kotlin", "sql", "nosql", "graphql", "grpc", "rest", "soap",
        "aws", "gcp", "azure", "cloudflare", "bedrock", "sagemaker", "vertex", "openai",
        "anthropic", "gemini", "claude", "llama", "qwen", "mistral", "vllm", "tgi", "ollama",
        "fastapi", "django", "flask", "express", "nextjs", "react", "vue", "angular",
        "postgres", "postgresql", "mysql", "mongodb", "sqlite", "redis", "memcached", "dynamodb",
        "kafka", "redpanda", "rabbitmq", "sqs", "pulsar", "spark", "flink", "airflow",
        "kubernetes", "docker", "helm", "kustomize", "terraform", "ansible", "prometheus", "grafana",
        "linux", "ubuntu", "windows", "macos", "android", "ios",
        "visa", "mastercard", "rupay", "amex", "neft", "rtgs", "imps", "upi",
        "hdfc", "icici", "sbi", "axis", "kotak", "paytm", "phonepe", "gpay", "bhim",
    }
)

# Codes / IDs / proper names (e.g., INV-123, HTTP_429, ABC-9, GSTIN-like, v2.1)
_CODE_ENTITY_RE = re.compile(r"\b(?:[A-Z]{2,}[0-9]+[A-Z0-9\-]*|[A-Z]{2,}[\-_][A-Z0-9]+|v\d+(?:\.\d+)*)\b")
_MID_SENTENCE_PROPER_RE = re.compile(r"(?<=[a-z,]\s)([A-Z][a-z]{2,24})\b")
_WORD_RE = re.compile(r"[a-z0-9]+|[\u0900-\u097F]+")

_MULT_MAP: dict[str, float] = {
    "k": 1_000.0,
    "thousand": 1_000.0,
    "lakh": 100_000.0,
    "lac": 100_000.0,
    "lakhs": 100_000.0,
    "cr": 10_000_000.0,
    "crore": 10_000_000.0,
    "crores": 10_000_000.0,
    "million": 1_000_000.0,
    "m": 1_000_000.0,
    "billion": 1_000_000_000.0,
    "b": 1_000_000_000.0,
}

# Normalize domain entity synonyms so true paraphrases pass entity guard
_ENTITY_ALIAS: dict[str, str] = {
    "postgres": "postgresql",
    "bangalore": "bengaluru",
    "महाराष्ट्र": "maharashtra",
    "गुजरात": "gujarat",
    "कर्नाटक": "karnataka",
    "दिल्ली": "delhi",
    "मुंबई": "mumbai",
    "पुणे": "pune",
    "केरल": "kerala",
    "तमिलनाडु": "tamil",
    "dollars": "usd",
    "dollar": "usd",
    "euros": "eur",
    "euro": "eur",
    "pounds": "gbp",
    "pound": "gbp",
    "annual": "yearly",
    "ascending": "asc",
    "descending": "desc",
}


def extract_numbers(text: str) -> tuple[str, ...]:
    """Extract canonical numeric values (handles commas, decimals, Devanagari, k/lakh/cr, %)."""
    norm = unicodedata.normalize("NFKC", text).translate(_DEV_DIGITS)
    vals: list[str] = []
    for m in _NUMBER_RE.finditer(norm):
        whole = m.group(1).replace(",", "")
        frac = m.group(2)
        unit = (m.group(3) or "").lower()
        num = float(f"{whole}.{frac}" if frac else whole)
        suffix = ""
        if unit in _MULT_MAP:
            num *= _MULT_MAP[unit]
        elif unit in {"%", "percent"}:
            suffix = "%"
        if num == int(num):
            vals.append(f"{int(num)}{suffix}")
        else:
            vals.append(f"{num:.4f}".rstrip("0").rstrip(".") + suffix)
    return tuple(sorted(vals))


def extract_dates(text: str) -> tuple[str, ...]:
    norm = unicodedata.normalize("NFKC", text).translate(_DEV_DIGITS).lower()
    found = {" ".join(m.group(0).split()) for m in _DATE_RE.finditer(norm)}
    return tuple(sorted(found))


def extract_negation_count(text: str) -> int:
    norm = unicodedata.normalize("NFKC", text)
    return len(_NEGATION_RE.findall(norm))


def extract_entities(text: str) -> tuple[str, ...]:
    """Extract domain entities, codes, and mid-sentence proper nouns."""
    norm = unicodedata.normalize("NFKC", text).translate(_DEV_DIGITS)
    ents: set[str] = set()
    for tok in _WORD_RE.findall(norm.lower()):
        if tok in _DOMAIN_ENTITIES:
            ents.add(_ENTITY_ALIAS.get(tok, tok))
    for m in _CODE_ENTITY_RE.finditer(norm):
        ents.add(m.group(0).upper())
    for m in _MID_SENTENCE_PROPER_RE.finditer(norm):
        word = m.group(1).lower()
        if word not in {"please", "thanks", "hello", "hindi", "marathi", "english", "india", "indian"}:
            ents.add(_ENTITY_ALIAS.get(word, word))
    return tuple(sorted(ents))


@dataclass(slots=True)
class GuardVerdict:
    passed: bool
    failed_guards: list[str] = field(default_factory=list)


def check_semantic_guards(
    query_text: str,
    cached_text: str,
    policy: CachePolicy,
) -> GuardVerdict:
    """Verify all configured accuracy guards match between query and candidate cache entry."""
    failed: list[str] = []

    if policy.enforce_numeric_guard:
        if extract_numbers(query_text) != extract_numbers(cached_text):
            failed.append("numeric_mismatch")

    if policy.enforce_date_guard:
        if extract_dates(query_text) != extract_dates(cached_text):
            failed.append("date_mismatch")

    if policy.enforce_negation_guard:
        # Compare polarity parity (0 vs >0 negations; also odd vs even flips)
        q_neg = extract_negation_count(query_text)
        c_neg = extract_negation_count(cached_text)
        if (q_neg % 2) != (c_neg % 2) or (q_neg == 0) != (c_neg == 0):
            failed.append("negation_mismatch")

    if policy.enforce_entity_guard:
        q_ent = extract_entities(query_text)
        c_ent = extract_entities(cached_text)
        if q_ent != c_ent:
            failed.append("entity_mismatch")

    return GuardVerdict(passed=not failed, failed_guards=failed)
