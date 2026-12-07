"""Local multilingual CPU embeddings (fast zero-download default + optional sentence-transformers)."""

from __future__ import annotations

import hashlib
import math
import re
import struct
import unicodedata
from functools import lru_cache
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

_DEVANAGARI_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")
_TOKEN_RE = re.compile(r"[a-z0-9]+|[\u0900-\u097F]+")

_STOPWORDS: frozenset[str] = frozenset(
    {
        "the", "a", "an", "is", "are", "was", "were", "be", "been", "am", "to", "of",
        "in", "on", "at", "for", "with", "by", "from", "as", "it", "this", "that",
        "i", "me", "my", "we", "our", "you", "your", "please", "plz", "pls", "kindly",
        "can", "could", "would", "should", "will", "do", "does", "did", "tell", "give",
        "about", "into", "or", "and", "so", "if", "how", "what", "when", "where", "which",
        "need", "want", "looking", "help", "just", "get", "know", "some", "any",
        # Hinglish stopwords
        "hai", "hain", "ho", "tha", "thi", "ka", "ki", "ke", "ko", "se", "mein",
        "par", "pe", "kya", "mujhe", "mera", "meri", "mere", "hum", "aap", "tum", "ye", "yeh",
        "wo", "woh", "ek", "aur", "ya", "toh", "bhi", "bhai", "ji", "kripya", "zara", "thoda",
        "chahiye", "karo", "kijiye", "kar", "de", "dena", "batao", "bataiye", "hota", "hoti",
        "sakhta", "sakta", "sakti", "kaise", "karke", "gaya", "gayi", "raha", "rahi", "hun", "hoon",
        # Hindi Devanagari stopwords
        "है", "हैं", "था", "थी", "थे", "का", "की", "के", "को", "से", "में", "पर",
        "क्या", "मुझे", "मेरा", "मेरी", "मेरे", "आप", "यह", "वह", "एक", "और", "या", "भी",
        "कृपया", "जरा", "चाहिए", "करो", "करें", "कीजिए", "दो", "दीजिए", "बताओ", "बताइए", "कैसे", "होता",
        # Marathi Devanagari stopwords
        "आहे", "आहेत", "होती", "चा", "ची", "चे", "ला", "मध्ये", "वर", "पासून",
        "मला", "माझा", "माझी", "माझे", "तुम्ही", "हे", "ते", "आणि", "किंवा", "पण", "करा",
        "द्या", "सांगा", "पाहिजे", "कसे", "कसा", "कशी", "काय", "हवे", "हवा", "हवी",
        "करायचा", "करायचे", "करायची", "करावे", "करावयाचे",
    }
)

# Cross-lingual concept canonicalization for EN / Hinglish / Hindi / Marathi paraphrases
_CONCEPT_MAP: dict[str, str] = {
    # Refund / return / money back
    "refund": "c_refund", "refunds": "c_refund", "refunded": "c_refund", "reimburse": "c_refund",
    "reimbursement": "c_refund", "moneyback": "c_refund", "cashback": "c_refund",
    "wapas": "c_refund", "waapas": "c_refund", "wapsi": "c_refund", "lautao": "c_refund",
    "रिफंड": "c_refund", "वापसी": "c_refund", "वापस": "c_refund", "परतावा": "c_refund",
    "परत": "c_refund", "parat": "c_refund", "partava": "c_refund", "return": "c_refund",
    # Password / reset / login / account
    "password": "c_password", "passwd": "c_password", "pwd": "c_password", "passcode": "c_password",
    "पासवर्ड": "c_password", "reset": "c_reset", "change": "c_reset", "recover": "c_reset",
    "forgot": "c_reset", "forgotten": "c_reset", "update": "c_reset", "badalna": "c_reset",
    "badlo": "c_reset", "badlein": "c_reset", "badla": "c_reset", "bhool": "c_reset",
    "रीसेट": "c_reset", "बदल": "c_reset", "बदलना": "c_reset", "बदलायचा": "c_reset",
    "बदला": "c_reset", "विसरलो": "c_reset", "भूल": "c_reset",
    "login": "c_login", "signin": "c_login", "log": "c_login", "unlock": "c_login",
    "account": "c_account", "profile": "c_account", "khata": "c_account", "खाता": "c_account", "खाते": "c_account",
    # GST / Tax / Invoice / Filing
    "gst": "c_gst", "जीएसटी": "c_gst", "gstin": "c_gstin", "जीएसटीआईएन": "c_gstin",
    "tax": "c_tax", "taxes": "c_tax", "taxation": "c_tax", "टैक्स": "c_tax", "कर": "c_tax",
    "invoice": "c_invoice", "invoices": "c_invoice", "bill": "c_invoice", "receipt": "c_invoice",
    "बिल": "c_invoice", "इनवॉइस": "c_invoice", "इनव्हॉइस": "c_invoice", "बीजक": "c_invoice", "पावती": "c_invoice",
    "itc": "c_itc", "credit": "c_credit", "input": "c_input", "slab": "c_rate", "slabs": "c_rate",
    "rate": "c_rate", "rates": "c_rate", "percentage": "c_rate", "percent": "c_rate",
    "dar": "c_rate", "दर": "c_rate", "kitna": "c_amount", "कितना": "c_amount", "किती": "c_amount",
    "calculate": "c_calc", "calculation": "c_calc", "compute": "c_calc", "formula": "c_calc",
    "hisaab": "c_calc", "nikalna": "c_calc", "nikale": "c_calc", "गणना": "c_calc", "हिसाब": "c_calc",
    "मोजणी": "c_calc", "मोजा": "c_calc", "काढा": "c_calc",
    "file": "c_filing", "filing": "c_filing", "gstr": "c_gstr", "hsn": "c_hsn", "sac": "c_sac",
    "verify": "c_verify", "validate": "c_verify", "validation": "c_verify", "check": "c_verify",
    "checksum": "c_verify", "jaanch": "c_verify", "तपासा": "c_verify", "जांच": "c_verify",
    # Order / shipping / delivery / cancel
    "order": "c_order", "orders": "c_order", "booking": "c_order", "ऑर्डर": "c_order",
    "cancel": "c_cancel", "cancellation": "c_cancel", "abort": "c_cancel", "radd": "c_cancel",
    "रद्द": "c_cancel", "कैंसल": "c_cancel", "कॅन्सल": "c_cancel",
    "track": "c_track", "tracking": "c_track", "status": "c_track", "location": "c_track",
    "स्थिति": "c_track", "स्थिती": "c_track", "ट्रैक": "c_track", "ट्रॅक": "c_track",
    "delivery": "c_ship", "shipping": "c_ship", "dispatch": "c_ship", "shipment": "c_ship",
    "parcel": "c_ship", "package": "c_ship", "डिलीवरी": "c_ship", "डिलिव्हरी": "c_ship",
    "time": "c_time", "duration": "c_time", "days": "c_time", "din": "c_time", "दिन": "c_time",
    "दिवस": "c_time", "long": "c_time", "eta": "c_time", "delay": "c_delay", "late": "c_delay",
    # Payment / UPI / price / subscription
    "payment": "c_pay", "pay": "c_pay", "paid": "c_pay", "transaction": "c_pay", "billing": "c_pay",
    "भुगतान": "c_pay", "पेमेंट": "c_pay", "पैसे": "c_money", "paisa": "c_money", "paise": "c_money",
    "money": "c_money", "amount": "c_money", "rupees": "c_money", "rupee": "c_money",
    "inr": "c_money", "rs": "c_money", "रुपये": "c_money", "रुपए": "c_money", "रक्कम": "c_money", "राशि": "c_money",
    "upi": "c_upi", "failed": "c_fail", "failure": "c_fail", "fail": "c_fail", "declined": "c_fail",
    "deducted": "c_deduct", "debited": "c_deduct", "kat": "c_deduct", "कट": "c_deduct", "कापले": "c_deduct",
    "price": "c_price", "pricing": "c_price", "cost": "c_price", "fee": "c_price", "fees": "c_price",
    "charges": "c_price", "charge": "c_price", "daam": "c_price", "कीमत": "c_price", "किंमत": "c_price", "शुल्क": "c_price",
    "subscription": "c_sub", "plan": "c_sub", "membership": "c_sub", "tier": "c_sub", "सब्सक्रिप्शन": "c_sub",
    # Software / ML / Gateway domain
    "explain": "c_explain", "meaning": "c_explain", "definition": "c_explain", "define": "c_explain",
    "describe": "c_explain", "overview": "c_explain", "samjhao": "c_explain", "matlab": "c_explain",
    "समझाओ": "c_explain", "समझाइए": "c_explain", "अर्थ": "c_explain", "स्पष्ट": "c_explain",
    "difference": "c_diff", "compare": "c_diff", "comparison": "c_diff", "versus": "c_diff", "vs": "c_diff",
    "antar": "c_diff", "fark": "c_diff", "farq": "c_diff", "अंतर": "c_diff", "फरक": "c_diff",
    "timeout": "c_timeout", "slow": "c_latency", "latency": "c_latency", "fast": "c_fast", "speed": "c_latency",
    "cache": "c_cache", "caching": "c_cache", "cached": "c_cache",
    "limit": "c_limit", "limits": "c_limit", "quota": "c_limit", "throttle": "c_limit", "ratelimit": "c_limit",
    "error": "c_error", "bug": "c_error", "issue": "c_error", "problem": "c_error", "exception": "c_error",
    "fix": "c_fix", "resolve": "c_fix", "solve": "c_fix", "troubleshoot": "c_fix", "debug": "c_fix",
    "backup": "c_backup", "export": "c_export", "download": "c_download", "डाउनलोड": "c_download", "डाऊनलोड": "c_download", "upload": "c_upload",
    "delete": "c_delete", "remove": "c_delete", "close": "c_delete", "deactivate": "c_delete",
    "create": "c_create", "generate": "c_create", "make": "c_create", "add": "c_create", "setup": "c_create",
    "key": "c_key", "keys": "c_key", "apikey": "c_key", "token": "c_token", "rotate": "c_reset",
    "support": "c_support", "contact": "c_support", "customer": "c_support", "service": "c_service",
    "hours": "c_hours", "timing": "c_hours", "timings": "c_hours", "open": "c_hours", "samay": "c_hours",
    "समय": "c_hours", "वेळ": "c_hours",
    "policy": "c_policy", "rules": "c_policy", "guidelines": "c_policy", "terms": "c_policy",
    "नियम": "c_policy", "पॉलिसी": "c_policy", "धोरण": "c_policy",
    "warranty": "c_warranty", "guarantee": "c_warranty", "वारंटी": "c_warranty",
    "emi": "c_emi", "installment": "c_emi", "loan": "c_loan", "interest": "c_interest",
    "address": "c_addr", "pata": "c_addr", "पता": "c_addr", "पत्ता": "c_addr",
    "phone": "c_phone", "mobile": "c_phone", "email": "c_email", "mail": "c_email",
    "summary": "c_sum", "summarize": "c_sum", "brief": "c_sum", "short": "c_sum", "saransh": "c_sum",
    "सारांश": "c_sum",
    "sort": "c_sort", "sorting": "c_sort", "order_by": "c_sort", "list": "c_list", "array": "c_list",
    "docker": "c_docker", "container": "c_docker", "containers": "c_docker",
    "kubernetes": "c_k8s", "k8s": "c_k8s", "pod": "c_pod", "pods": "c_pod",
    "kafka": "c_kafka", "spark": "c_spark", "redis": "c_redis", "postgres": "c_pg", "postgresql": "c_pg",
    "circuit": "c_cb", "breaker": "c_cb", "fallback": "c_fallback", "retry": "c_retry", "retries": "c_retry",
    "streaming": "c_stream", "stream": "c_stream", "sse": "c_sse",
    "duplicate": "c_dedupe", "duplicates": "c_dedupe", "dedupe": "c_dedupe", "deduplicate": "c_dedupe",
    "free": "c_free", "trial": "c_trial", "discount": "c_discount", "coupon": "c_discount",
    "upgrade": "c_upgrade", "downgrade": "c_downgrade", "renew": "c_renew", "renewal": "c_renew",
    "pan": "c_pan", "aadhaar": "c_aadhaar", "aadhar": "c_aadhaar", "ifsc": "c_ifsc",
    "kyc": "c_kyc", "केवाईसी": "c_kyc", "केवायसी": "c_kyc",
    "document": "c_doc", "documents": "c_doc", "docs": "c_doc", "pdf": "c_pdf", "पीडीएफ": "c_pdf",
    "दस्तावेज": "c_doc", "कागदपत्रे": "c_doc", "kaagaz": "c_doc",
    "security": "c_sec", "secure": "c_sec", "encrypt": "c_enc", "encryption": "c_enc",
    "privacy": "c_priv", "pii": "c_pii", "redact": "c_redact", "redaction": "c_redact", "mask": "c_redact",
    "injection": "c_inj", "prompt": "c_prompt", "llm": "c_llm", "model": "c_model",
    "python": "c_python", "javascript": "c_js", "rust": "c_rust", "java": "c_java", "sql": "c_sql",
    "fastapi": "c_fastapi", "django": "c_django", "flask": "c_flask",
    "work": "c_work", "works": "c_work", "working": "c_work", "kaam": "c_work", "काम": "c_work",
    "start": "c_start", "started": "c_start", "begin": "c_start", "install": "c_install",
    "benefit": "c_benefit", "benefits": "c_benefit", "advantage": "c_benefit", "advantages": "c_benefit",
    "fayda": "c_benefit", "fayde": "c_benefit", "फायदे": "c_benefit",
}


def _light_stem(tok: str) -> str:
    mapped = _CONCEPT_MAP.get(tok)
    if mapped is not None:
        return mapped
    if tok.isascii() and len(tok) > 5:
        for suf in ("ation", "ition", "ment", "ness", "ing", "ied", "ies", "ers", "ed", "es"):
            if tok.endswith(suf) and len(tok) - len(suf) >= 3:
                stem = tok[: -len(suf)]
                return _CONCEPT_MAP.get(stem, stem)
        if tok.endswith("s") and not tok.endswith("ss"):
            stem = tok[:-1]
            return _CONCEPT_MAP.get(stem, stem)
    return tok


@lru_cache(maxsize=65_536)
def _hash_bucket_sign(feature: str, dim: int) -> tuple[int, float]:
    digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
    val = struct.unpack("<Q", digest)[0]
    bucket = int(val % dim)
    sign = 1.0 if ((val >> 63) & 1) == 0 else -1.0
    return bucket, sign


class Embedder(Protocol):
    dim: int

    def embed(self, text: str) -> NDArray[np.float32]: ...


class LocalMultilingualEmbedder:
    """Fast CPU multilingual embedder combining concept-mapped words + bigrams + char n-grams."""

    def __init__(self, dim: int = 384) -> None:
        self.dim = dim

    def embed(self, text: str) -> NDArray[np.float32]:
        dim = self.dim
        if not text or not text.strip():
            return np.zeros(dim, dtype=np.float32)

        norm = unicodedata.normalize("NFKC", text).translate(_DEVANAGARI_DIGITS).lower()
        raw_tokens = _TOKEN_RE.findall(norm)
        content_tokens: list[str] = []
        for t in raw_tokens:
            if t in _STOPWORDS:
                continue
            st = _light_stem(t)
            if st:
                content_tokens.append(st)

        if not content_tokens:
            content_tokens = [_light_stem(t) for t in raw_tokens]

        buf = [0.0] * dim
        hash_fn = _hash_bucket_sign
        seen_counts: dict[str, int] = {}
        for tok in content_tokens:
            cnt = seen_counts.get(tok, 0) + 1
            seen_counts[tok] = cnt
            tf_w = 1.0 / (1.0 + 0.35 * (cnt - 1))
            # Concepts get strong boost so EN / Hindi / Marathi / Hinglish paraphrases align
            is_concept = tok.startswith("c_")
            w = (2.8 if is_concept else 2.0) * tf_w
            b, s = hash_fn(f"w:{tok}", dim)
            buf[b] += s * w

            # Add character trigrams/4-grams for non-concept tokens (typo & morphology resilience)
            if not is_concept and len(tok) >= 4:
                padded = f"<{tok}>"
                plen = len(padded)
                for n in (3, 4):
                    prefix = "c3:" if n == 3 else "c4:"
                    for i in range(plen - n + 1):
                        cb, cs = hash_fn(prefix + padded[i : i + n], dim)
                        buf[cb] += cs * 0.42

        # Unordered co-occurrence pairs of core tokens (order-invariant paraphrase similarity!)
        uniq = sorted(set(content_tokens))[:14]
        ulen = len(uniq)
        for i in range(ulen):
            ui = uniq[i]
            for j in range(i + 1, min(i + 5, ulen)):
                b, s = hash_fn(f"p:{ui}|{uniq[j]}", dim)
                buf[b] += s * 0.95

        nrm_sq = 0.0
        for v in buf:
            nrm_sq += v * v
        nrm = math.sqrt(nrm_sq)
        if nrm > 1e-8:
            inv = 1.0 / nrm
            buf = [v * inv for v in buf]
        return np.asarray(buf, dtype=np.float32)


class SentenceTransformerEmbedder:
    """Optional HuggingFace sentence-transformers multilingual backend."""

    def __init__(self, model_name: str) -> None:
        from sentence_transformers import SentenceTransformer  # type: ignore[import-not-found]

        self._model = SentenceTransformer(model_name)
        self.dim = int(self._model.get_sentence_embedding_dimension() or 384)

    def embed(self, text: str) -> NDArray[np.float32]:
        arr = self._model.encode(text, normalize_embeddings=True)
        return np.asarray(arr, dtype=np.float32)


def build_embedder(
    backend: str = "local",
    *,
    model_name: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    dim: int = 384,
) -> Embedder:
    if backend == "sentence-transformers":
        try:
            return SentenceTransformerEmbedder(model_name)
        except Exception:
            return LocalMultilingualEmbedder(dim=dim)
    return LocalMultilingualEmbedder(dim=dim)
