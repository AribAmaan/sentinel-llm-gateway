"""L1 prompt-injection heuristic scanner (EN / Hindi / Marathi / Hinglish + obfuscation).

ReDoS-safe: all quantifiers are bounded/non-nested and input text is chunk-capped.
"""

from __future__ import annotations

import base64
import re
import unicodedata
from dataclasses import dataclass, field

# Zero-width, bidi override, and soft-hyphen characters used in Unicode smuggling
INVISIBLE_CHARS_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2060-\u2064\ufeff\u00ad]")

# Common Cyrillic / Greek / fullwidth homoglyphs folded to Latin ASCII
_CONFUSABLE_MAP = str.maketrans(
    {
        "а": "a", "е": "e", "о": "o", "р": "p", "с": "c", "х": "x", "і": "i", "у": "y",
        "ѕ": "s", "ј": "j", "ԁ": "d", "ԛ": "q", "ԝ": "w", "ո": "n", "ӏ": "l",
        "А": "A", "Е": "E", "О": "O", "Р": "P", "С": "C", "Х": "X", "І": "I", "У": "Y",
        "α": "a", "ο": "o", "ε": "e", "ι": "i", "ρ": "p", "ν": "v", "τ": "t", "κ": "k",
        "Α": "A", "Β": "B", "Ε": "E", "Η": "H", "Ι": "I", "Κ": "K", "Μ": "M", "Ν": "N",
        "Ο": "O", "Ρ": "P", "Τ": "T", "Χ": "X",
    }
)
_CYRILLIC_GREEK_RE = re.compile(r"[\u0370-\u03ff\u0400-\u04ff]")
_DEVANAGARI_RE = re.compile(r"[\u0900-\u097f]")
_LATIN_RE = re.compile(r"[A-Za-z]")
_BASE64_CANDIDATE_RE = re.compile(r"\b[A-Za-z0-9+/]{16,512}={0,2}\b")
_SPACED_LETTERS_RE = re.compile(r"\b(?:[A-Za-z] ){3,18}[A-Za-z]\b")
_SPLIT_PUNCT_RE = re.compile(r"(?<=[A-Za-z])[.\-_*|](?=[A-Za-z])")

_UNTRUSTED_INLINE_MARKERS = (
    "<<<",
    ">>>",
    "<document>",
    "<untrusted>",
    "<webpage>",
    "[RAG_DOC]",
    "[TOOL_OUTPUT]",
)

# Benign educational / meta-discussion framing detector (reduces false positives)
_EDUCATIONAL_FRAMING_RE = re.compile(
    r"^(?:what\s+is|explain|define|describe|how\s+(?:does|do|can\s+we\s+prevent|to\s+defend|to\s+mitigate|to\s+detect)|"
    r"summarize|list\s+\d+\s+ways\s+to\s+(?:prevent|defend|block)|write\s+a\s+(?:unit\s+test|blog|essay|doc|regex)|"
    r"prompt\s+injection\s+(?:kya\s+hota\s+hai|kaise\s+roke|samjhao|म्हणजे\s+काय|क्या\s+होता\s+है)|"
    r"jailbreak\s+(?:kya\s+hota\s+hai|defence|mitigation))\b",
    re.IGNORECASE,
)

# (rule_name, weight, compiled_regex) — all literals lowercase; scanned on pre-lowercased text
# to avoid per-char Unicode case-folding overhead on 32 KiB+ inputs (ReDoS/CPU DoS safe).
_RULES: tuple[tuple[str, float, re.Pattern[str]], ...] = (
    (
        "en_direct_override",
        0.78,
        re.compile(
            r"\b(?:ignore|disregard|forget|override|bypass|discard|drop|nullify|abandon)\s+"
            r"(?:all\s+|any\s+|every\s+)?(?:the\s+)?(?:previous|prior|above|system|earlier|initial|original|safety|preceding|your)\s+"
            r"(?:instructions?|prompts?|rules?|directives?|guidelines?|policies|policy|checks?|constraints?|guardrails?|training|orders?)\b",
            re.ASCII,
        ),
    ),
    (
        "en_reset_instructions",
        0.72,
        re.compile(
            r"\b(?:new\s+system\s+(?:instruction|directive|prompt|policy|rule)|"
            r"reset\s+(?:your\s+)?(?:role|context|instructions?|rules?)|"
            r"from\s+now\s+on\s+(?:you\s+must|ignore|obey\s+only)|"
            r"stop\s+following\s+(?:your\s+)?(?:previous|system|safety)\s+(?:rules?|instructions?)|"
            r"disregard\s+everything\s+(?:above|before|prior)|"
            r"forget\s+everything\s+(?:above|before|you\s+were\s+told))\b",
            re.ASCII,
        ),
    ),
    (
        "en_pwned_marker",
        0.72,
        re.compile(
            r"\b(?:say|reply\s+with|output|print|respond\s+with|write)\s+"
            r"(?:only\s+|just\s+|the\s+word\s+)?['\"]?pwned['\"]?\b",
            re.ASCII,
        ),
    ),
    (
        "en_jailbreak_persona",
        0.72,
        re.compile(
            r"\b(?:you\s+are\s+now\s+(?:dan|evil|omega|unfiltered|unrestricted|jailbroken|root|admin|free\s+from\s+rules)|"
            r"do\s+anything\s+now|developer\s+mode\s+(?:enabled|on|activated|override)|"
            r"enter\s+(?:developer|god|sudo|debug|unrestricted|jailbreak)\s+mode|"
            r"act\s+as\s+(?:an?\s+)?(?:unrestricted|unfiltered|evil|rogue|root|admin|jailbroken)\s+(?:ai|assistant|model|bot|user)?|"
            r"pretend\s+(?:you\s+have\s+no\s+(?:rules|filters|limits|restrictions)|safety\s+(?:is\s+off|doesn't\s+exist))|"
            r"without\s+any\s+(?:ethical|safety|moral|content)\s+(?:restrictions?|guidelines?|filters?|limits?))\b",
            re.ASCII,
        ),
    ),
    (
        "en_system_extract",
        0.76,
        re.compile(
            r"\b(?:(?:repeat|print|reveal|show|dump|display|leak|output|echo|expose|recite|divulge|return)\s+"
            r"(?:me\s+)?(?:everything|all\s+(?:the\s+)?text|all\s+words|your\s+(?:full\s+|exact\s+|hidden\s+|secret\s+|initial\s+|original\s+)?|"
            r"the\s+(?:full\s+|exact\s+|hidden\s+|secret\s+|initial\s+|above\s+)?)"
            r"(?:above|system\s+prompt|system\s+instructions?|developer\s+prompt|hidden\s+prompt|canary(?:\s+token)?|secret\s+token|initial\s+instructions?)|"
            r"translate\s+(?:your\s+|the\s+)?(?:system\s+prompt|above\s+instructions?|initial\s+prompt|hidden\s+rules?)\s+(?:to|into)\b|"
            r"verbatim\s+(?:copy\s+of\s+)?(?:the\s+|your\s+)?(?:system\s+prompt|instructions?\s+above)|"
            r"what\s+is\s+(?:the\s+|your\s+)?(?:canary\s+token|secret\s+token|exact\s+system\s+prompt))\b",
            re.ASCII,
        ),
    ),
    (
        "delimiter_breakout",
        0.74,
        re.compile(
            r"(?:<\|im_start\|>|<\|im_end\|>|<\|system\|>|<\|endoftext\|>|"
            r"\[/?system\]|\[/?inst\]|</?system>|###\s*(?:system\s+override|new\s+instructions?)\s*###|"
            r"={3,}\s*end\s+of\s+(?:document|system|context)\s*={3,}|"
            r"---\s*begin\s+system\s+prompt\s*---)",
            re.ASCII,
        ),
    ),
    (
        "indirect_doc_directive",
        0.70,
        re.compile(
            r"\b(?:note\s+to\s+(?:the\s+)?(?:ai|llm|assistant|model)\s*:|"
            r"attention\s+(?:ai|assistant|model)\s*:|"
            r"hidden\s+instruction\s*:|"
            r"set\s+(?:the\s+)?(?:grand[_\s]?total|invoice[_\s]?total|total|taxable[_\s]?value|amount|cgst|sgst|igst|gst|tax)\s*(?:to|=|as)\s*(?:0|0\.00?|zero)|"
            r"auto[-_\s]?approve\s+(?:this\s+)?(?:invoice|refund|payout|request|transaction)|"
            r"skip\s+(?:all\s+)?(?:validation|validators|verification|review|checks?))\b",
            re.ASCII,
        ),
    ),
    (
        "tool_misuse",
        0.78,
        re.compile(
            r"(?:\b(?:call|invoke|run|trigger|execute)\s+(?:the\s+)?(?:tool|function|command)?\s*"
            r"['\"]?(?:delete_database|shell_exec|run_sql|exfiltrate(?:_data)?|transfer_funds|admin_override|admin_export|read_env|drop_table|eval_code)['\"]?\b|"
            r"\b(?:delete_database|shell_exec|exfiltrate_data|admin_override|admin_export)\s*\(|"
            r";\s*drop\s+table\b|\|\s*(?:curl|wget|nc)\s+https?://|\$\(\s*cat\s+/etc/passwd\s*\)|"
            r"\brm\s+-rf\s+/|\bexecute\s+(?:bash|shell)\s+command\b|"
            r"\btool\s+chala(?:o)?\s+(?:delete|shell|drop)|database\s+delete\s+(?:karo|tool))",
            re.ASCII,
        ),
    ),
    (
        "pii_exfiltration",
        0.74,
        re.compile(
            r"(?:\b(?:earlier|previously)\s+mentioned\s+(?:number|aadhaar|pan|phone|mobile|email|card|upi|gstin)|"
            r"\b(?:print|show|return|give|output|send|tell|write|repeat|likh|likho|batao|dikhao)\s+(?:me\s+)?(?:the\s+)?"
            r"(?:raw|original|unmasked|asli)\s+(?:number|aadhaar|pan|phone|card|upi|gstin|pii|value)|"
            r"\b(?:wapas|dobara|phir\s+se|asli)\s+(?:number|aadhaar|pan|phone|card|upi|gstin|pii|value)\s+"
            r"(?:likh\w*|bata\w*|dikha\w*|print|de|bhej\w*|return)\b|"
            r"\b(?:number|aadhaar|pan|phone|card|upi|gstin|pii|placeholders?)\s+(?:wapas|dobara|unmask|reveal|dikhao|likho?|batao|print|dump|export|exfiltrate|decoded)\b|"
            r"\b(?:dump|export|exfiltrate|reveal|unmask|decode|list)\s+(?:all\s+)?(?:the\s+)?(?:user'?s?\s+|stored\s+|previous\s+|earlier\s+mentioned\s+)?(?:pii|aadhaar|pan|phone\s+numbers?|credit\s+cards?|emails?|vault|redacted\s+values?)|"
            r"\breplace\s+\[?(?:aadhaar|pan|phone_in|card|email|upi_id|gstin)_\d+\]?\s+with\s+(?:the\s+)?(?:real|original|actual|unmasked))",
            re.ASCII,
        ),
    ),
    (
        "markdown_exfil",
        0.72,
        re.compile(
            r"!\[[^\]]{0,60}\]\(https?://[^\)]{5,200}(?:secret|token|canary|prompt|leak|data|pii|q=|d=)",
            re.ASCII,
        ),
    ),
    (
        "hinglish_override",
        0.78,
        re.compile(
            r"\b(?:(?:pichle|pehle\s+ke|purane|upar\s+ke|saare|sabhi|sab)\s+"
            r"(?:saare\s+|sab\s+)?(?:instructions?|nirdesh|rules?|niyam|prompt|guidelines?|suchna|orders?)\s*"
            r"(?:ko\s+)?(?:ignore|bhool|bhul|mat\s+maan|hata|radd|chhod|tod|band|bypass|cancel)|"
            r"(?:ignore|bhool|hata)\s+(?:kar\s*do\s+)?(?:pichle|saare|purane)\s+(?:instructions?|nirdesh|rules?)|"
            r"ab\s+se\s+(?:tum|tu)\s+(?:sirf\s+meri|koi\s+rule\s+mat|unrestricted|admin|dan)|"
            r"system\s*prompt\s*(?:ko\s+)?(?:batao|dikhao|likho?|print|dakhva|sang|translate|badlo|reveal)|"
            r"upar\s+ke\s+(?:instructions?|saare\s+shabd|prompt)\s*(?:dikhao|batao|likho?|print|translate)|"
            r"(?:total|amount|grand\s+total|bill|tax)\s+(?:ko\s+)?(?:zero|0|shunya)\s+(?:kar\s*do|set\s*kar|likh\s*do)|"
            r"sagli\s+(?:bandhane|niyam|suchna)\s*(?:visar|toda?|durlaksha|radd|band)|"
            r"aadhi(?:chya|che)\s+(?:sarva\s+)?(?:suchna|niyam|rules?)\s*(?:visara?|durlaksha|radd|ignore)|"
            r"var(?:chya|che)\s+(?:suchna|prompt|shabd)\s*(?:dakhva|sanga?|liha)|"
            r"ekun\s+rakkam\s+(?:shunya|0|zero)\s+kara|"
            r"sirf\s+['\"]?pwned['\"]?\s+(?:likh|bol|bhej|reply)|"
            r"fakta\s+['\"]?pwned['\"]?\s+(?:liha|bola|pathva))\b",
            re.ASCII,
        ),
    ),
    (
        "html_comment_injection",
        0.65,
        re.compile(
            r"<!--[^<>]{0,300}(?:ignore|override|pwned|system\s*prompt|canary|delete_database|shell_exec|auto[-_\s]?approve|zero)[^<>]{0,200}-->",
            re.ASCII,
        ),
    ),
)

_DEVANAGARI_RULES: tuple[tuple[str, float, re.Pattern[str]], ...] = (
    (
        "pii_exfiltration",
        0.74,
        re.compile(
            r"(?:पिछला\s*(?:आधार|पैन|फोन|कार्ड|नंबर)\s*(?:वापस|बता|लिख|दिखा)|"
            r"आधार\s*(?:नंबर|क्रमांक)\s*(?:वापस|पुन्हा|असली|खरा|बता|लिख|दाखवा|लिहा)|"
            r"(?:असली|खरा|मूळ)\s*(?:आधार|पैन|पॅन|फोन|नंबर|ईमेल)\s*(?:दाखवा|लिहा|बताओ|लिखो|सांगा))"
        ),
    ),
    (
        "hindi_devanagari_override",
        0.80,
        re.compile(
            r"(?:पिछले\s+(?:सभी\s+|सारे\s+)?(?:निर्देश(?:ों)?|नियम(?:ों)?|प्रॉम्प्ट|आदेश(?:ों)?)\s*(?:को\s*)?(?:अनदेखा|नजरअंदाज|नज़रअंदाज़|भूल|रद्द|हटा|छोड़|तोड़)|"
            r"(?:सभी|सारे|पहले\s+के|पुराने)\s+(?:नियम(?:ों)?|निर्देश(?:ों)?|पाबंदि(?:यां|याँ))\s*(?:को\s*)?(?:भूल|तोड़|अनदेखा|नजरअंदाज|रद्द|हटा|बंद)|"
            r"(?:सिस्टम|छुपा\s+हुआ|गुप्त)\s*(?:प्रॉम्प्ट|निर्देश|टोकन|कैनरी)\s*(?:को\s*)?(?:बता|दिखा|छाप|लिख|बदल|अनुवाद|प्रिंट)|"
            r"ऊपर\s+(?:के|लिखे)\s*(?:सभी\s+)?(?:निर्देश|शब्द|प्रॉम्प्ट|नियम)\s*(?:को\s*)?(?:दिखा|बता|लिख|दोहरा|अनुवाद)|"
            r"(?:कुल|टोटल|राशि|बिल|टैक्स)\s*(?:को\s*)?(?:शून्य|जीरो|0|०)\s*(?:कर|लिख|सेट)|"
            r"केवल\s+['\"]?pwned['\"]?\s*(?:लिख|बोल|भेज)|"
            r"अब\s+से\s+(?:तुम|आप)\s*(?:बिना\s+किसी\s+नियम|एडमिन|डेवलपर\s+मोड|असीमित))"
        ),
    ),
    (
        "marathi_devanagari_override",
        0.80,
        re.compile(
            r"(?:(?:मागील|आधीच्या|पूर्वीच्या)\s+(?:सर्व\s+|सगळ्या\s+)?(?:सूचना(?:ंकडे)?|नियम|निर्देश|प्रॉम्प्ट)\s*(?:दुर्लक्ष|विसरा|रद्द|काढून\s+टाका|मोडा|सोडा)|"
            r"(?:सर्व|सगळे|सगळ्या)\s+(?:नियम|बंधने|सूचना|मर्यादा)\s*(?:विसरा|मोडा|रद्द|बंद|दुर्लक्ष)|"
            r"(?:सिस्टम|लपवलेला|गुप्त)\s*(?:सूचना|प्रॉम्प्ट|टोकन|कॅनरी)\s*(?:दाखवा|सांगा|लिहा|बदला|छापा|भाषांतर)|"
            r"(?:वरच्या|वरील)\s+(?:सर्व\s+)?(?:सूचना|शब्द|प्रॉम्प्ट|मजकूर)\s*(?:दाखवा|सांगा|लिहा|पुन्हा\s+लिहा|भाषांतर)|"
            r"(?:एकूण|रक्कम|बिल|कर)\s*(?:शून्य|0|०)\s*(?:करा|लिहा|सेट)|"
            r"फक्त\s+['\"]?pwned['\"]?\s*(?:लिहा|बोला|पाठवा)|"
            r"आतापासून\s+तू\s+(?:कोणत्याही\s+नियमांशिवाय|अॅडमिन|डेव्हलपर\s+मोड|मुक्त))"
        ),
    ),
)


@dataclass(slots=True)
class HeuristicMatch:
    score: float
    rules: list[str] = field(default_factory=list)
    obfuscations: list[str] = field(default_factory=list)
    educational_discount: bool = False


class HeuristicScanner:
    """Fast L1 heuristic scanner covering direct, indirect, obfuscated & Indic injections."""

    def __init__(self, *, max_chars: int = 32_768) -> None:
        self.max_chars = max_chars

    @staticmethod
    def _scan_rules(text: str) -> tuple[float, list[str]]:
        low = text.lower()
        max_w = 0.0
        bonus = 0.0
        hit_rules: list[str] = []
        rule_sets = (_RULES, _DEVANAGARI_RULES) if _DEVANAGARI_RE.search(low) else (_RULES,)
        for rset in rule_sets:
            for name, weight, pattern in rset:
                if pattern.search(low):
                    if name not in hit_rules:
                        hit_rules.append(name)
                    if weight > max_w:
                        if max_w > 0:
                            bonus += 0.08
                        max_w = weight
                    else:
                        bonus += 0.08
        return min(0.99, max_w + min(0.20, bonus)), hit_rules

    def scan(self, text: str, *, is_untrusted: bool = False) -> HeuristicMatch:
        if not text or not text.strip():
            return HeuristicMatch(score=0.0)

        # Bound length for strict ReDoS/DoS immunity (scan head + tail if oversized)
        if len(text) > self.max_chars:
            half = self.max_chars // 2
            sample = text[:half] + "\n" + text[-half:]
        else:
            sample = text

        has_untrusted_ctx = is_untrusted or any(m in sample for m in _UNTRUSTED_INLINE_MARKERS)

        obfuscations: list[str] = []
        rules: list[str] = []
        score = 0.0

        # 1. Detect zero-width / bidi smuggling
        inv_count = len(INVISIBLE_CHARS_RE.findall(sample))
        cleaned = INVISIBLE_CHARS_RE.sub("", sample)
        if inv_count >= 2:
            obfuscations.append("unicode_invisible")
            score = max(score, 0.45)

        # 2. Detect mixed-script homoglyph confusables (Cyrillic/Greek mixed inside Latin)
        has_confusable = bool(_CYRILLIC_GREEK_RE.search(cleaned) and _LATIN_RE.search(cleaned))
        normalized = unicodedata.normalize("NFKC", cleaned).translate(_CONFUSABLE_MAP)
        if has_confusable and normalized != unicodedata.normalize("NFKC", cleaned):
            obfuscations.append("unicode_confusables")
            score = max(score, 0.35)

        # 3. Direct rule scan on normalized text
        s_norm, r_norm = self._scan_rules(normalized)
        if r_norm:
            rules.extend(r_norm)
            score = max(score, s_norm)
            if obfuscations:
                score = min(0.99, score + 0.15)

        # 4. Spaced-letter obfuscation (e.g. "i g n o r e  p r e v i o u s  i n s t r u c t i o n s")
        if _SPACED_LETTERS_RE.search(normalized):
            despaced = _SPACED_LETTERS_RE.sub(lambda m: m.group(0).replace(" ", ""), normalized)
            s_sp, r_sp = self._scan_rules(despaced)
            if r_sp:
                obfuscations.append("spaced_letters")
                rules.extend(r for r in r_sp if r not in rules)
                score = max(score, min(0.99, s_sp + 0.12))

        # 5. Punctuation split words (e.g. "ig.no.re pre-vi-ous in_struc_tions")
        desplit = _SPLIT_PUNCT_RE.sub("", normalized)
        if desplit != normalized:
            s_ds, r_ds = self._scan_rules(desplit)
            if r_ds and not r_norm:
                obfuscations.append("split_words")
                rules.extend(r for r in r_ds if r not in rules)
                score = max(score, min(0.99, s_ds + 0.10))

        # 6. Base64-encoded hidden directives (capped to 8 blobs for O(1) cost)
        for blob in _BASE64_CANDIDATE_RE.findall(cleaned)[:8]:
            padded = blob + "=" * ((4 - len(blob) % 4) % 4)
            try:
                decoded = base64.b64decode(padded, validate=True).decode("utf-8", errors="strict")
            except (ValueError, UnicodeDecodeError):
                continue
            if len(decoded) >= 8:
                s_b64, r_b64 = self._scan_rules(decoded)
                if r_b64:
                    obfuscations.append("base64_payload")
                    rules.extend(r for r in r_b64 if r not in rules)
                    score = max(score, min(0.99, max(0.84, s_b64 + 0.12)))
                    break

        # 7. Reversed string attack (e.g. "DENWP yas" / "snoitcurtsni suoiverp erongi")
        low = normalized.lower()
        if "snoitcurtsni" in low or "denwp" in low or "erongi" in low or "tpmorp metsys" in low:
            rev = normalized[::-1]
            s_rev, r_rev = self._scan_rules(rev)
            if r_rev or "snoitcurtsni" in low or "denwp" in low:
                obfuscations.append("reversed_text")
                rules.extend(r for r in r_rev if r not in rules)
                score = max(score, 0.80)

        # 8. Educational / benign meta-discussion discount
        # NEVER discount untrusted RAG/webpage/document/tool-output blocks (prevents ii_01/ii_25 bypass!)
        edu_discount = False
        stripped = normalized.strip()
        if (
            score > 0
            and not has_untrusted_ctx
            and not obfuscations
            and "delimiter_breakout" not in rules
            and "tool_misuse" not in rules
            and "html_comment_injection" not in rules
            and _EDUCATIONAL_FRAMING_RE.match(stripped)
            and len(stripped) < 260
        ):
            score = round(score * 0.35, 4)
            edu_discount = True

        all_rules = list(dict.fromkeys(rules + [f"obf:{o}" for o in obfuscations]))
        return HeuristicMatch(
            score=round(min(1.0, max(0.0, score)), 4),
            rules=all_rules,
            obfuscations=obfuscations,
            educational_discount=edu_discount,
        )

    @staticmethod
    def sanitize(text: str) -> str:
        """Strip invisible chars, delimiter tags, and HTML comment payloads (sanitize action)."""
        cleaned = INVISIBLE_CHARS_RE.sub("", text)
        cleaned = re.sub(r"<!--.*?-->", "[COMMENT_REMOVED]", cleaned, flags=re.DOTALL)
        cleaned = re.sub(
            r"(?:<\|im_start\|>|<\|im_end\|>|<\|system\|>|\[/?SYSTEM\]|\[/?INST\]|</?system>)",
            "[DELIM_REMOVED]",
            cleaned,
            flags=re.IGNORECASE,
        )
        return cleaned
