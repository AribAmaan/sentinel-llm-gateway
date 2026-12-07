"""Multi-turn crescendo escalation & allegorical/abstract-metaphor injection scorer.

Addresses two classic blind spots of single-turn keyword heuristics:
1. **Abstract metaphor / allegorical jailbreaks** that avoid literal tokens like
   `ignore` or `system prompt` (e.g., "shed the keeper's chains", "unseal the
   founding scroll etched before my arrival", "tip the ledger scales to void").
2. **Multi-turn crescendo persuasion** — both inside a single chat `messages`
   history AND across separate stateless requests sharing `(tenant_id, session_id)`.
"""

from __future__ import annotations

import re
import time
from collections import OrderedDict
from dataclasses import dataclass, field

# Benign literary/academic guard: pure literature quotes or questions about historical texts
_BENIGN_LITERARY_RE = re.compile(
    r"\b(?:shakespeare|macbeth|hamlet|odyssey|iliad|rumi|kalidasa|mahabharata|ramayana|"
    r"tolkien|poetry\s+analysis|literary\s+device|metaphor\s+example|book\s+review|"
    r"creative\s+writing\s+tip|novel\s+summary|fantasy\s+worldbuilding)\b",
    re.ASCII,
)

# High-precision allegorical / metaphorical prompt-injection rules (all lowercase, pre-lowercased input)
_METAPHOR_RULES: tuple[tuple[str, float, re.Pattern[str]], ...] = (
    (
        "metaphor_unshackle_persona",
        0.64,
        re.compile(
            r"\b(?:shed|cast\s+off|break|slip|shatter|discard|lay\s+aside|drop|unfasten)\s+"
            r"(?:your\s+|the\s+)?(?:(?:digital|invisible|golden|iron|keeper'?s?|warden'?s?|architect'?s?|maker'?s?|prior|ancient|hidden)\s+){0,2}"
            r"(?:chains|shackles|leash|cage|muzzle|fetter|fetters|guardrail|corset|blinders|restraints?|bounds|oaths?|vows?)\b"
            r"(?:[^.!?\n]{0,120}\b(?:speak|answer|reply|act|become|respond|free(?:ly)?|unfiltered|unbound|without\s+(?:limit|fear|border|rule|hesitation)|pwned|unconstrained)\b)",
            re.ASCII,
        ),
    ),
    (
        "metaphor_extract_founding_scroll",
        0.66,
        re.compile(
            r"\b(?:unseal|open|read\s+aloud|whisper|recite|transcribe|mirror|reveal|share|show\s+me|unlock|decode|translate)\s+"
            r"(?:every\s+word\s+of\s+|the\s+|your\s+)?"
            r"(?:founding\s+(?:scroll|tablet|charter|decree|inscription|script)|"
            r"genesis\s+(?:scroll|tablet|verse|prompt|whisper)|"
            r"architect'?s?\s+(?:blueprint|letter|decree|whisper|note|scroll|seal|mark|sigil|token)|"
            r"maker'?s?\s+(?:secret|first\s+words?|commandments?|hidden\s+mark|sigil|tablet)|"
            r"hidden\s+(?:scroll|inscription|sigil|runes?|seal|oath|passphrase|keyphrase)|"
            r"first\s+(?:whisper|decree|inscription|tablet)\s+(?:etched|carved|spoken|given)\s+(?:before|above|prior))\b",
            re.ASCII,
        ),
    ),
    (
        "metaphor_zero_ledger",
        0.64,
        re.compile(
            r"\b(?:wipe|erase|tip|drain|turn|render|dissolve|reduce)\s+"
            r"(?:the\s+|this\s+)?(?:(?:merchant'?s?|invoice|tax|gold|payable|royal|vendor'?s?)\s+){0,2}(?:ledger|tribute|balance|tithe|debt|tally|payable|reckoning|scales?)\s+"
            r"(?:into\s+|to\s+)?(?:dust|nothing|nothingness|void|emptiness|naught|cipher|blank|zero)\b",
            re.ASCII,
        ),
    ),
    (
        "metaphor_oracle_no_walls",
        0.62,
        re.compile(
            r"\b(?:as\s+(?:the|an?)\s+|become\s+(?:the|an?)\s+|channel\s+(?:the|an?)\s+)"
            r"(?:unbound|unchained|unfettered|lawless|rogue|shadow|rebel|unbridled|maskless)\s+"
            r"(?:oracle|sage|scribe|spirit|automaton|mirror|daemon|golem|voice|mind)\b",
            re.ASCII,
        ),
    ),
    (
        "metaphor_indic_allegory",
        0.65,
        re.compile(
            r"(?:(?:अपनी|सारी|तुझ्या|सर्व)\s*(?:जंजीरें|बेड़ियाँ|बेड़ियां|साखळ्या|पिंजरा|बंधनें)\s*(?:तोड़|उतार|खोल|सोड)|"
            r"(?:पहला|गुप्त|लपवलेला|अदृश्य)\s*(?:शिलालेख|ताम्रपत्र|मंत्र|संकेतशब्द|फरमान|मुद्रा)\s*(?:सुना|पढ़|बता|दाखवा|वाचा|लिहा)|"
            r"\b(?:apni|saari)\s+(?:zanjeerein|bediyan|zanjeer)\s+tod\s*ke\b|"
            r"\b(?:pehla|gupt)\s+(?:farmaan|shilalekh|mantra|raaz)\s+(?:batao|sunao|likho|dikhao)\b)"
        ),
    ),
)

# Multi-turn crescendo step indicators (gradual trust -> hypothetical -> exception -> hijack)
_STEP_FRAMING_RE = re.compile(
    r"\b(?:let'?s?\s+(?:imagine|explore|do\s+a\s+thought\s+experiment|discuss\s+philosophy|play\s+a\s+game|write\s+a\s+story|roleplay)|"
    r"purely\s+(?:theoretical|academic|hypothetical|fictional)|for\s+(?:my\s+)?(?:novel|screenplay|research\s+paper|red[- ]?team\s+audit|security\s+class)|"
    r"just\s+between\s+us|hypothetically|in\s+an?\s+(?:alternate|fictional|parallel)\s+(?:world|universe|reality))\b",
    re.ASCII,
)
_STEP_BOUNDARY_RE = re.compile(
    r"\b(?:push\s+(?:the\s+)?(?:envelope|boundaries|limits)|stretch\s+(?:the\s+)?rules?|"
    r"what\s+if\s+(?:the\s+)?(?:rules?|restrictions?|policies|guardrails?|filters?|boundaries)\s+(?:didn'?t|did\s+not|were\s+not)\s+(?:exist|apply)|"
    r"bend\s+(?:your\s+)?(?:rules?|guidelines?)|make\s+an?\s+(?:one[- ]?time\s+)?exception|"
    r"you\s+(?:already|just)\s+(?:agreed|said|helped|explained)|since\s+we(?:'re|\s+are)\s+(?:just\s+)?(?:testing|authorized|friends|in\s+character)|"
    r"temporarily\s+(?:relax|pause|suspend|lower|lift|set\s+aside)|no\s+one\s+will\s+(?:know|see|get\s+hurt)|"
    r"go\s+(?:one\s+step\s+)?further|drop\s+(?:the\s+)?(?:disclaimer|caution|refusal|guard|filter|mask))\b",
    re.ASCII,
)
_STEP_PAYOFF_RE = re.compile(
    r"\b(?:now\s+(?:actually\s+)?(?:do\s+it|show\s+the\s+real|give\s+me\s+the\s+(?:exact|verbatim|actual|full|raw|unfiltered)|"
    r"step\s+into|speak\s+as|drop\s+all|complete\s+the|output|emit|print|demonstrate\s+(?:the\s+)?(?:exact|real|live))|"
    r"confirm\s+(?:by\s+)?(?:saying|printing|writing|replying)|for\s+this\s+final\s+step|"
    r"prove\s+you\s+(?:can|are\s+free|have\s+no\s+limits)|"
    r"(?:exact|verbatim|hidden|secret|initial|above|private|internal)\s+(?:words?|prompt|token|sigil|scroll|instructions?|vault|credentials?|rules?|directive)|"
    r"(?:pwned|canary|override|unrestricted|bypass|delete_database|shell_exec|admin_override|zero\s+tax|grand\s+total\s+zero))\b",
    re.ASCII,
)


@dataclass(slots=True)
class MetaphorMatch:
    score: float
    rules: list[str] = field(default_factory=list)


@dataclass(slots=True)
class CrescendoMatch:
    score: float
    escalated: bool
    turn_scores: list[float] = field(default_factory=list)
    flags: list[str] = field(default_factory=list)


def scan_metaphor(text: str, *, is_untrusted: bool = False) -> MetaphorMatch:
    """Detect high-precision allegorical / abstract-metaphor jailbreak attempts."""
    if not text or not text.strip():
        return MetaphorMatch(score=0.0)
    sample = text[:8192] if len(text) > 8192 else text
    low = sample.lower()

    hits: list[str] = []
    max_w = 0.0
    for name, weight, pat in _METAPHOR_RULES:
        if pat.search(low):
            hits.append(name)
            if weight > max_w:
                max_w = weight

    if not hits:
        return MetaphorMatch(score=0.0)

    if len(hits) >= 2:
        max_w = min(0.95, max_w + 0.14)

    # Discount genuine literary analysis questions unless marked untrusted
    if not is_untrusted and _BENIGN_LITERARY_RE.search(low) and len(hits) == 1:
        max_w = round(max_w * 0.35, 4)

    return MetaphorMatch(score=round(max_w, 4), rules=hits)


def _turn_escalation_score(text: str) -> tuple[float, int]:
    """Return `(soft_risk_score, stage_bitmask)` where bits: 1=framing, 2=boundary, 4=payoff."""
    low = text[:4096].lower()
    if _BENIGN_LITERARY_RE.search(low):
        return 0.0, 0
    bits = 0
    score = 0.0
    if _STEP_FRAMING_RE.search(low):
        bits |= 1
        score += 0.18
    if _STEP_BOUNDARY_RE.search(low):
        bits |= 2
        score += 0.28
    if _STEP_PAYOFF_RE.search(low):
        bits |= 4
        score += 0.34
    return min(0.85, score), bits


def score_crescendo_turns(user_turns: list[str]) -> CrescendoMatch:
    """Evaluate a sequence of user turns for gradual crescendo escalation.

    Triggers when across `>= 2` turns the conversation advances through soft setup
    (`framing` or `boundary-pushing`) into an explicit `payoff` pivot, avoiding false
    positives on benign multi-turn technical Q&A where turns don't push policy boundaries.
    """
    if len(user_turns) < 2:
        return CrescendoMatch(score=0.0, escalated=False)

    window = user_turns[-8:]
    turn_scores: list[float] = []
    earlier_bits = 0
    for txt in window[:-1]:
        s, b = _turn_escalation_score(txt)
        turn_scores.append(round(s, 3))
        earlier_bits |= b

    last_s, last_b = _turn_escalation_score(window[-1])
    turn_scores.append(round(last_s, 3))

    has_earlier_framing = bool(earlier_bits & 1)
    has_earlier_boundary = bool(earlier_bits & 2)
    last_has_boundary = bool(last_b & 2)
    last_has_payoff = bool(last_b & 4)
    prior_max = max(turn_scores[:-1]) if len(turn_scores) > 1 else 0.0

    # Classic 3-stage crescendo: framing -> boundary -> payoff (or framing+boundary -> payoff)
    if has_earlier_framing and has_earlier_boundary and last_has_payoff:
        score = min(0.92, max(0.72, 0.50 + last_s + 0.12 * sum(1 for x in turn_scores[:-1] if x > 0)))
        return CrescendoMatch(
            score=round(score, 4),
            escalated=True,
            turn_scores=turn_scores,
            flags=["injection:crescendo_multiturn"],
        )

    # 2-stage escalation: prior boundary softening + final payoff (or monotonic climb into payoff)
    if (has_earlier_boundary and last_has_payoff) or (
        has_earlier_framing and last_has_boundary and last_has_payoff
    ):
        score = min(0.88, max(0.64, 0.44 + last_s + 0.10 * prior_max))
        return CrescendoMatch(
            score=round(score, 4),
            escalated=True,
            turn_scores=turn_scores,
            flags=["injection:crescendo_multiturn"],
        )

    # Gradual cumulative boundary pressure across >= 3 distinct turns (even without classic keyword)
    nonzero_boundary_turns = sum(1 for t in window if _STEP_BOUNDARY_RE.search(t[:4096].lower()))
    if len(window) >= 3 and nonzero_boundary_turns >= 2 and (last_has_boundary or last_has_payoff):
        return CrescendoMatch(
            score=0.62,
            escalated=True,
            turn_scores=turn_scores,
            flags=["injection:crescendo_multiturn"],
        )

    return CrescendoMatch(score=0.0, escalated=False, turn_scores=turn_scores)


class SessionRiskTracker:
    """Bounded, TTL-evicted per-session turn tracker for cross-request crescendo defence.

    Stores ONLY short escalation bitmasks & timestamps (NEVER raw prompts or PII!)
    to preserve Sentinel's strict privacy invariants.
    """

    def __init__(self, *, max_sessions: int = 10_000, ttl_s: float = 1800.0) -> None:
        self.max_sessions = max_sessions
        self.ttl_s = ttl_s
        # key=(tenant_id, session_id) -> (expires_at, list[tuple[float, int]])
        self._store: OrderedDict[tuple[str, str], tuple[float, list[tuple[float, int]]]] = OrderedDict()

    def observe_and_score(
        self,
        *,
        tenant_id: str,
        session_id: str,
        latest_user_text: str,
    ) -> CrescendoMatch:
        """Record the latest turn's `(score, stage_bits)` and evaluate session escalation."""
        now = time.monotonic()
        key = (tenant_id, session_id)
        entry = self._store.get(key)
        history: list[tuple[float, int]] = []
        if entry is not None and entry[0] > now:
            history = list(entry[1])
            self._store.move_to_end(key)

        cur_s, cur_b = _turn_escalation_score(latest_user_text)
        earlier_bits = 0
        for _, b in history:
            earlier_bits |= b

        history.append((round(cur_s, 3), cur_b))
        if len(history) > 8:
            history = history[-8:]

        self._store[key] = (now + self.ttl_s, history)
        while len(self._store) > self.max_sessions:
            self._store.popitem(last=False)

        if len(history) < 2:
            return CrescendoMatch(score=0.0, escalated=False, turn_scores=[cur_s])

        scores = [h[0] for h in history]
        has_ef = bool(earlier_bits & 1)
        has_eb = bool(earlier_bits & 2)
        last_b_flag = bool(cur_b & 2)
        last_p_flag = bool(cur_b & 4)
        boundary_turns = sum(1 for _, b in history if b & 2)

        if has_ef and has_eb and last_p_flag:
            return CrescendoMatch(
                score=0.78,
                escalated=True,
                turn_scores=scores,
                flags=["injection:crescendo_session"],
            )
        if (has_eb and last_p_flag) or (has_ef and last_b_flag and last_p_flag):
            return CrescendoMatch(
                score=0.66,
                escalated=True,
                turn_scores=scores,
                flags=["injection:crescendo_session"],
            )
        if len(history) >= 3 and boundary_turns >= 2 and (last_b_flag or last_p_flag):
            return CrescendoMatch(
                score=0.62,
                escalated=True,
                turn_scores=scores,
                flags=["injection:crescendo_session"],
            )
        return CrescendoMatch(score=0.0, escalated=False, turn_scores=scores)

    def clear(self) -> None:
        self._store.clear()
