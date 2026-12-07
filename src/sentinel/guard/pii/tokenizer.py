"""Reversible request-scoped PII tokenization (mask / hash / block modes).

Security rule (Section 7.1):
- The plaintext-to-placeholder mapping (`PIITokenVault`) lives ONLY in request memory.
- It is NEVER written to disk, database, Kafka events, or application logs.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

from sentinel.guard.pii.detectors import PIIDetector, PIIFinding
from sentinel.schemas import ChatMessage, PIIMode


@dataclass
class PIITokenVault:
    """Ephemeral in-memory mapping for a single request lifecycle."""

    placeholder_to_value: dict[str, str] = field(default_factory=dict)
    value_to_placeholder: dict[tuple[str, str], str] = field(default_factory=dict)
    counters: dict[str, int] = field(default_factory=dict)

    def get_or_create_mask(self, entity_type: str, value: str) -> str:
        key = (entity_type, value)
        existing = self.value_to_placeholder.get(key)
        if existing is not None:
            return existing
        idx = self.counters.get(entity_type, 0) + 1
        self.counters[entity_type] = idx
        placeholder = f"[{entity_type}_{idx}]"
        self.value_to_placeholder[key] = placeholder
        self.placeholder_to_value[placeholder] = value
        return placeholder

    def known_values(self) -> set[str]:
        return set(self.placeholder_to_value.values())

    def unredact_text(self, text: str) -> str:
        """Restore placeholders back to original values for the response returned to caller."""
        if not self.placeholder_to_value or "[" not in text:
            return text
        out = text
        for placeholder, original in self.placeholder_to_value.items():
            if placeholder in out:
                out = out.replace(placeholder, original)
        return out

    def clear(self) -> None:
        self.placeholder_to_value.clear()
        self.value_to_placeholder.clear()
        self.counters.clear()

    def __repr__(self) -> str:  # Prevent accidental secret printing in tracebacks/logs
        return f"PIITokenVault(entities={dict(self.counters)})"


@dataclass
class RedactionResult:
    messages: list[ChatMessage]
    vault: PIITokenVault
    counts: dict[str, int]
    findings_count: int
    blocked: bool = False
    flags: list[str] = field(default_factory=list)


class PIITokenizer:
    """Applies mask, hash, or block PII policy across OpenAI chat messages."""

    def __init__(self, detector: PIIDetector | None = None) -> None:
        self.detector = detector or PIIDetector()

    @staticmethod
    def _hash_token(entity_type: str, value: str) -> str:
        digest = hashlib.sha256(value.encode("utf-8")).hexdigest()[:10]
        return f"[{entity_type}_HASH_{digest}]"

    def redact_text(
        self,
        text: str,
        *,
        mode: PIIMode,
        vault: PIITokenVault,
        enabled_entities: set[str] | None = None,
        ner_enabled: bool = False,
    ) -> tuple[str, list[PIIFinding]]:
        if mode == "off" or not text:
            return text, []
        findings = self.detector.detect(
            text, enabled_entities=enabled_entities, ner_enabled=ner_enabled
        )
        if not findings:
            return text, []
        if mode == "block":
            return text, findings

        parts: list[str] = []
        cursor = 0
        for f in findings:
            parts.append(text[cursor : f.start])
            if mode == "mask":
                parts.append(vault.get_or_create_mask(f.entity_type, f.value))
            elif mode == "hash":
                parts.append(self._hash_token(f.entity_type, f.value))
            cursor = f.end
        parts.append(text[cursor:])
        return "".join(parts), findings

    def redact_messages(
        self,
        messages: list[ChatMessage],
        *,
        mode: PIIMode,
        enabled_entities: list[str] | None = None,
        ner_enabled: bool = False,
    ) -> RedactionResult:
        vault = PIITokenVault()
        if mode == "off":
            return RedactionResult(messages=list(messages), vault=vault, counts={}, findings_count=0)

        allow = set(enabled_entities) if enabled_entities is not None else None
        if ner_enabled and allow is not None:
            allow = allow | {"PERSON", "ADDRESS"}

        counts: dict[str, int] = {}
        total = 0
        new_messages: list[ChatMessage] = []

        for msg in messages:
            if msg.content is None:
                new_messages.append(msg)
                continue
            if isinstance(msg.content, str):
                redacted, found = self.redact_text(
                    msg.content,
                    mode=mode,
                    vault=vault,
                    enabled_entities=allow,
                    ner_enabled=ner_enabled,
                )
                for f in found:
                    counts[f.entity_type] = counts.get(f.entity_type, 0) + 1
                    total += 1
                new_messages.append(msg.model_copy(update={"content": redacted}))
            else:
                new_parts = []
                for part in msg.content:
                    if isinstance(part, dict) and part.get("type") == "text" and isinstance(part.get("text"), str):
                        redacted, found = self.redact_text(
                            part["text"],
                            mode=mode,
                            vault=vault,
                            enabled_entities=allow,
                            ner_enabled=ner_enabled,
                        )
                        for f in found:
                            counts[f.entity_type] = counts.get(f.entity_type, 0) + 1
                            total += 1
                        p_copy = dict(part)
                        p_copy["text"] = redacted
                        new_parts.append(p_copy)
                    else:
                        new_parts.append(part)
                new_messages.append(msg.model_copy(update={"content": new_parts}))

        flags = [f"pii:{etype.lower()}" for etype in sorted(counts)]
        blocked = mode == "block" and total > 0
        return RedactionResult(
            messages=new_messages,
            vault=vault,
            counts=counts,
            findings_count=total,
            blocked=blocked,
            flags=flags,
        )
