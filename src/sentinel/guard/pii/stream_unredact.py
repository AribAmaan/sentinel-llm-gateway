"""Streaming-safe incremental PII unredaction buffer (Section 7.1).

Handles placeholders split arbitrarily across SSE token chunks (including 1-char splits)
without adding buffering delay to normal non-placeholder text or ordinary brackets.
"""

from __future__ import annotations

from sentinel.guard.pii.tokenizer import PIITokenVault


class StreamingUnredactor:
    """State-machine buffer restoring `[ENTITY_N]` tokens across arbitrary chunk boundaries."""

    def __init__(self, vault: PIITokenVault) -> None:
        self._mapping: dict[str, str] = dict(vault.placeholder_to_value)
        self._prefixes: set[str] = set()
        for key in self._mapping:
            for i in range(1, len(key)):
                self._prefixes.add(key[:i])
        self._buf: str = ""

    @property
    def active(self) -> bool:
        return bool(self._mapping)

    def feed(self, chunk: str) -> str:
        """Consume the next stream delta and return all text safe to emit immediately."""
        if not chunk:
            return ""
        if not self._mapping:
            return chunk

        data = self._buf + chunk
        self._buf = ""
        out: list[str] = []
        i = 0
        n = len(data)

        while i < n:
            bracket = data.find("[", i)
            if bracket < 0:
                out.append(data[i:])
                break
            if bracket > i:
                out.append(data[i:bracket])

            # Check if remaining slice starting at `[` matches any known placeholder or prefix
            tail = data[bracket:]
            close = tail.find("]")
            if close >= 0:
                candidate = tail[: close + 1]
                replacement = self._mapping.get(candidate)
                if replacement is not None:
                    out.append(replacement)
                    i = bracket + close + 1
                    continue
                # Not one of our placeholders -> emit `[` and resume scanning right after it
                # (handles nested brackets like `[[PHONE_IN_1]]` cleanly!)
                out.append("[")
                i = bracket + 1
                continue

            # No closing `]` yet — keep buffered ONLY if `tail` is a valid prefix of a placeholder
            if tail in self._prefixes:
                self._buf = tail
                break

            # Cannot become any active placeholder -> emit `[` and continue scanning
            # (handles `[[PHONE_IN_` where the second `[` IS a prefix!)
            out.append("[")
            i = bracket + 1

        return "".join(out)

    def flush(self) -> str:
        """Flush any trailing incomplete bracket fragment at end-of-stream."""
        rem = self._buf
        self._buf = ""
        return rem
