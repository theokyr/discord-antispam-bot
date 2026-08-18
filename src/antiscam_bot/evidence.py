from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
import re


_ALLOWED_ACTIONS = frozenset(
    {"log", "delete", "ban", "quarantine", "ban_delete_log", "delete_log"}
)
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


@dataclass(frozen=True)
class EvidenceRecord:
    evidence_id: str
    guild_id: int
    channel_id: int
    message_id: int
    user_id: int
    action: str
    score: int
    reasons: Iterable[str]
    sha256: str
    ocr_snippet: str = ""
    extracted_urls: Iterable[str] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        _require_non_empty_string("evidence_id", self.evidence_id)
        _require_positive_int("guild_id", self.guild_id)
        _require_positive_int("channel_id", self.channel_id)
        _require_positive_int("message_id", self.message_id)
        _require_positive_int("user_id", self.user_id)
        _validate_action(self.action)
        _validate_score(self.score)
        _validate_sha256(self.sha256)
        object.__setattr__(self, "reasons", _freeze_strings("reasons", self.reasons))
        object.__setattr__(
            self,
            "extracted_urls",
            _freeze_strings("extracted_urls", self.extracted_urls),
        )


def build_mod_log_payload(record: EvidenceRecord) -> dict[str, object]:
    return {
        "title": f"Antiscam action: {record.action}",
        "fields": {
            "evidence_id": record.evidence_id,
            "guild_id": str(record.guild_id),
            "channel_id": str(record.channel_id),
            "message_id": str(record.message_id),
            "user_id": str(record.user_id),
            "score": str(record.score),
            "reasons": ", ".join(record.reasons),
            "sha256": record.sha256,
            "ocr_snippet": record.ocr_snippet[:500],
            "extracted_urls": "\n".join(record.extracted_urls[:5]),
        },
    }


def _require_non_empty_string(name: str, value: str) -> None:
    if type(value) is not str or not value:
        raise ValueError(f"{name} must be a non-empty string")


def _require_positive_int(name: str, value: int) -> None:
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive int")


def _validate_action(action: str) -> None:
    if action not in _ALLOWED_ACTIONS:
        raise ValueError(f"invalid evidence action: {action}")


def _validate_score(score: int) -> None:
    if type(score) is not int or score < 0 or score > 100:
        raise ValueError("score must be between 0 and 100")


def _validate_sha256(value: str) -> None:
    if type(value) is not str or not _SHA256_RE.fullmatch(value.casefold()):
        raise ValueError("sha256 must be a 64-character hex string")


def _freeze_strings(name: str, values: Iterable[str]) -> tuple[str, ...]:
    frozen = tuple(values)
    if any(type(value) is not str for value in frozen):
        raise ValueError(f"{name} must contain strings")
    return frozen
