from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field

from antiscam_bot.detectors import BurstResult, ContentSignal, DetectorResult
from antiscam_bot.models import GuildConfig, GuildMode


Action = str
Confidence = str

_ALLOWED_ACTIONS = frozenset({"none", "log", "quarantine", "ban_delete_log", "delete_log"})
_ALLOWED_CONFIDENCES = frozenset({"low", "medium", "high"})
_METADATA_ONLY_SIGNALS = frozenset(
    {
        ContentSignal.METADATA_BURST,
        ContentSignal.METADATA_ACCOUNT,
        ContentSignal.METADATA_MESSAGE,
        ContentSignal.METADATA_ATTACHMENT,
    }
)
_FIXTURE_SIGNALS = frozenset(
    {
        ContentSignal.EXACT_FIXTURE_MATCH,
        ContentSignal.ORB_VERIFIED_NEAR_FIXTURE,
    }
)
_HEALTH_COMPONENTS = frozenset(
    {
        "image_decoding",
        "hashing",
        "ocr",
        "qr",
        "scoring",
        "persistence",
        "evidence_logging",
        "queue",
        "preflight",
    }
)
_DELETE_LOG_REQUIRED_HEALTH = frozenset(
    {
        "image_decoding",
        "hashing",
        "scoring",
        "persistence",
        "evidence_logging",
        "preflight",
    }
)


@dataclass(frozen=True)
class ScoreInput:
    score: int
    content_signals: Iterable[ContentSignal | str]
    metadata_reasons: Iterable[str]
    reasons: Iterable[str]
    detector_names: Iterable[str] = field(default_factory=frozenset)

    def __post_init__(self) -> None:
        _validate_score(self.score)
        object.__setattr__(
            self,
            "content_signals",
            _freeze_content_signals(self.content_signals),
        )
        object.__setattr__(
            self,
            "metadata_reasons",
            _freeze_strings("metadata_reasons", self.metadata_reasons),
        )
        object.__setattr__(self, "reasons", _freeze_strings("reasons", self.reasons))
        object.__setattr__(
            self,
            "detector_names",
            _freeze_strings("detector_names", self.detector_names),
        )


@dataclass(frozen=True)
class DetectorHealth:
    degraded_components: frozenset[str] = field(default_factory=frozenset)

    def __post_init__(self) -> None:
        components = _freeze_strings("degraded_components", self.degraded_components)
        unknown = components - _HEALTH_COMPONENTS
        if unknown:
            names = ", ".join(sorted(unknown))
            raise ValueError(f"unknown health component: {names}")
        object.__setattr__(self, "degraded_components", components)

    @classmethod
    def all_healthy(cls) -> DetectorHealth:
        return cls()

    @property
    def is_degraded(self) -> bool:
        return bool(self.degraded_components)

    def with_degraded(self, *components: str) -> DetectorHealth:
        return DetectorHealth(
            self.degraded_components | _freeze_strings("components", components)
        )

    def is_healthy(self, component: str) -> bool:
        if component not in _HEALTH_COMPONENTS:
            raise ValueError(f"unknown health component: {component}")
        return component not in self.degraded_components

    def can_delete_and_log(self) -> bool:
        return not bool(self.degraded_components & _DELETE_LOG_REQUIRED_HEALTH)


@dataclass(frozen=True)
class ModerationDecision:
    action: Action
    confidence: Confidence
    score: int
    reasons: frozenset[str]
    content_signals: frozenset[ContentSignal]
    metadata_reasons: frozenset[str]
    detector_names: frozenset[str] = field(default_factory=frozenset)
    gate_reasons: frozenset[str] = field(default_factory=frozenset)
    degraded_components: frozenset[str] = field(default_factory=frozenset)

    def __post_init__(self) -> None:
        if self.action not in _ALLOWED_ACTIONS:
            raise ValueError(f"unknown action: {self.action}")
        if self.confidence not in _ALLOWED_CONFIDENCES:
            raise ValueError(f"unknown confidence: {self.confidence}")
        _validate_score(self.score)
        object.__setattr__(self, "reasons", _freeze_strings("reasons", self.reasons))
        object.__setattr__(
            self,
            "content_signals",
            _freeze_content_signals(self.content_signals),
        )
        object.__setattr__(
            self,
            "metadata_reasons",
            _freeze_strings("metadata_reasons", self.metadata_reasons),
        )
        object.__setattr__(
            self,
            "detector_names",
            _freeze_strings("detector_names", self.detector_names),
        )
        object.__setattr__(
            self,
            "gate_reasons",
            _freeze_strings("gate_reasons", self.gate_reasons),
        )
        object.__setattr__(
            self,
            "degraded_components",
            _freeze_strings("degraded_components", self.degraded_components),
        )


def aggregate_detector_results(
    results: Iterable[DetectorResult | BurstResult],
) -> ScoreInput:
    score = 0
    reasons: set[str] = set()
    content_signals: set[ContentSignal] = set()
    metadata_reasons: set[str] = set()
    detector_names: set[str] = set()

    for result in results:
        score = min(100, score + result.score)
        reasons.update(result.reasons)
        content_signals.update(result.content_signals)
        detector_names.update(result.detector_names)
        if isinstance(result, BurstResult):
            metadata_reasons.update(result.metadata_reasons)

    return ScoreInput(
        score=score,
        content_signals=content_signals,
        metadata_reasons=metadata_reasons,
        reasons=reasons,
        detector_names=detector_names,
    )


def decide_action(
    score_input: ScoreInput,
    guild_config: GuildConfig,
    health: DetectorHealth,
) -> ModerationDecision:
    confidence = _confidence_for_score(score_input.score, guild_config)
    gate_reasons: set[str] = set()
    exact_fixture_match = ContentSignal.EXACT_FIXTURE_MATCH in score_input.content_signals
    content_gate_met = _content_gate_met(score_input.content_signals)

    if confidence == "low":
        return _decision("none", confidence, score_input, health, gate_reasons)

    if confidence == "medium":
        return _decision("log", confidence, score_input, health, gate_reasons)

    if not content_gate_met:
        gate_reasons.add("insufficient_content_signals")
        return _decision("log", confidence, score_input, health, gate_reasons)

    if health.is_degraded:
        gate_reasons.add("degraded_health")

    if guild_config.mode is GuildMode.LOG_ONLY:
        gate_reasons.add("log_only_mode")
        return _decision("log", confidence, score_input, health, gate_reasons)

    if guild_config.mode is GuildMode.QUARANTINE:
        return _decide_quarantine(score_input, guild_config, health, gate_reasons)

    if guild_config.mode is GuildMode.PRODUCTION:
        return _decide_production(
            score_input,
            guild_config,
            health,
            gate_reasons,
            exact_fixture_match,
        )

    gate_reasons.add("unknown_mode")
    return _decision("log", confidence, score_input, health, gate_reasons)


def _decide_quarantine(
    score_input: ScoreInput,
    guild_config: GuildConfig,
    health: DetectorHealth,
    gate_reasons: set[str],
) -> ModerationDecision:
    exact_fixture_match = ContentSignal.EXACT_FIXTURE_MATCH in score_input.content_signals

    if not guild_config.quarantine_allowed:
        gate_reasons.add("quarantine_not_allowed")
        return _decision("log", "high", score_input, health, gate_reasons)

    if health.is_degraded and not (exact_fixture_match and health.can_delete_and_log()):
        return _decision("log", "high", score_input, health, gate_reasons)

    return _decision("quarantine", "high", score_input, health, gate_reasons)


def _decide_production(
    score_input: ScoreInput,
    guild_config: GuildConfig,
    health: DetectorHealth,
    gate_reasons: set[str],
    exact_fixture_match: bool,
) -> ModerationDecision:
    if not guild_config.production_allowed:
        gate_reasons.add("production_not_allowed")
        return _decision("log", "high", score_input, health, gate_reasons)

    if health.is_degraded:
        if exact_fixture_match and health.can_delete_and_log():
            return _decision("delete_log", "high", score_input, health, gate_reasons)
        return _decision("log", "high", score_input, health, gate_reasons)

    return _decision("ban_delete_log", "high", score_input, health, gate_reasons)


def _confidence_for_score(score: int, guild_config: GuildConfig) -> Confidence:
    if score >= guild_config.thresholds.high_score:
        return "high"
    if score >= guild_config.thresholds.medium_score:
        return "medium"
    return "low"


def _content_gate_met(content_signals: frozenset[ContentSignal]) -> bool:
    if content_signals & _FIXTURE_SIGNALS:
        return True
    return len(content_signals) >= 2


def _decision(
    action: Action,
    confidence: Confidence,
    score_input: ScoreInput,
    health: DetectorHealth,
    gate_reasons: set[str],
) -> ModerationDecision:
    return ModerationDecision(
        action=action,
        confidence=confidence,
        score=score_input.score,
        reasons=score_input.reasons,
        content_signals=score_input.content_signals,
        metadata_reasons=score_input.metadata_reasons,
        detector_names=score_input.detector_names,
        gate_reasons=frozenset(gate_reasons),
        degraded_components=health.degraded_components,
    )


def _validate_score(score: int) -> None:
    if type(score) is not int or score < 0 or score > 100:
        raise ValueError("score must be between 0 and 100")


def _freeze_content_signals(
    content_signals: Iterable[ContentSignal | str],
) -> frozenset[ContentSignal]:
    frozen = frozenset(_coerce_content_signal(signal) for signal in content_signals)
    metadata_signals = frozen & _METADATA_ONLY_SIGNALS
    if metadata_signals:
        names = ", ".join(sorted(signal.value for signal in metadata_signals))
        raise ValueError(f"content_signals cannot contain metadata-only signals: {names}")
    return frozen


def _coerce_content_signal(signal: ContentSignal | str) -> ContentSignal:
    if isinstance(signal, ContentSignal):
        return signal
    try:
        return ContentSignal(signal)
    except ValueError:
        raise ValueError(f"unknown content signal: {signal!r}") from None


def _freeze_strings(name: str, values: Iterable[str]) -> frozenset[str]:
    frozen = frozenset(values)
    if any(type(value) is not str for value in frozen):
        raise ValueError(f"{name} must contain strings")
    return frozen
