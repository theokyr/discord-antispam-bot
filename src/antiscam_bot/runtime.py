from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, field, replace
from hashlib import sha256
import time
from typing import Any

from antiscam_bot.attachments import (
    AttachmentRejected,
    download_attachment_bytes,
    validate_attachment,
)
from antiscam_bot.config import AppConfig
from antiscam_bot.detectors import (
    BurstResult,
    BurstTracker,
    FixtureCandidate,
    FixtureHash,
    MessageBurstTracker,
    extract_visible_urls,
    normalize_message_content,
)
from antiscam_bot.discord_app import execute_decision, is_config_admin
from antiscam_bot.evidence import EvidenceRecord, build_mod_log_payload
from antiscam_bot.models import GuildConfig, GuildMode
from antiscam_bot.pipeline import AttachmentAnalysisResult, analyze_message_attachment_details
from antiscam_bot.runtime_config import ConfigMutation, MutationError, apply_mutation
from antiscam_bot.scoring import (
    DetectorHealth,
    ModerationDecision,
    aggregate_detector_results,
    decide_action,
)
from antiscam_bot.store import Store
from antiscam_bot.worker import AnalysisQueue


@dataclass(frozen=True)
class RuntimeConfigCommandResult:
    ok: bool
    message: str
    version: int | None = None


@dataclass(frozen=True)
class MessageHandlingResult:
    status: str
    reason: str = ""
    decisions: Iterable[ModerationDecision] = field(default_factory=tuple)
    evidence_ids: Iterable[str] = field(default_factory=tuple)
    action_errors: Iterable[dict[str, str]] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        object.__setattr__(self, "decisions", tuple(self.decisions))
        object.__setattr__(self, "evidence_ids", tuple(self.evidence_ids))
        object.__setattr__(
            self,
            "action_errors",
            tuple(dict(error) for error in self.action_errors),
        )


class AntiscamRuntime:
    def __init__(
        self,
        *,
        app_config: AppConfig,
        store: Store,
        ocr_engine: Any,
        qr_engine: Any,
        fixture_hashes: Iterable[FixtureHash | FixtureCandidate] = (),
        burst_tracker: BurstTracker | None = None,
        message_burst_tracker: MessageBurstTracker | None = None,
        analysis_queue: AnalysisQueue | None = None,
        ignored_channel_ids: Iterable[int] = (),
        trusted_role_ids: Iterable[int] = (),
        now: Callable[[], float] | None = None,
    ) -> None:
        self.app_config = app_config
        self.store = store
        self.ocr_engine = ocr_engine
        self.qr_engine = qr_engine
        self.fixture_hashes = tuple(fixture_hashes)
        self.burst_tracker = burst_tracker or BurstTracker(
            window_seconds=app_config.burst.window_seconds,
            channel_count=app_config.burst.channel_count,
            max_hash_distance=app_config.burst.max_hash_distance,
        )
        self.message_burst_tracker = message_burst_tracker or MessageBurstTracker(
            window_seconds=app_config.burst.window_seconds,
            channel_count=app_config.burst.channel_count,
        )
        self.analysis_queue = analysis_queue or AnalysisQueue(
            max_size=app_config.queue.max_size,
            max_global_workers=app_config.queue.max_global_workers,
            max_per_guild_workers=app_config.queue.max_per_guild_workers,
            job_timeout_seconds=app_config.queue.ocr_timeout_seconds,
        )
        self.ignored_channel_ids = frozenset(ignored_channel_ids)
        self.trusted_role_ids = frozenset(trusted_role_ids)
        self.now = now or time.time
        self._preflight_errors_by_guild: dict[int, tuple[str, ...]] = {}

    async def handle_message(self, message: Any) -> MessageHandlingResult:
        guild = getattr(message, "guild", None)
        if guild is None:
            return _skipped("no_guild")

        author = getattr(message, "author", None)
        if getattr(author, "bot", False):
            return _skipped("bot_author")

        guild_id = _positive_id("guild_id", getattr(guild, "id", None))
        if guild_id in self._preflight_errors_by_guild:
            return MessageHandlingResult(
                status="blocked",
                reason="preflight_failed",
                action_errors=(
                    {
                        "operation": "preflight",
                        "error": "; ".join(self._preflight_errors_by_guild[guild_id]),
                    },
                ),
            )
        channel = getattr(message, "channel", None)
        channel_id = _positive_id("channel_id", getattr(channel, "id", None))
        user_id = _positive_id("user_id", getattr(author, "id", None))
        guild_config = resolve_guild_config(self.app_config, self.store, guild_id)

        ignored_channel_ids = guild_config.ignored_channel_ids | self.ignored_channel_ids
        if channel_id in ignored_channel_ids:
            return _skipped("ignored_channel")

        trusted_role_ids = guild_config.trusted_role_ids | self.trusted_role_ids
        if _role_ids(author) & trusted_role_ids:
            return _skipped("trusted_role")

        attachments = tuple(getattr(message, "attachments", ()) or ())
        message_content = getattr(message, "content", "") or ""
        message_now = self.now()
        message_burst_result = self._record_message_burst(
            guild_config=guild_config,
            guild_id=guild_id,
            user_id=user_id,
            channel_id=channel_id,
            content=message_content,
            has_attachment=bool(attachments),
            now=message_now,
        )
        if not attachments:
            if message_burst_result is not None and message_burst_result.score > 0:
                return await self._handle_message_only_burst(
                    message_burst_result=message_burst_result,
                    guild=guild,
                    guild_config=guild_config,
                    message=message,
                    author=author,
                    guild_id=guild_id,
                    channel_id=channel_id,
                    user_id=user_id,
                    content=message_content,
                )
            return _skipped("no_attachments")

        decisions: list[ModerationDecision] = []
        evidence_ids: list[str] = []
        action_errors: list[dict[str, str]] = []
        eligible_seen = False
        message_burst_added_to_attachment = False

        for index, attachment in enumerate(attachments):
            try:
                attachment_info = validate_attachment(
                    filename=getattr(attachment, "filename", ""),
                    content_type=getattr(attachment, "content_type", None),
                    size=int(getattr(attachment, "size", -1)),
                    max_bytes=guild_config.limits.max_image_bytes,
                )
            except (AttachmentRejected, TypeError, ValueError):
                continue

            eligible_seen = True
            try:
                image_bytes = await download_attachment_bytes(
                    attachment.read,
                    timeout_seconds=guild_config.queue.image_timeout_seconds,
                    max_bytes=guild_config.limits.max_image_bytes,
                    declared_size=attachment_info.size,
                )
            except AttachmentRejected:
                continue

            async def analysis_job() -> AttachmentAnalysisResult:
                nonlocal message_burst_added_to_attachment
                extra_detector_results = ()
                if (
                    message_burst_result is not None
                    and message_burst_result.score > 0
                    and not message_burst_added_to_attachment
                ):
                    extra_detector_results = (message_burst_result,)
                    message_burst_added_to_attachment = True
                return analyze_message_attachment_details(
                    image_bytes=image_bytes,
                    filename=attachment_info.filename,
                    content_type=attachment_info.content_type,
                    size=len(image_bytes),
                    guild_config=guild_config,
                    ocr_engine=self.ocr_engine,
                    qr_engine=self.qr_engine,
                    now=message_now,
                    queue_overloaded=self.analysis_queue.health().queue_overloaded,
                    fixture_hashes=self.fixture_hashes,
                    burst_tracker=self.burst_tracker if guild_config.burst.enabled else None,
                    extra_detector_results=extra_detector_results,
                    user_id=user_id,
                    channel_id=channel_id,
                )

            analysis_result = await self.analysis_queue.run_job(
                analysis_job,
                guild_id=guild_id,
            )
            if not analysis_result.ok:
                continue
            analysis = analysis_result.value
            if not isinstance(analysis, AttachmentAnalysisResult):
                continue
            decision = analysis.decision
            decisions.append(decision)

            if decision.action == "none":
                continue

            log_channel, quarantine_channel = _log_channels_for_decision(
                guild,
                guild_config,
                decision,
            )
            if log_channel is None or (
                decision.action == "quarantine" and quarantine_channel is None
            ):
                return MessageHandlingResult(
                    status="blocked",
                    reason="missing_log_channel",
                    decisions=decisions,
                    evidence_ids=evidence_ids,
                    action_errors=action_errors,
                )

            evidence = _build_evidence_record(
                analysis=analysis,
                decision=decision,
                guild_id=guild_id,
                channel_id=channel_id,
                message_id=_positive_id("message_id", getattr(message, "id", None)),
                user_id=user_id,
                attachment_index=index,
                image_bytes=image_bytes,
            )
            self.store.record_evidence(
                evidence_id=evidence.evidence_id,
                guild_id=evidence.guild_id,
                message_id=evidence.message_id,
                channel_id=evidence.channel_id,
                user_id=evidence.user_id,
                action=evidence.action,
                confidence=decision.confidence,
                score=evidence.score,
                reason=", ".join(evidence.reasons),
                sha256=evidence.sha256,
                ocr_snippet=evidence.ocr_snippet,
                extracted_urls=evidence.extracted_urls,
                action_errors=(),
            )
            evidence_ids.append(evidence.evidence_id)

            payload = _discord_send_payload(evidence)
            if decision.action == "quarantine":
                try:
                    await quarantine_channel.send(**payload)
                except Exception as exc:
                    error = _action_error("quarantine_log", exc)
                    action_errors.append(error)
                    self.store.record_evidence_action_errors(
                        evidence.evidence_id,
                        (error,),
                        _reason_with_action_errors(evidence.reasons, (error,)),
                    )
                    continue

            action_result = await execute_decision(
                decision.action,
                message=message,
                guild=guild,
                user=author,
                log_channel=log_channel,
                payload=payload,
            )
            action_errors.extend(action_result.errors)
            if action_result.errors:
                self.store.record_evidence_action_errors(
                    evidence.evidence_id,
                    action_result.errors,
                    _reason_with_action_errors(evidence.reasons, action_result.errors),
                )

        if not eligible_seen:
            if message_burst_result is not None and message_burst_result.score > 0:
                return await self._handle_message_only_burst(
                    message_burst_result=message_burst_result,
                    guild=guild,
                    guild_config=guild_config,
                    message=message,
                    author=author,
                    guild_id=guild_id,
                    channel_id=channel_id,
                    user_id=user_id,
                    content=message_content,
                )
            return _skipped("no_eligible_attachments", decisions=decisions)

        if _message_burst_needs_fallback(message_burst_result, decisions):
            return await self._handle_message_only_burst(
                message_burst_result=message_burst_result,
                guild=guild,
                guild_config=guild_config,
                message=message,
                author=author,
                guild_id=guild_id,
                channel_id=channel_id,
                user_id=user_id,
                content=message_content,
            )

        return MessageHandlingResult(
            status="processed",
            decisions=decisions,
            evidence_ids=evidence_ids,
            action_errors=action_errors,
        )

    def set_preflight_result(self, guild_id: int, errors: Iterable[str]) -> None:
        guild_id = _positive_id("guild_id", guild_id)
        frozen_errors = tuple(str(error) for error in errors if str(error))
        if frozen_errors:
            self._preflight_errors_by_guild[guild_id] = frozen_errors
        else:
            self._preflight_errors_by_guild.pop(guild_id, None)

    def _record_message_burst(
        self,
        *,
        guild_config: GuildConfig,
        guild_id: int,
        user_id: int,
        channel_id: int,
        content: str,
        has_attachment: bool,
        now: float,
    ) -> BurstResult | None:
        if not guild_config.burst.enabled:
            return None
        return self.message_burst_tracker.record(
            guild_id=guild_id,
            user_id=user_id,
            channel_id=channel_id,
            content=content,
            has_attachment=has_attachment,
            now=now,
        )

    async def _handle_message_only_burst(
        self,
        *,
        message_burst_result: BurstResult,
        guild: Any,
        guild_config: GuildConfig,
        message: Any,
        author: Any,
        guild_id: int,
        channel_id: int,
        user_id: int,
        content: str,
    ) -> MessageHandlingResult:
        decision = decide_action(
            aggregate_detector_results((message_burst_result,)),
            guild_config,
            DetectorHealth.all_healthy(),
        )
        decisions = [decision]
        if decision.action == "none":
            return MessageHandlingResult(status="processed", decisions=decisions)

        log_channel, quarantine_channel = _log_channels_for_decision(
            guild,
            guild_config,
            decision,
        )
        if log_channel is None or (
            decision.action == "quarantine" and quarantine_channel is None
        ):
            return MessageHandlingResult(
                status="blocked",
                reason="missing_log_channel",
                decisions=decisions,
            )

        evidence = _build_message_evidence_record(
            decision=decision,
            guild_id=guild_id,
            channel_id=channel_id,
            message_id=_positive_id("message_id", getattr(message, "id", None)),
            user_id=user_id,
            content=content,
        )
        self.store.record_evidence(
            evidence_id=evidence.evidence_id,
            guild_id=evidence.guild_id,
            message_id=evidence.message_id,
            channel_id=evidence.channel_id,
            user_id=evidence.user_id,
            action=evidence.action,
            confidence=decision.confidence,
            score=evidence.score,
            reason=", ".join(evidence.reasons),
            sha256=evidence.sha256,
            ocr_snippet=evidence.ocr_snippet,
            extracted_urls=evidence.extracted_urls,
            action_errors=(),
        )

        payload = _discord_send_payload(evidence)
        action_result = await execute_decision(
            decision.action,
            message=message,
            guild=guild,
            user=author,
            log_channel=log_channel,
            payload=payload,
        )
        if action_result.errors:
            self.store.record_evidence_action_errors(
                evidence.evidence_id,
                action_result.errors,
                _reason_with_action_errors(evidence.reasons, action_result.errors),
            )
        return MessageHandlingResult(
            status="processed",
            decisions=decisions,
            evidence_ids=(evidence.evidence_id,),
            action_errors=action_result.errors,
        )


def resolve_guild_config(app_config: AppConfig, store: Store, guild_id: int) -> GuildConfig:
    base = app_config.for_guild(guild_id)
    values = store.get_runtime_config_values(guild_id)

    mode = _effective_mode(base, values.get("mode"))
    thresholds = base.thresholds
    high_score = _positive_int_value(values.get("thresholds.high_score"))
    if high_score is not None and high_score >= thresholds.medium_score:
        thresholds = replace(thresholds, high_score=min(high_score, 100))

    mod_log_channel_id = base.mod_log_channel_id
    runtime_mod_log_channel_id = _positive_int_value(
        values.get("channels.mod_log_channel_id"),
    )
    if runtime_mod_log_channel_id is not None:
        mod_log_channel_id = runtime_mod_log_channel_id

    quarantine_channel_id = base.quarantine_channel_id
    runtime_quarantine_channel_id = _positive_int_value(
        values.get("channels.quarantine_channel_id"),
    )
    if runtime_quarantine_channel_id is not None:
        quarantine_channel_id = runtime_quarantine_channel_id

    return replace(
        base,
        mode=mode,
        thresholds=thresholds,
        mod_log_channel_id=mod_log_channel_id,
        quarantine_channel_id=quarantine_channel_id,
    )


def show_runtime_config(
    app_config: AppConfig,
    store: Store,
    guild_id: int,
) -> dict[str, str]:
    guild_config = resolve_guild_config(app_config, store, guild_id)
    return {
        "mode": guild_config.mode.value,
        "ocr_enabled": str(guild_config.ocr.enabled).lower(),
        "high_score": str(guild_config.thresholds.high_score),
        "mod_log_channel_id": str(guild_config.mod_log_channel_id),
        "quarantine_channel_id": str(guild_config.quarantine_channel_id),
    }


def handle_runtime_config_update(
    *,
    app_config: AppConfig,
    store: Store,
    guild_id: int,
    actor_id: int,
    role_ids: Iterable[int],
    has_manage_guild: bool,
    has_administrator: bool,
    key: str,
    value: str,
    confirmed: bool,
) -> RuntimeConfigCommandResult:
    if not is_config_admin(
        user_id=actor_id,
        role_ids=role_ids,
        has_manage_guild=has_manage_guild,
        has_administrator=has_administrator,
        admin_user_ids=app_config.config_admin_user_ids,
        admin_role_ids=app_config.config_admin_role_ids,
    ):
        return RuntimeConfigCommandResult(False, "not authorized")

    try:
        parsed_value = _parse_mutation_value(key, value)
        version = apply_mutation(
            app_config,
            store,
            ConfigMutation(
                guild_id=guild_id,
                actor_id=actor_id,
                key=key,
                value=parsed_value,
                confirmed=confirmed,
            ),
        )
    except (MutationError, ValueError) as exc:
        return RuntimeConfigCommandResult(False, str(exc))

    return RuntimeConfigCommandResult(True, f"updated {key}", version)


def _effective_mode(base: GuildConfig, value: str | None) -> GuildMode:
    if value is None:
        return base.mode

    try:
        mode = GuildMode(value)
    except ValueError:
        return base.mode
    if mode is GuildMode.PRODUCTION and not base.production_allowed:
        return GuildMode.LOG_ONLY
    if mode is GuildMode.QUARANTINE and not base.quarantine_allowed:
        return GuildMode.LOG_ONLY
    return mode


def _positive_int_value(value: str | None) -> int | None:
    if value is None:
        return None
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return None
    if parsed <= 0:
        return None
    return parsed


def _parse_mutation_value(key: str, value: str) -> object:
    int_keys = {
        "thresholds.high_score",
        "channels.mod_log_channel_id",
        "channels.quarantine_channel_id",
    }
    if key in int_keys:
        return int(value)
    return value


def _role_ids(author: Any) -> frozenset[int]:
    return frozenset(
        role.id
        for role in getattr(author, "roles", ()) or ()
        if type(getattr(role, "id", None)) is int and role.id > 0
    )


def _log_channels_for_decision(
    guild: Any,
    guild_config: GuildConfig,
    decision: ModerationDecision,
) -> tuple[Any | None, Any | None]:
    log_channel = _guild_channel(guild, guild_config.mod_log_channel_id)
    quarantine_channel = None
    if decision.action == "quarantine":
        quarantine_channel = _guild_channel(guild, guild_config.quarantine_channel_id)
    return log_channel, quarantine_channel


def _guild_channel(guild: Any, channel_id: int) -> Any | None:
    if channel_id <= 0:
        return None
    get_channel = getattr(guild, "get_channel", None)
    if not callable(get_channel):
        return None
    return get_channel(channel_id)


def _build_evidence_record(
    *,
    analysis: AttachmentAnalysisResult,
    decision: ModerationDecision,
    guild_id: int,
    channel_id: int,
    message_id: int,
    user_id: int,
    attachment_index: int,
    image_bytes: bytes,
) -> EvidenceRecord:
    digest = analysis.sha256 or sha256(image_bytes).hexdigest()
    reasons = (
        sorted(decision.reasons)
        + sorted(decision.gate_reasons)
        + [f"detector:{name}" for name in sorted(decision.detector_names)]
    )
    return EvidenceRecord(
        evidence_id=f"ev_{guild_id}_{message_id}_{attachment_index}_{digest[:12]}",
        guild_id=guild_id,
        channel_id=channel_id,
        message_id=message_id,
        user_id=user_id,
        action=decision.action,
        score=decision.score,
        reasons=reasons,
        sha256=digest,
        ocr_snippet=analysis.ocr_text,
        extracted_urls=analysis.extracted_urls,
    )


def _build_message_evidence_record(
    *,
    decision: ModerationDecision,
    guild_id: int,
    channel_id: int,
    message_id: int,
    user_id: int,
    content: str,
) -> EvidenceRecord:
    normalized = normalize_message_content(content)
    digest = sha256(normalized.encode("utf-8")).hexdigest()
    reasons = (
        sorted(decision.reasons)
        + sorted(decision.gate_reasons)
        + [f"detector:{name}" for name in sorted(decision.detector_names)]
    )
    return EvidenceRecord(
        evidence_id=f"ev_{guild_id}_{message_id}_message_{digest[:12]}",
        guild_id=guild_id,
        channel_id=channel_id,
        message_id=message_id,
        user_id=user_id,
        action=decision.action,
        score=decision.score,
        reasons=reasons,
        sha256=digest,
        extracted_urls=extract_visible_urls(content),
    )


def _message_burst_needs_fallback(
    message_burst_result: BurstResult | None,
    decisions: Iterable[ModerationDecision],
) -> bool:
    if message_burst_result is None or message_burst_result.score <= 0:
        return False
    return not any(
        message_burst_result.metadata_reasons & decision.metadata_reasons
        for decision in decisions
    )


def _discord_send_payload(record: EvidenceRecord) -> dict[str, str]:
    payload = build_mod_log_payload(record)
    fields = payload["fields"]
    lines = [str(payload["title"])]
    for key, value in fields.items():
        if value:
            lines.append(f"{key}: {value}")
    return {"content": "\n".join(lines)[:2000]}


def _action_error(operation: str, exc: Exception) -> dict[str, str]:
    return {"operation": operation, "error": str(exc) or exc.__class__.__name__}


def _reason_with_action_errors(
    reasons: Iterable[str],
    action_errors: Iterable[dict[str, str]],
) -> str:
    parts = list(reasons)
    parts.extend(
        f"action_error:{error['operation']}:{error['error']}"
        for error in action_errors
    )
    return ", ".join(parts)


def _positive_id(name: str, value: object) -> int:
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive int")
    return value


def _skipped(
    reason: str,
    *,
    decisions: Iterable[ModerationDecision] = (),
) -> MessageHandlingResult:
    return MessageHandlingResult(status="skipped", reason=reason, decisions=decisions)
