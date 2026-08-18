from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field

from antiscam_bot.models import GuildMode


_ALLOWED_DEGRADED_COMPONENTS = frozenset(
    {"ocr", "qr", "persistence", "evidence_logging", "preflight"}
)


@dataclass(frozen=True)
class PreflightInput:
    guild_id: int
    mode: GuildMode | str
    has_message_content_intent: bool
    can_manage_messages: bool
    can_ban_members: bool
    can_write_log_channel: bool
    bot_role_above_targets: bool
    sqlite_writable: bool
    ocr_ready: bool
    qr_ready: bool
    fixture_manifest_readable: bool
    can_write_quarantine_channel: bool = True
    ocr_enabled: bool = True

    def __post_init__(self) -> None:
        _require_positive_int("guild_id", self.guild_id)
        object.__setattr__(self, "mode", _coerce_mode(self.mode))
        for field_name in (
            "has_message_content_intent",
            "can_manage_messages",
            "can_ban_members",
            "can_write_log_channel",
            "bot_role_above_targets",
            "sqlite_writable",
            "ocr_enabled",
            "ocr_ready",
            "qr_ready",
            "fixture_manifest_readable",
            "can_write_quarantine_channel",
        ):
            _require_bool(field_name, getattr(self, field_name))


@dataclass(frozen=True)
class PreflightResult:
    ok: bool
    errors: Iterable[str] = field(default_factory=tuple)
    degraded_components: Iterable[str] = field(default_factory=frozenset)

    def __post_init__(self) -> None:
        if type(self.ok) is not bool:
            raise ValueError("ok must be a bool")
        errors = _freeze_error_tuple(self.errors)
        degraded_components = _freeze_string_set(
            "degraded_components",
            self.degraded_components,
        )
        unknown = degraded_components - _ALLOWED_DEGRADED_COMPONENTS
        if unknown:
            names = ", ".join(sorted(unknown))
            raise ValueError(f"unknown degraded component: {names}")
        if self.ok == bool(errors):
            raise ValueError("ok must match whether errors are present")
        object.__setattr__(self, "errors", errors)
        object.__setattr__(
            self,
            "degraded_components",
            degraded_components,
        )


def run_preflight(input: PreflightInput) -> PreflightResult:
    errors: list[str] = []
    degraded_components: set[str] = set()

    _check_common_dependencies(input, errors, degraded_components)

    if input.mode is GuildMode.PRODUCTION:
        _check_production_permissions(input, errors, degraded_components)
    elif input.mode is GuildMode.QUARANTINE:
        _check_quarantine_permissions(input, errors, degraded_components)
    elif input.mode is GuildMode.LOG_ONLY:
        pass
    else:
        errors.append(f"unsupported mode: {input.mode}")
        degraded_components.add("preflight")

    return PreflightResult(
        ok=not errors,
        errors=tuple(errors),
        degraded_components=frozenset(degraded_components),
    )


def _check_common_dependencies(
    input: PreflightInput,
    errors: list[str],
    degraded_components: set[str],
) -> None:
    if not input.has_message_content_intent:
        errors.append("message content intent is required")
        degraded_components.add("preflight")

    if not input.can_write_log_channel:
        errors.append("log channel write access is required")
        degraded_components.add("evidence_logging")

    if not input.sqlite_writable:
        errors.append("sqlite persistence must be writable")
        degraded_components.add("persistence")

    if input.ocr_enabled and not input.ocr_ready:
        errors.append("ocr engine is not ready")
        degraded_components.add("ocr")

    if not input.qr_ready:
        errors.append("qr engine is not ready")
        degraded_components.add("qr")

    if not input.fixture_manifest_readable:
        errors.append("fixture manifest must be readable")
        degraded_components.add("preflight")


def _check_production_permissions(
    input: PreflightInput,
    errors: list[str],
    degraded_components: set[str],
) -> None:
    if not input.can_ban_members:
        errors.append("ban members permission is required for production mode")
        degraded_components.add("preflight")
    if not input.can_manage_messages:
        errors.append("manage messages permission is required for production mode")
        degraded_components.add("preflight")
    if not input.bot_role_above_targets:
        errors.append("bot role hierarchy must be above target members")
        degraded_components.add("preflight")


def _check_quarantine_permissions(
    input: PreflightInput,
    errors: list[str],
    degraded_components: set[str],
) -> None:
    if not input.can_manage_messages:
        errors.append("manage messages permission is required for quarantine mode")
        degraded_components.add("preflight")
    if not input.can_write_quarantine_channel:
        errors.append("quarantine channel write access is required")
        degraded_components.add("evidence_logging")


def _coerce_mode(mode: GuildMode | str) -> GuildMode:
    if isinstance(mode, GuildMode):
        return mode
    if type(mode) is not str or not mode:
        raise ValueError("mode must be a valid guild mode")
    try:
        return GuildMode(mode)
    except ValueError:
        raise ValueError(f"mode must be a valid guild mode: {mode}") from None


def _require_positive_int(name: str, value: int) -> None:
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive int")


def _require_bool(name: str, value: bool) -> None:
    if type(value) is not bool:
        raise ValueError(f"{name} must be a bool")


def _freeze_error_tuple(errors: Iterable[str]) -> tuple[str, ...]:
    frozen = tuple(errors)
    if any(type(error) is not str or not error for error in frozen):
        raise ValueError("errors must contain non-empty strings")
    return frozen


def _freeze_string_set(name: str, values: Iterable[str]) -> frozenset[str]:
    frozen = frozenset(values)
    if any(type(value) is not str or not value for value in frozen):
        raise ValueError(f"{name} must contain non-empty strings")
    return frozen
