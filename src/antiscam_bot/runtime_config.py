from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum
from typing import Any

from .config import validate_runtime_update


class MutationError(ValueError):
    pass


@dataclass(frozen=True)
class ConfigMutation:
    guild_id: int
    actor_id: int
    key: str
    value: object
    confirmed: bool


@dataclass(frozen=True)
class _SupportedKey:
    dangerous: bool
    validate: Callable[[Any, int, object], None]
    old_value: Callable[[Any, int], object]


def apply_mutation(config: Any, store: Any, mutation: ConfigMutation) -> int:
    _validate_key(mutation.key)
    _validate_positive_int("guild_id", mutation.guild_id)
    key_spec = _supported_key(mutation.key)
    _validate_positive_int("actor_id", mutation.actor_id)
    _validate_confirmed(mutation.confirmed)
    if key_spec.dangerous and mutation.confirmed is not True:
        raise MutationError("dangerous config changes require confirmation")
    key_spec.validate(config, mutation.guild_id, mutation.value)

    return store.record_runtime_config_change(
        guild_id=mutation.guild_id,
        actor_id=mutation.actor_id,
        key=mutation.key,
        default_old_value=_stringify_value(
            key_spec.old_value(config, mutation.guild_id),
        ),
        new_value=_stringify_value(mutation.value),
    )


def _validate_key(key: str) -> None:
    if not isinstance(key, str) or not key.strip():
        raise MutationError("config mutation key must be a non-empty string")


def _validate_positive_int(name: str, value: int) -> None:
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive integer")


def _validate_confirmed(confirmed: bool) -> None:
    if type(confirmed) is not bool:
        raise MutationError("confirmed must be a boolean")


def _supported_key(key: str) -> _SupportedKey:
    key_spec = SUPPORTED_KEYS.get(key)
    if key_spec is None:
        raise MutationError(f"unsupported runtime config key: {key}")
    return key_spec


def _validate_mode(config: Any, guild_id: int, value: object) -> None:
    if type(value) is not str:
        raise MutationError("mode must be a string")
    result = validate_runtime_update(config, guild_id, "mode", value)
    if not result.ok:
        raise MutationError(result.error)


def _validate_high_score(config: Any, guild_id: int, value: object) -> None:
    if type(value) is not int:
        raise MutationError("high_score must be an integer")
    if value < 80:
        raise MutationError("minimum high_score is 80")
    if value > 100:
        raise MutationError("maximum high_score is 100")
    if value < config.thresholds.medium_score:
        raise MutationError("high_score must be greater than or equal to medium_score")


def _validate_channel_id(name: str, value: object) -> None:
    if type(value) is not int:
        raise MutationError(f"{name} must be an integer")
    if value <= 0:
        raise MutationError(f"{name} must be a positive integer")


def _validate_mod_log_channel_id(config: Any, guild_id: int, value: object) -> None:
    _validate_channel_id("mod_log_channel_id", value)


def _validate_quarantine_channel_id(config: Any, guild_id: int, value: object) -> None:
    _validate_channel_id("quarantine_channel_id", value)


def _current_mode(config: Any, guild_id: int) -> object:
    return config.for_guild(guild_id).mode.value


def _current_high_score(config: Any, guild_id: int) -> object:
    return config.thresholds.high_score


def _current_mod_log_channel_id(config: Any, guild_id: int) -> object:
    return config.mod_log_channel_id


def _current_quarantine_channel_id(config: Any, guild_id: int) -> object:
    return config.quarantine_channel_id


SUPPORTED_KEYS = {
    "mode": _SupportedKey(
        dangerous=True,
        validate=_validate_mode,
        old_value=_current_mode,
    ),
    "thresholds.high_score": _SupportedKey(
        dangerous=True,
        validate=_validate_high_score,
        old_value=_current_high_score,
    ),
    "channels.mod_log_channel_id": _SupportedKey(
        dangerous=True,
        validate=_validate_mod_log_channel_id,
        old_value=_current_mod_log_channel_id,
    ),
    "channels.quarantine_channel_id": _SupportedKey(
        dangerous=True,
        validate=_validate_quarantine_channel_id,
        old_value=_current_quarantine_channel_id,
    ),
}


def _stringify_value(value: object) -> str:
    if isinstance(value, Enum):
        return str(value.value)
    return str(value)
