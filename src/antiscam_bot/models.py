from dataclasses import dataclass, field
from enum import Enum


def _require_positive(name: str, value: int) -> None:
    if value <= 0:
        raise ValueError(f"{name} must be positive")


def _require_non_negative(name: str, value: int) -> None:
    if value < 0:
        raise ValueError(f"{name} must be non-negative")


def _require_score(name: str, value: int) -> None:
    if value < 0 or value > 100:
        raise ValueError(f"{name} must be between 0 and 100")


class GuildMode(str, Enum):
    LOG_ONLY = "log_only"
    QUARANTINE = "quarantine"
    PRODUCTION = "production"


@dataclass(frozen=True)
class Thresholds:
    medium_score: int
    high_score: int
    max_phash_distance: int
    max_orb_distance: int

    def __post_init__(self) -> None:
        _require_score("medium_score", self.medium_score)
        _require_score("high_score", self.high_score)
        _require_non_negative("max_phash_distance", self.max_phash_distance)
        _require_non_negative("max_orb_distance", self.max_orb_distance)
        if self.medium_score > self.high_score:
            raise ValueError("medium_score must be less than or equal to high_score")


@dataclass(frozen=True)
class BurstConfig:
    enabled: bool
    channel_count: int
    window_seconds: int
    max_hash_distance: int

    def __post_init__(self) -> None:
        _require_positive("channel_count", self.channel_count)
        _require_positive("window_seconds", self.window_seconds)
        _require_non_negative("max_hash_distance", self.max_hash_distance)


@dataclass(frozen=True)
class OcrConfig:
    enabled: bool

    def __post_init__(self) -> None:
        if type(self.enabled) is not bool:
            raise ValueError("enabled must be a bool")


@dataclass(frozen=True)
class QueueConfig:
    max_size: int
    max_global_workers: int
    max_per_guild_workers: int
    image_timeout_seconds: int
    ocr_timeout_seconds: int

    def __post_init__(self) -> None:
        _require_positive("max_size", self.max_size)
        _require_positive("max_global_workers", self.max_global_workers)
        _require_positive("max_per_guild_workers", self.max_per_guild_workers)
        _require_positive("image_timeout_seconds", self.image_timeout_seconds)
        _require_positive("ocr_timeout_seconds", self.ocr_timeout_seconds)


@dataclass(frozen=True)
class LimitsConfig:
    max_image_bytes: int
    max_image_pixels: int

    def __post_init__(self) -> None:
        _require_positive("max_image_bytes", self.max_image_bytes)
        _require_positive("max_image_pixels", self.max_image_pixels)


@dataclass(frozen=True)
class GuildConfig:
    guild_id: int
    mode: GuildMode
    mod_log_channel_id: int
    quarantine_channel_id: int
    thresholds: Thresholds
    ocr: OcrConfig
    burst: BurstConfig
    queue: QueueConfig
    limits: LimitsConfig
    production_allowed: bool = False
    quarantine_allowed: bool = False
    trusted_role_ids: frozenset[int] = field(default_factory=frozenset)
    ignored_channel_ids: frozenset[int] = field(default_factory=frozenset)
