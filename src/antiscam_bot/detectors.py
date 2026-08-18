from __future__ import annotations

from collections import defaultdict, deque
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from enum import Enum
import re
from typing import Any
from urllib.parse import urlparse

from antiscam_bot.ocr import normalize_ocr_text


class ContentSignal(str, Enum):
    EXACT_FIXTURE_MATCH = "exact_fixture_match"
    ORB_VERIFIED_NEAR_FIXTURE = "orb_verified_near_fixture"
    OCR_BRAND_IMPERSONATION = "ocr_brand_impersonation"
    OCR_CRYPTO_GIVEAWAY = "ocr_crypto_giveaway"
    OCR_URGENCY_FEE_PROMO = "ocr_urgency_fee_promo"
    QR_SUSPICIOUS_DOMAIN = "qr_suspicious_domain"
    VISIBLE_SUSPICIOUS_URL = "visible_suspicious_url"
    METADATA_BURST = "metadata_burst"
    METADATA_ACCOUNT = "metadata_account"
    METADATA_MESSAGE = "metadata_message"
    METADATA_ATTACHMENT = "metadata_attachment"


_METADATA_ONLY_SIGNALS = frozenset(
    {
        ContentSignal.METADATA_BURST,
        ContentSignal.METADATA_ACCOUNT,
        ContentSignal.METADATA_MESSAGE,
        ContentSignal.METADATA_ATTACHMENT,
    }
)


@dataclass(frozen=True)
class DetectorResult:
    score: int
    reasons: frozenset[str]
    content_signals: frozenset[ContentSignal]
    detector_names: frozenset[str]

    def __post_init__(self) -> None:
        _freeze_fields(self, ("reasons", "detector_names"))
        object.__setattr__(
            self,
            "content_signals",
            _freeze_content_signals(self.content_signals),
        )
        _validate_score(self.score)


@dataclass(frozen=True)
class BurstResult:
    matched: bool
    score: int
    reasons: frozenset[str]
    content_signals: frozenset[ContentSignal]
    detector_names: frozenset[str]
    channel_ids: frozenset[int]
    metadata_reasons: frozenset[str]

    def __post_init__(self) -> None:
        _freeze_fields(
            self,
            (
                "reasons",
                "detector_names",
                "channel_ids",
                "metadata_reasons",
            ),
        )
        object.__setattr__(
            self,
            "content_signals",
            _freeze_content_signals(self.content_signals),
        )
        _validate_score(self.score)


@dataclass(frozen=True)
class FixtureHash:
    sha256: str
    phash: str


@dataclass(frozen=True)
class FixtureCandidate:
    sha256: str
    phash: str
    orb_verified_match: bool = False


@dataclass(frozen=True)
class _BurstEvent:
    channel_id: int
    phash: str
    now: float


@dataclass(frozen=True)
class _MessageBurstEvent:
    channel_id: int
    now: float


DEFAULT_SUSPICIOUS_DOMAINS = frozenset(
    {
        "musk-gives.example",
        "tesla-btc.example",
        "mrbeast-giveaway.example",
        "crypto-giveaway.example",
    }
)

_BRAND_PATTERNS = (
    re.compile(r"\belon musk\b"),
    re.compile(r"\bmr beast\b"),
    re.compile(r"\bmrbeast\b"),
    re.compile(r"\btesla\b"),
)

_CRYPTO_TERMS = frozenset(
    {
        "btc",
        "bitcoin",
        "eth",
        "ethereum",
        "doge",
        "dogecoin",
        "usdt",
        "tether",
        "crypto",
        "cryptocurrency",
    }
)

_GIVEAWAY_TERMS = frozenset(
    {
        "giveaway",
        "airdrop",
        "bonus",
        "reward",
        "claim",
        "free",
        "double",
        "doubled",
        "2x",
        "multiply",
    }
)

_URGENCY_FEE_PROMO_PHRASES = (
    "promo code",
    "activation fee",
    "gas fee",
    "network fee",
    "processing fee",
    "claim now",
    "act now",
    "limited time",
    "last chance",
    "before it expires",
    "expires",
    "hurry",
    "urgent",
)

_VISIBLE_URL_RE = re.compile(r"\b(?:https?://|www\.)[^\s<>()\"']+", re.IGNORECASE)
_BARE_DOMAIN_RE = re.compile(
    r"(?<![@\w.-])"
    r"(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+[a-z]{2,}"
    r"(?:/[^\s<>()\"']*)?",
    re.IGNORECASE,
)
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_MESSAGE_BURST_REASON = "burst_same_content_link_or_attachment_three_channels"


def detect_ocr_terms(text: str) -> DetectorResult:
    normalized = normalize_ocr_text(text)
    reasons: set[str] = set()
    signals: set[ContentSignal] = set()
    score = 0

    if _contains_brand_impersonation(normalized):
        reasons.add("brand_impersonation")
        signals.add(ContentSignal.OCR_BRAND_IMPERSONATION)
        score += 25

    if _contains_crypto_giveaway(normalized):
        reasons.add("crypto_giveaway")
        signals.add(ContentSignal.OCR_CRYPTO_GIVEAWAY)
        score += 35

    if _contains_urgency_fee_promo(normalized):
        reasons.add("urgency_fee_promo")
        signals.add(ContentSignal.OCR_URGENCY_FEE_PROMO)
        score += 20

    return _result(
        score=score,
        reasons=reasons,
        content_signals=signals,
        detector_name="ocr_terms",
    )


def detect_qr_domains(
    domains: Iterable[str],
    suspicious_domains: Iterable[str] | None = None,
) -> DetectorResult:
    suspicious = _normalized_suspicious_domains(suspicious_domains)
    matched = any(_is_suspicious_domain(domain, suspicious) for domain in domains)

    return _result(
        score=35 if matched else 0,
        reasons={"qr_suspicious_domain"} if matched else set(),
        content_signals={ContentSignal.QR_SUSPICIOUS_DOMAIN} if matched else set(),
        detector_name="qr_domains",
    )


def detect_visible_urls(
    texts: str | Iterable[str],
    suspicious_domains: Iterable[str] | None = None,
) -> DetectorResult:
    suspicious = _normalized_suspicious_domains(suspicious_domains)
    domains = (_domain_from_payload(url) for url in _iter_visible_urls(texts))
    matched = any(
        domain is not None and _is_suspicious_domain(domain, suspicious)
        for domain in domains
    )

    return _result(
        score=30 if matched else 0,
        reasons={"visible_suspicious_url"} if matched else set(),
        content_signals={ContentSignal.VISIBLE_SUSPICIOUS_URL} if matched else set(),
        detector_name="visible_urls",
    )


def detect_fixture_similarity(
    sha256: str,
    phash: str,
    fixture_hashes: Iterable[FixtureHash | FixtureCandidate | Mapping[str, str] | Any],
    max_hash_distance: int = 0,
) -> DetectorResult:
    if max_hash_distance < 0:
        raise ValueError("max_hash_distance must be non-negative")

    normalized_sha256 = sha256.casefold().strip()
    normalized_phash = _normalize_hash(phash)
    saw_orb_verified_near_match = False

    for fixture in fixture_hashes:
        fixture_sha256 = _fixture_value(fixture, "sha256")
        if (
            _is_valid_sha256(normalized_sha256)
            and fixture_sha256 is not None
            and _is_valid_sha256(fixture_sha256)
            and fixture_sha256.casefold().strip() == normalized_sha256
        ):
            return _result(
                score=100,
                reasons={"exact_fixture_match"},
                content_signals={ContentSignal.EXACT_FIXTURE_MATCH},
                detector_name="fixture_similarity",
            )

        fixture_phash = _fixture_value(fixture, "phash")
        if fixture_phash is not None and _hashes_within_distance(
            normalized_phash,
            fixture_phash,
            max_hash_distance,
        ):
            saw_orb_verified_near_match = (
                saw_orb_verified_near_match
                or _fixture_bool(fixture, "orb_verified_match")
            )

    if saw_orb_verified_near_match:
        return _result(
            score=90,
            reasons={"near_fixture_phash"},
            content_signals={ContentSignal.ORB_VERIFIED_NEAR_FIXTURE},
            detector_name="fixture_similarity",
        )

    return _result(
        score=0,
        reasons=set(),
        content_signals=set(),
        detector_name="fixture_similarity",
    )


class BurstTracker:
    def __init__(
        self,
        *,
        window_seconds: int = 30,
        channel_count: int = 3,
        max_hash_distance: int = 0,
    ) -> None:
        if window_seconds <= 0:
            raise ValueError("window_seconds must be positive")
        if channel_count <= 0:
            raise ValueError("channel_count must be positive")
        if max_hash_distance < 0:
            raise ValueError("max_hash_distance must be non-negative")

        self.window_seconds = window_seconds
        self.channel_count = channel_count
        self.max_hash_distance = max_hash_distance
        self._events_by_scope: dict[tuple[int, int], deque[_BurstEvent]] = defaultdict(deque)

    def record(
        self,
        *,
        guild_id: int,
        user_id: int,
        channel_id: int,
        phash: str,
        now: float,
    ) -> BurstResult:
        _require_positive_int("guild_id", guild_id)
        _require_positive_int("user_id", user_id)
        _require_positive_int("channel_id", channel_id)

        cutoff = now - self.window_seconds
        self._prune_stale_scopes(cutoff)

        events = self._events_by_scope[(guild_id, user_id)]
        current = _BurstEvent(channel_id=channel_id, phash=phash, now=now)
        events.append(current)

        channel_ids = frozenset(
            event.channel_id
            for event in events
            if _hashes_within_distance(phash, event.phash, self.max_hash_distance)
        )
        matched = len(channel_ids) >= self.channel_count
        reasons = frozenset({"burst_same_image_three_channels"} if matched else set())

        return BurstResult(
            matched=matched,
            score=20 if matched else 0,
            reasons=reasons,
            content_signals=frozenset(),
            detector_names=frozenset({"burst_tracker"} if matched else set()),
            channel_ids=channel_ids,
            metadata_reasons=reasons,
        )

    @staticmethod
    def _prune_old_events(events: deque[_BurstEvent], cutoff: float) -> None:
        while events and events[0].now < cutoff:
            events.popleft()

    def _prune_stale_scopes(self, cutoff: float) -> None:
        stale_scopes: list[tuple[int, int]] = []
        for scope, events in self._events_by_scope.items():
            self._prune_old_events(events, cutoff)
            if not events:
                stale_scopes.append(scope)

        for scope in stale_scopes:
            del self._events_by_scope[scope]


class MessageBurstTracker:
    def __init__(
        self,
        *,
        window_seconds: int = 30,
        channel_count: int = 3,
    ) -> None:
        if window_seconds <= 0:
            raise ValueError("window_seconds must be positive")
        if channel_count <= 0:
            raise ValueError("channel_count must be positive")

        self.window_seconds = window_seconds
        self.channel_count = channel_count
        self._events_by_scope: dict[
            tuple[int, int, str],
            deque[_MessageBurstEvent],
        ] = defaultdict(deque)
        self._last_global_prune_at: float | None = None

    def record(
        self,
        *,
        guild_id: int,
        user_id: int,
        channel_id: int,
        content: str,
        has_attachment: bool,
        now: float,
    ) -> BurstResult:
        _require_positive_int("guild_id", guild_id)
        _require_positive_int("user_id", user_id)
        _require_positive_int("channel_id", channel_id)
        if type(has_attachment) is not bool:
            raise ValueError("has_attachment must be a bool")

        cutoff = now - self.window_seconds
        self._maybe_prune_stale_scopes(cutoff, now)

        normalized_content = normalize_message_content(content)
        has_link = has_visible_link(content)
        if not normalized_content or not (has_link or has_attachment):
            return self._result(matched=False, channel_ids=frozenset())

        events = self._events_by_scope[(guild_id, user_id, normalized_content)]
        self._prune_old_events(events, cutoff)
        events.append(_MessageBurstEvent(channel_id=channel_id, now=now))

        channel_ids = frozenset(event.channel_id for event in events)
        matched = len(channel_ids) >= self.channel_count
        return self._result(matched=matched, channel_ids=channel_ids)

    def _maybe_prune_stale_scopes(self, cutoff: float, now: float) -> None:
        if (
            self._last_global_prune_at is not None
            and now - self._last_global_prune_at < 1.0
        ):
            return
        self._last_global_prune_at = now
        self._prune_stale_scopes(cutoff)

    @staticmethod
    def _prune_old_events(events: deque[_MessageBurstEvent], cutoff: float) -> None:
        while events and events[0].now < cutoff:
            events.popleft()

    def _prune_stale_scopes(self, cutoff: float) -> None:
        stale_scopes: list[tuple[int, int, str]] = []
        for scope, events in self._events_by_scope.items():
            self._prune_old_events(events, cutoff)
            if not events:
                stale_scopes.append(scope)

        for scope in stale_scopes:
            del self._events_by_scope[scope]

    @staticmethod
    def _result(*, matched: bool, channel_ids: frozenset[int]) -> BurstResult:
        reasons = frozenset({_MESSAGE_BURST_REASON} if matched else set())
        return BurstResult(
            matched=matched,
            score=55 if matched else 0,
            reasons=reasons,
            content_signals=frozenset(),
            detector_names=frozenset({"message_burst_tracker"} if matched else set()),
            channel_ids=channel_ids,
            metadata_reasons=reasons,
        )


def normalize_message_content(content: object) -> str:
    if not isinstance(content, str):
        return ""
    return normalize_ocr_text(content)


def has_visible_link(content: object) -> bool:
    if not isinstance(content, str):
        return False
    return any(_iter_visible_urls(content))


def extract_visible_urls(content: object) -> tuple[str, ...]:
    if not isinstance(content, str):
        return tuple()
    return tuple(_iter_visible_urls(content))


def _result(
    *,
    score: int,
    reasons: set[str],
    content_signals: set[ContentSignal],
    detector_name: str,
) -> DetectorResult:
    detector_names = {detector_name} if reasons else set()
    return DetectorResult(
        score=min(score, 100),
        reasons=frozenset(reasons),
        content_signals=frozenset(content_signals),
        detector_names=frozenset(detector_names),
    )


def _validate_score(score: int) -> None:
    if type(score) is not int or score < 0 or score > 100:
        raise ValueError("score must be between 0 and 100")


def _require_positive_int(name: str, value: int) -> None:
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive int")


def _freeze_fields(instance: object, field_names: tuple[str, ...]) -> None:
    for field_name in field_names:
        object.__setattr__(instance, field_name, frozenset(getattr(instance, field_name)))


def _freeze_content_signals(
    content_signals: Iterable[ContentSignal | str],
) -> frozenset[ContentSignal]:
    frozen = frozenset(_coerce_content_signal(signal) for signal in content_signals)
    _validate_content_signals(frozen)
    return frozen


def _coerce_content_signal(signal: ContentSignal | str) -> ContentSignal:
    if isinstance(signal, ContentSignal):
        return signal

    try:
        return ContentSignal(signal)
    except ValueError:
        raise ValueError(f"unknown content signal: {signal!r}") from None


def _validate_content_signals(content_signals: frozenset[ContentSignal]) -> None:
    metadata_signals = content_signals & _METADATA_ONLY_SIGNALS
    if metadata_signals:
        names = ", ".join(sorted(signal.value for signal in metadata_signals))
        raise ValueError(f"content_signals cannot contain metadata-only signals: {names}")


def _contains_brand_impersonation(normalized: str) -> bool:
    return any(pattern.search(normalized) for pattern in _BRAND_PATTERNS)


def _contains_crypto_giveaway(normalized: str) -> bool:
    words = set(normalized.split())
    has_crypto = bool(words & _CRYPTO_TERMS)
    has_giveaway = bool(words & _GIVEAWAY_TERMS)
    has_double_return = bool(
        re.search(r"\b(?:double|2x|multiply)\b.*\b(?:crypto|btc|bitcoin|eth)\b", normalized)
    )
    return has_crypto and (has_giveaway or has_double_return)


def _contains_urgency_fee_promo(normalized: str) -> bool:
    return any(phrase in normalized for phrase in _URGENCY_FEE_PROMO_PHRASES)


def _normalized_suspicious_domains(
    suspicious_domains: Iterable[str] | None,
) -> frozenset[str]:
    domains = DEFAULT_SUSPICIOUS_DOMAINS if suspicious_domains is None else suspicious_domains
    return frozenset(
        domain
        for domain in (_normalize_domain(item) for item in domains)
        if domain is not None
    )


def _is_suspicious_domain(domain: str, suspicious_domains: frozenset[str]) -> bool:
    normalized = _normalize_domain(domain)
    if normalized is None:
        return False

    return any(
        normalized == suspicious_domain or normalized.endswith(f".{suspicious_domain}")
        for suspicious_domain in suspicious_domains
    )


def _iter_visible_urls(texts: str | Iterable[str]) -> Iterable[str]:
    if isinstance(texts, str):
        iterable = (texts,)
    else:
        iterable = texts

    for text in iterable:
        for match in _VISIBLE_URL_RE.finditer(text):
            yield match.group(0).rstrip(".,;:!?)]}'\"")
        for match in _BARE_DOMAIN_RE.finditer(text):
            yield match.group(0).rstrip(".,;:!?)]}'\"")


def _domain_from_payload(payload: str) -> str | None:
    payload = payload.strip()
    if payload.startswith("www."):
        payload = f"https://{payload}"
    return _normalize_domain(payload)


def _normalize_domain(value: str) -> str | None:
    value = value.casefold().strip()
    if not value:
        return None

    if "://" in value:
        try:
            hostname = urlparse(value).hostname
        except ValueError:
            return None
    else:
        hostname = value.split("/", 1)[0].split(":", 1)[0]

    if hostname is None:
        return None

    domain = hostname.rstrip(".")
    return domain or None


def _fixture_value(
    fixture: FixtureHash | FixtureCandidate | Mapping[str, str] | Any,
    key: str,
) -> str | None:
    if isinstance(fixture, Mapping):
        value = fixture.get(key)
    else:
        value = getattr(fixture, key, None)

    if value is None:
        return None
    return str(value)


def _fixture_bool(
    fixture: FixtureHash | FixtureCandidate | Mapping[str, str] | Any,
    key: str,
) -> bool:
    if isinstance(fixture, Mapping):
        value = fixture.get(key, False)
    else:
        value = getattr(fixture, key, False)

    return value is True


def _is_valid_sha256(value: str) -> bool:
    return bool(_SHA256_RE.fullmatch(value.casefold().strip()))


def _hashes_within_distance(left: str, right: str, max_distance: int) -> bool:
    distance = _hex_hamming_distance(left, right)
    return distance is not None and distance <= max_distance


def _hex_hamming_distance(left: str, right: str) -> int | None:
    left = _normalize_hash(left)
    right = _normalize_hash(right)
    if not left or not right or len(left) != len(right):
        return None

    try:
        return (int(left, 16) ^ int(right, 16)).bit_count()
    except ValueError:
        return None


def _normalize_hash(value: str) -> str:
    return value.casefold().strip()
