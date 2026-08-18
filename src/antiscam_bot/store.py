from __future__ import annotations

from contextlib import closing
from datetime import UTC, datetime, timedelta
import json
from pathlib import Path
import sqlite3
from typing import Any


_SCHEMA_VERSION = 3
_LOW_MEDIUM_CONFIDENCE = ("low", "medium")
_ALLOWED_CONFIDENCES = ("low", "medium", "high")
_ALLOWED_ACTIONS = (
    "log",
    "delete",
    "ban",
    "quarantine",
    "ban_delete_log",
    "delete_log",
)
_ACTION_RETENTION_ACTIONS = tuple(
    action for action in _ALLOWED_ACTIONS if action != "log"
)
_ALLOWED_CONFIDENCE_SET = frozenset(_ALLOWED_CONFIDENCES)
_ALLOWED_ACTION_SET = frozenset(_ALLOWED_ACTIONS)


class Store:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def migrate(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as conn:
            current_version = conn.execute("PRAGMA user_version").fetchone()[0]
            if current_version > _SCHEMA_VERSION:
                message = (
                    f"database schema version {current_version} is newer "
                    f"than supported version {_SCHEMA_VERSION}"
                )
                raise RuntimeError(
                    message,
                )

            conn.execute("PRAGMA journal_mode=WAL")
            action_values = _sql_values(_ALLOWED_ACTIONS)
            confidence_values = _sql_values(_ALLOWED_CONFIDENCES)
            with conn:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS config_audit (
                        guild_id INTEGER NOT NULL CHECK (
                            typeof(guild_id) = 'integer' AND guild_id > 0
                        ),
                        version INTEGER NOT NULL CHECK (
                            typeof(version) = 'integer' AND version > 0
                        ),
                        actor_id INTEGER NOT NULL CHECK (
                            typeof(actor_id) = 'integer' AND actor_id > 0
                        ),
                        key TEXT NOT NULL,
                        old_value TEXT,
                        new_value TEXT,
                        created_at TEXT NOT NULL,
                        PRIMARY KEY (guild_id, version)
                    )
                    """
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS runtime_config_values (
                        guild_id INTEGER NOT NULL CHECK (
                            typeof(guild_id) = 'integer' AND guild_id > 0
                        ),
                        key TEXT NOT NULL CHECK (length(key) > 0),
                        value TEXT,
                        updated_at TEXT NOT NULL,
                        PRIMARY KEY (guild_id, key)
                    )
                    """
                )
                if current_version < 2:
                    conn.execute(
                        """
                        INSERT INTO runtime_config_values (
                            guild_id,
                            key,
                            value,
                            updated_at
                        )
                        SELECT
                            audit.guild_id,
                            audit.key,
                            audit.new_value,
                            audit.created_at
                        FROM config_audit AS audit
                        WHERE length(audit.key) > 0
                          AND NOT EXISTS (
                              SELECT 1
                              FROM config_audit AS newer
                              WHERE newer.guild_id = audit.guild_id
                                AND newer.key = audit.key
                                AND newer.version > audit.version
                          )
                        ON CONFLICT(guild_id, key) DO UPDATE SET
                            value = excluded.value,
                            updated_at = excluded.updated_at
                        """
                    )
                conn.execute(
                    f"""
                    CREATE TABLE IF NOT EXISTS evidence (
                        evidence_id TEXT NOT NULL PRIMARY KEY
                            CHECK (length(evidence_id) > 0),
                        guild_id INTEGER NOT NULL CHECK (
                            typeof(guild_id) = 'integer' AND guild_id > 0
                        ),
                        message_id INTEGER CHECK (
                            message_id IS NULL OR (
                                typeof(message_id) = 'integer' AND message_id > 0
                            )
                        ),
                        channel_id INTEGER CHECK (
                            channel_id IS NULL OR (
                                typeof(channel_id) = 'integer' AND channel_id > 0
                            )
                        ),
                        user_id INTEGER CHECK (
                            user_id IS NULL OR (
                                typeof(user_id) = 'integer' AND user_id > 0
                            )
                        ),
                        action TEXT NOT NULL CHECK (action IN ({action_values})),
                        confidence TEXT NOT NULL CHECK (confidence IN ({confidence_values})),
                        score INTEGER CHECK (
                            score IS NULL OR (
                                typeof(score) = 'integer' AND score BETWEEN 0 AND 100
                            )
                        ),
                        reason TEXT,
                        sha256 TEXT,
                        ocr_snippet TEXT,
                        extracted_urls TEXT,
                        action_errors TEXT,
                        created_at TEXT NOT NULL
                    )
                    """
                )
                _ensure_column(conn, "evidence", "sha256", "TEXT")
                _ensure_column(conn, "evidence", "ocr_snippet", "TEXT")
                _ensure_column(conn, "evidence", "extracted_urls", "TEXT")
                _ensure_column(conn, "evidence", "action_errors", "TEXT")
                conn.execute(
                    """
                    CREATE INDEX IF NOT EXISTS idx_config_audit_guild
                    ON config_audit (guild_id)
                    """
                )
                conn.execute(
                    """
                    CREATE INDEX IF NOT EXISTS idx_runtime_config_values_guild
                    ON runtime_config_values (guild_id)
                    """
                )
                conn.execute(
                    """
                    CREATE INDEX IF NOT EXISTS idx_evidence_guild
                    ON evidence (guild_id)
                    """
                )
                conn.execute(
                    """
                    CREATE INDEX IF NOT EXISTS idx_evidence_retention
                    ON evidence (created_at, confidence, action)
                    """
                )
                conn.execute(f"PRAGMA user_version={_SCHEMA_VERSION}")

    def record_config_change(
        self,
        guild_id: int,
        actor_id: int,
        key: str,
        old_value: str | None,
        new_value: str | None,
        created_at: datetime | None = None,
    ) -> int:
        _validate_positive_int("guild_id", guild_id)
        _validate_positive_int("actor_id", actor_id)
        created_at = created_at or datetime.now(UTC)
        with closing(self._connect()) as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                version = conn.execute(
                    "SELECT COALESCE(MAX(version), 0) + 1 FROM config_audit WHERE guild_id = ?",
                    (guild_id,),
                ).fetchone()[0]
                conn.execute(
                    """
                    INSERT INTO config_audit (
                        guild_id,
                        version,
                        actor_id,
                        key,
                        old_value,
                        new_value,
                        created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        guild_id,
                        version,
                        actor_id,
                        key,
                        old_value,
                        new_value,
                        _encode_datetime(created_at),
                    ),
                )
                conn.commit()
                return int(version)
            except Exception:
                conn.rollback()
                raise

    def latest_config_version(self, guild_id: int) -> int:
        _validate_positive_int("guild_id", guild_id)
        with closing(self._connect()) as conn:
            version = conn.execute(
                "SELECT COALESCE(MAX(version), 0) FROM config_audit WHERE guild_id = ?",
                (guild_id,),
            ).fetchone()[0]
        return int(version)

    def get_runtime_config_values(self, guild_id: int) -> dict[str, str | None]:
        _validate_positive_int("guild_id", guild_id)
        with closing(self._connect()) as conn:
            rows = conn.execute(
                """
                SELECT key, value
                FROM runtime_config_values
                WHERE guild_id = ?
                ORDER BY key
                """,
                (guild_id,),
            ).fetchall()
        return {row["key"]: row["value"] for row in rows}

    def record_runtime_config_change(
        self,
        guild_id: int,
        actor_id: int,
        key: str,
        default_old_value: str | None,
        new_value: str | None,
        created_at: datetime | None = None,
    ) -> int:
        _validate_positive_int("guild_id", guild_id)
        _validate_positive_int("actor_id", actor_id)
        _validate_config_key(key)
        created_at = created_at or datetime.now(UTC)
        encoded_created_at = _encode_datetime(created_at)
        with closing(self._connect()) as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                row = conn.execute(
                    """
                    SELECT value
                    FROM runtime_config_values
                    WHERE guild_id = ? AND key = ?
                    """,
                    (guild_id, key),
                ).fetchone()
                old_value = row["value"] if row is not None else default_old_value
                version = conn.execute(
                    "SELECT COALESCE(MAX(version), 0) + 1 FROM config_audit WHERE guild_id = ?",
                    (guild_id,),
                ).fetchone()[0]
                conn.execute(
                    """
                    INSERT INTO config_audit (
                        guild_id,
                        version,
                        actor_id,
                        key,
                        old_value,
                        new_value,
                        created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        guild_id,
                        version,
                        actor_id,
                        key,
                        old_value,
                        new_value,
                        encoded_created_at,
                    ),
                )
                conn.execute(
                    """
                    INSERT INTO runtime_config_values (
                        guild_id,
                        key,
                        value,
                        updated_at
                    ) VALUES (?, ?, ?, ?)
                    ON CONFLICT(guild_id, key) DO UPDATE SET
                        value = excluded.value,
                        updated_at = excluded.updated_at
                    """,
                    (guild_id, key, new_value, encoded_created_at),
                )
                conn.commit()
                return int(version)
            except Exception:
                conn.rollback()
                raise

    def get_config_audit(self, guild_id: int, version: int) -> dict[str, Any] | None:
        _validate_positive_int("guild_id", guild_id)
        _validate_positive_int("version", version)
        with closing(self._connect()) as conn:
            row = conn.execute(
                """
                SELECT guild_id, version, actor_id, key, old_value, new_value, created_at
                FROM config_audit
                WHERE guild_id = ? AND version = ?
                """,
                (guild_id, version),
            ).fetchone()
        if row is None:
            return None
        return {
            "guild_id": row["guild_id"],
            "version": row["version"],
            "actor_id": row["actor_id"],
            "key": row["key"],
            "old_value": row["old_value"],
            "new_value": row["new_value"],
            "created_at": _decode_datetime(row["created_at"]),
        }

    def record_evidence(
        self,
        evidence_id: str,
        guild_id: int,
        action: str,
        confidence: str,
        created_at: datetime | None = None,
        message_id: int | None = None,
        channel_id: int | None = None,
        user_id: int | None = None,
        score: int | None = None,
        reason: str | None = None,
        sha256: str | None = None,
        ocr_snippet: str | None = None,
        extracted_urls: Any = None,
        action_errors: Any = None,
    ) -> None:
        _validate_evidence(
            evidence_id,
            guild_id,
            action,
            confidence,
            score,
            message_id,
            channel_id,
            user_id,
        )
        created_at = created_at or datetime.now(UTC)
        encoded_extracted_urls = _encode_json_tuple(extracted_urls)
        encoded_action_errors = _encode_json_tuple(action_errors)
        with closing(self._connect()) as conn:
            with conn:
                conn.execute(
                    """
                    INSERT INTO evidence (
                        evidence_id,
                        guild_id,
                        message_id,
                        channel_id,
                        user_id,
                        action,
                        confidence,
                        score,
                        reason,
                        sha256,
                        ocr_snippet,
                        extracted_urls,
                        action_errors,
                        created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        evidence_id,
                        guild_id,
                        message_id,
                        channel_id,
                        user_id,
                        action,
                        confidence,
                        score,
                        reason,
                        sha256,
                        ocr_snippet,
                        encoded_extracted_urls,
                        encoded_action_errors,
                        _encode_datetime(created_at),
                    ),
                )

    def record_evidence_action_errors(
        self,
        evidence_id: str,
        action_errors: Any,
        reason: str | None,
    ) -> None:
        _validate_evidence_id(evidence_id)
        encoded_action_errors = _encode_json_tuple(action_errors)
        with closing(self._connect()) as conn:
            with conn:
                conn.execute(
                    """
                    UPDATE evidence
                    SET action_errors = ?, reason = ?
                    WHERE evidence_id = ?
                    """,
                    (encoded_action_errors, reason, evidence_id),
                )

    def get_evidence(self, evidence_id: str) -> dict[str, Any] | None:
        _validate_evidence_id(evidence_id)
        with closing(self._connect()) as conn:
            row = conn.execute(
                """
                SELECT
                    evidence_id,
                    guild_id,
                    message_id,
                    channel_id,
                    user_id,
                    action,
                    confidence,
                    score,
                    reason,
                    sha256,
                    ocr_snippet,
                    extracted_urls,
                    action_errors,
                    created_at
                FROM evidence
                WHERE evidence_id = ?
                """,
                (evidence_id,),
            ).fetchone()
        if row is None:
            return None
        return {
            "evidence_id": row["evidence_id"],
            "guild_id": row["guild_id"],
            "message_id": row["message_id"],
            "channel_id": row["channel_id"],
            "user_id": row["user_id"],
            "action": row["action"],
            "confidence": row["confidence"],
            "score": row["score"],
            "reason": row["reason"],
            "sha256": row["sha256"],
            "ocr_snippet": row["ocr_snippet"],
            "extracted_urls": _decode_json_tuple(row["extracted_urls"]),
            "action_errors": _decode_json_tuple(row["action_errors"]),
            "created_at": _decode_datetime(row["created_at"]),
        }

    def prune(self, low_medium_days: int, action_days: int) -> int:
        _validate_retention_days("low_medium_days", low_medium_days)
        _validate_retention_days("action_days", action_days)
        now = datetime.now(UTC)
        low_medium_cutoff = _encode_datetime(now - timedelta(days=low_medium_days))
        action_cutoff = _encode_datetime(now - timedelta(days=action_days))
        action_placeholders = ", ".join("?" for _ in _ACTION_RETENTION_ACTIONS)
        with closing(self._connect()) as conn:
            with conn:
                cursor = conn.execute(
                    f"""
                    DELETE FROM evidence
                    WHERE (action = ? AND confidence IN (?, ?) AND created_at < ?)
                       OR (action IN ({action_placeholders}) AND created_at < ?)
                    """,
                    (
                        "log",
                        *_LOW_MEDIUM_CONFIDENCE,
                        low_medium_cutoff,
                        *_ACTION_RETENTION_ACTIONS,
                        action_cutoff,
                    ),
                )
        return cursor.rowcount

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout=5000")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.execute("PRAGMA foreign_keys=ON")
        return conn


def _sql_values(values: tuple[str, ...]) -> str:
    return ", ".join(f"'{value}'" for value in values)


def _ensure_column(conn: sqlite3.Connection, table: str, column: str, definition: str) -> None:
    columns = {
        row["name"]
        for row in conn.execute(f"PRAGMA table_info({table})").fetchall()
    }
    if column not in columns:
        conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {definition}")


def _validate_evidence(
    evidence_id: str,
    guild_id: int,
    action: str,
    confidence: str,
    score: int | None,
    message_id: int | None,
    channel_id: int | None,
    user_id: int | None,
) -> None:
    _validate_evidence_id(evidence_id)
    _validate_positive_int("guild_id", guild_id)
    _validate_optional_positive_int("message_id", message_id)
    _validate_optional_positive_int("channel_id", channel_id)
    _validate_optional_positive_int("user_id", user_id)
    if action not in _ALLOWED_ACTION_SET:
        raise ValueError(f"invalid evidence action: {action}")
    if confidence not in _ALLOWED_CONFIDENCE_SET:
        raise ValueError(f"invalid evidence confidence: {confidence}")
    if score is not None and (type(score) is not int or not 0 <= score <= 100):
        raise ValueError("evidence score must be an integer between 0 and 100")


def _validate_evidence_id(evidence_id: str) -> None:
    if not isinstance(evidence_id, str) or len(evidence_id) == 0:
        raise ValueError("evidence_id must be a non-empty string")


def _validate_config_key(key: str) -> None:
    if not isinstance(key, str) or len(key) == 0:
        raise ValueError("key must be a non-empty string")


def _validate_positive_int(name: str, value: int) -> None:
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive integer")


def _validate_optional_positive_int(name: str, value: int | None) -> None:
    if value is not None:
        _validate_positive_int(name, value)


def _validate_retention_days(name: str, value: int) -> None:
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} retention must be a non-negative integer")


def _encode_datetime(value: datetime) -> str:
    if value.tzinfo is None:
        value = value.replace(tzinfo=UTC)
    return value.astimezone(UTC).isoformat()


def _encode_json_tuple(value: Any) -> str | None:
    if value is None:
        return None
    return json.dumps(list(value), sort_keys=True)


def _decode_json_tuple(value: str | None) -> tuple[Any, ...]:
    if not value:
        return tuple()
    decoded = json.loads(value)
    if not isinstance(decoded, list):
        return tuple()
    return tuple(decoded)


def _decode_datetime(value: str) -> datetime:
    decoded = datetime.fromisoformat(value)
    if decoded.tzinfo is None:
        return decoded.replace(tzinfo=UTC)
    return decoded.astimezone(UTC)
