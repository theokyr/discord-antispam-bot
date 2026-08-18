import sqlite3
from contextlib import closing
from datetime import UTC, datetime, timedelta

import pytest

from antiscam_bot.store import Store


def test_store_migrates_and_records_config_audit(tmp_path):
    db_path = tmp_path / "bot.sqlite"
    store = Store(db_path)
    store.migrate()

    with sqlite3.connect(db_path) as conn:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == 3
        assert conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
    with closing(store._connect()) as conn:
        assert conn.execute("PRAGMA synchronous").fetchone()[0] == 1

    version = store.record_config_change(
        guild_id=1,
        actor_id=2,
        key="mode",
        old_value="log_only",
        new_value="quarantine",
    )

    assert version == 1
    assert store.latest_config_version(guild_id=1) == 1
    audit = store.get_config_audit(guild_id=1, version=1)
    assert audit is not None
    assert audit["created_at"].tzinfo == UTC
    audit_fields = ("guild_id", "version", "actor_id", "key", "old_value", "new_value")
    assert {key: audit[key] for key in audit_fields} == {
        "guild_id": 1,
        "version": 1,
        "actor_id": 2,
        "key": "mode",
        "old_value": "log_only",
        "new_value": "quarantine",
    }


def test_config_versions_increment_per_guild(tmp_path):
    store = Store(tmp_path / "bot.sqlite")
    store.migrate()

    assert (
        store.record_config_change(
            guild_id=1,
            actor_id=2,
            key="mode",
            old_value="log_only",
            new_value="quarantine",
        )
        == 1
    )
    assert (
        store.record_config_change(
            guild_id=1,
            actor_id=2,
            key="mode",
            old_value="quarantine",
            new_value="production",
        )
        == 2
    )
    assert (
        store.record_config_change(
            guild_id=2,
            actor_id=3,
            key="mode",
            old_value="log_only",
            new_value="quarantine",
        )
        == 1
    )

    assert store.latest_config_version(guild_id=1) == 2
    assert store.latest_config_version(guild_id=2) == 1


def test_runtime_config_change_tracks_current_value_per_guild_and_key(tmp_path):
    store = Store(tmp_path / "bot.sqlite")
    store.migrate()

    first_version = store.record_runtime_config_change(
        guild_id=1,
        actor_id=2,
        key="channels.mod_log_channel_id",
        default_old_value="0",
        new_value="123",
    )
    second_version = store.record_runtime_config_change(
        guild_id=1,
        actor_id=2,
        key="channels.mod_log_channel_id",
        default_old_value="0",
        new_value="456",
    )
    other_key_version = store.record_runtime_config_change(
        guild_id=1,
        actor_id=2,
        key="thresholds.high_score",
        default_old_value="85",
        new_value="90",
    )
    other_guild_version = store.record_runtime_config_change(
        guild_id=2,
        actor_id=3,
        key="channels.mod_log_channel_id",
        default_old_value="0",
        new_value="789",
    )

    assert first_version == 1
    assert second_version == 2
    assert other_key_version == 3
    assert other_guild_version == 1
    assert store.get_config_audit(guild_id=1, version=1)["old_value"] == "0"
    assert store.get_config_audit(guild_id=1, version=2)["old_value"] == "123"
    assert store.get_config_audit(guild_id=1, version=3)["old_value"] == "85"
    assert store.get_config_audit(guild_id=2, version=1)["old_value"] == "0"
    assert store.get_runtime_config_values(1) == {
        "channels.mod_log_channel_id": "456",
        "thresholds.high_score": "90",
    }


def test_migration_backfills_runtime_config_values_from_latest_audit(tmp_path):
    db_path = tmp_path / "bot.sqlite"
    first_audit_at = datetime(2026, 1, 1, 12, 0, tzinfo=UTC).isoformat()
    latest_audit_at = datetime(2026, 1, 2, 12, 0, tzinfo=UTC).isoformat()
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE config_audit (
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
        conn.executemany(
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
            [
                (1, 1, 2, "channels.mod_log_channel_id", "0", "123", first_audit_at),
                (1, 2, 2, "thresholds.high_score", "85", "90", first_audit_at),
                (1, 3, 2, "channels.mod_log_channel_id", "123", "456", latest_audit_at),
                (2, 1, 3, "channels.mod_log_channel_id", "0", "789", first_audit_at),
            ],
        )
        conn.execute("PRAGMA user_version=1")
        assert (
            conn.execute(
                """
                SELECT name
                FROM sqlite_master
                WHERE type = 'table' AND name = 'runtime_config_values'
                """
            ).fetchone()
            is None
        )

    store = Store(db_path)
    store.migrate()

    with sqlite3.connect(db_path) as conn:
        row = conn.execute(
            """
            SELECT value, updated_at
            FROM runtime_config_values
            WHERE guild_id = ? AND key = ?
            """,
            (1, "channels.mod_log_channel_id"),
        ).fetchone()
    assert row == ("456", latest_audit_at)

    store.migrate()
    with sqlite3.connect(db_path) as conn:
        rows = conn.execute(
            """
            SELECT guild_id, key, value, updated_at
            FROM runtime_config_values
            ORDER BY guild_id, key
            """
        ).fetchall()
    assert rows == [
        (1, "channels.mod_log_channel_id", "456", latest_audit_at),
        (1, "thresholds.high_score", "90", first_audit_at),
        (2, "channels.mod_log_channel_id", "789", first_audit_at),
    ]

    version = store.record_runtime_config_change(
        guild_id=1,
        actor_id=4,
        key="channels.mod_log_channel_id",
        default_old_value="0",
        new_value="999",
    )

    assert version == 4
    assert store.get_config_audit(guild_id=1, version=4)["old_value"] == "456"


def test_public_methods_accept_positional_arguments(tmp_path):
    store = Store(tmp_path / "bot.sqlite")
    store.migrate()
    created_at = datetime.now(UTC) - timedelta(days=45)

    assert store.record_config_change(1, 2, "mode", "old", "new") == 1
    assert store.latest_config_version(1) == 1
    assert store.get_config_audit(1, 1)["new_value"] == "new"

    store.record_evidence("e1", 1, "log", "medium", created_at)
    assert store.get_evidence("e1") is not None

    assert store.prune(30, 180) == 1
    assert store.get_evidence("e1") is None


def test_evidence_records_round_trip(tmp_path):
    store = Store(tmp_path / "bot.sqlite")
    store.migrate()
    created_at = datetime(2026, 1, 2, 3, 4, 5, tzinfo=UTC)

    store.record_evidence(
        evidence_id="evidence-1",
        guild_id=1,
        action="quarantine",
        confidence="high",
        created_at=created_at,
        message_id=10,
        channel_id=20,
        user_id=30,
        score=95,
        reason="ocr phrase match",
        sha256="a" * 64,
        ocr_snippet="elon musk btc giveaway",
        extracted_urls=("https://musk-gives.example",),
        action_errors=({"operation": "delete", "error": "missing permission"},),
    )

    assert store.get_evidence("evidence-1") == {
        "evidence_id": "evidence-1",
        "guild_id": 1,
        "message_id": 10,
        "channel_id": 20,
        "user_id": 30,
        "action": "quarantine",
        "confidence": "high",
        "score": 95,
        "reason": "ocr phrase match",
        "sha256": "a" * 64,
        "ocr_snippet": "elon musk btc giveaway",
        "extracted_urls": ("https://musk-gives.example",),
        "action_errors": ({"operation": "delete", "error": "missing permission"},),
        "created_at": created_at,
    }


def test_evidence_action_errors_can_be_updated_after_action(tmp_path):
    store = Store(tmp_path / "bot.sqlite")
    store.migrate()
    store.record_evidence(
        evidence_id="evidence-1",
        guild_id=1,
        action="ban_delete_log",
        confidence="high",
        reason="ocr",
    )

    store.record_evidence_action_errors(
        "evidence-1",
        ({"operation": "ban", "error": "missing ban members"},),
        "ocr, action_error:ban:missing ban members",
    )

    evidence = store.get_evidence("evidence-1")
    assert evidence["action_errors"] == (
        {"operation": "ban", "error": "missing ban members"},
    )
    assert "action_error:ban" in evidence["reason"]


def test_prune_removes_old_low_confidence_records(tmp_path):
    store = Store(tmp_path / "bot.sqlite")
    store.migrate()
    old = datetime.now(UTC) - timedelta(days=45)
    recent = datetime.now(UTC) - timedelta(days=5)

    store.record_evidence(
        evidence_id="old",
        guild_id=1,
        action="log",
        confidence="medium",
        created_at=old,
    )
    store.record_evidence(
        evidence_id="recent",
        guild_id=1,
        action="log",
        confidence="medium",
        created_at=recent,
    )
    store.prune(low_medium_days=30, action_days=180)

    assert store.get_evidence("old") is None
    assert store.get_evidence("recent") is not None


def test_prune_removes_records_older_than_action_retention(tmp_path):
    store = Store(tmp_path / "bot.sqlite")
    store.migrate()
    old_action = datetime.now(UTC) - timedelta(days=200)

    store.record_evidence(
        evidence_id="old-action",
        guild_id=1,
        action="quarantine",
        confidence="high",
        created_at=old_action,
    )
    store.prune(low_medium_days=30, action_days=180)

    assert store.get_evidence("old-action") is None


def test_prune_keeps_old_high_confidence_plain_logs(tmp_path):
    store = Store(tmp_path / "bot.sqlite")
    store.migrate()
    old_log = datetime.now(UTC) - timedelta(days=200)

    store.record_evidence(
        evidence_id="old-high-log",
        guild_id=1,
        action="log",
        confidence="high",
        created_at=old_log,
    )
    store.prune(low_medium_days=30, action_days=180)

    assert store.get_evidence("old-high-log") is not None


def test_prune_keeps_non_log_actions_until_action_retention(tmp_path):
    store = Store(tmp_path / "bot.sqlite")
    store.migrate()
    old_action = datetime.now(UTC) - timedelta(days=45)

    store.record_evidence(
        evidence_id="medium-quarantine",
        guild_id=1,
        action="quarantine",
        confidence="medium",
        created_at=old_action,
    )
    store.prune(low_medium_days=30, action_days=180)

    assert store.get_evidence("medium-quarantine") is not None


def test_prune_rejects_negative_retention_without_deleting(tmp_path):
    store = Store(tmp_path / "bot.sqlite")
    store.migrate()
    store.record_evidence(
        evidence_id="fresh",
        guild_id=1,
        action="log",
        confidence="medium",
        created_at=datetime.now(UTC),
    )

    with pytest.raises(ValueError, match="retention"):
        store.prune(-1, -1)

    assert store.get_evidence("fresh") is not None


@pytest.mark.parametrize(
    ("field", "kwargs"),
    [
        ("guild_id", {"guild_id": 0}),
        ("guild_id", {"guild_id": -1}),
        ("guild_id", {"guild_id": True}),
        ("guild_id", {"guild_id": "1"}),
        ("actor_id", {"actor_id": 0}),
        ("actor_id", {"actor_id": -1}),
        ("actor_id", {"actor_id": False}),
        ("actor_id", {"actor_id": "2"}),
    ],
)
def test_record_config_change_rejects_invalid_ids(tmp_path, field, kwargs):
    values = {
        "guild_id": 1,
        "actor_id": 2,
        "key": "mode",
        "old_value": "log_only",
        "new_value": "quarantine",
    }
    values.update(kwargs)
    store = Store(tmp_path / "bot.sqlite")
    store.migrate()

    with pytest.raises(ValueError, match=field):
        store.record_config_change(**values)


@pytest.mark.parametrize("guild_id", [0, -1, True, "1"])
def test_config_read_methods_reject_invalid_guild_id(tmp_path, guild_id):
    store = Store(tmp_path / "bot.sqlite")
    store.migrate()

    with pytest.raises(ValueError, match="guild_id"):
        store.latest_config_version(guild_id)
    with pytest.raises(ValueError, match="guild_id"):
        store.get_config_audit(guild_id, 1)
    with pytest.raises(ValueError, match="guild_id"):
        store.get_runtime_config_values(guild_id)


@pytest.mark.parametrize(
    ("field", "kwargs"),
    [
        ("guild_id", {"guild_id": 0}),
        ("guild_id", {"guild_id": -1}),
        ("guild_id", {"guild_id": True}),
        ("guild_id", {"guild_id": "1"}),
        ("message_id", {"message_id": 0}),
        ("message_id", {"message_id": -1}),
        ("message_id", {"message_id": False}),
        ("message_id", {"message_id": "10"}),
        ("channel_id", {"channel_id": 0}),
        ("channel_id", {"channel_id": -1}),
        ("channel_id", {"channel_id": True}),
        ("channel_id", {"channel_id": "20"}),
        ("user_id", {"user_id": 0}),
        ("user_id", {"user_id": -1}),
        ("user_id", {"user_id": False}),
        ("user_id", {"user_id": "30"}),
    ],
)
def test_record_evidence_rejects_invalid_ids(tmp_path, field, kwargs):
    values = {
        "evidence_id": f"bad-{field}",
        "guild_id": 1,
        "action": "log",
        "confidence": "medium",
        "created_at": datetime.now(UTC),
    }
    values.update(kwargs)
    store = Store(tmp_path / "bot.sqlite")
    store.migrate()

    with pytest.raises(ValueError, match=field):
        store.record_evidence(**values)


@pytest.mark.parametrize("evidence_id", [None, ""])
def test_record_evidence_rejects_missing_evidence_id(tmp_path, evidence_id):
    store = Store(tmp_path / "bot.sqlite")
    store.migrate()

    with pytest.raises(ValueError, match="evidence_id"):
        store.record_evidence(
            evidence_id=evidence_id,
            guild_id=1,
            action="log",
            confidence="medium",
            created_at=datetime.now(UTC),
        )


@pytest.mark.parametrize("evidence_id", [None, "", 123, True])
def test_get_evidence_rejects_invalid_evidence_id(tmp_path, evidence_id):
    store = Store(tmp_path / "bot.sqlite")
    store.migrate()

    with pytest.raises(ValueError, match="evidence_id"):
        store.get_evidence(evidence_id)


@pytest.mark.parametrize(
    ("field", "kwargs"),
    [
        ("action", {"action": "warn", "confidence": "medium", "score": 50}),
        ("confidence", {"action": "log", "confidence": "critical", "score": 50}),
        ("score", {"action": "log", "confidence": "medium", "score": -1}),
        ("score", {"action": "log", "confidence": "medium", "score": 101}),
        ("score", {"action": "log", "confidence": "medium", "score": "50"}),
    ],
)
def test_record_evidence_rejects_invalid_values(tmp_path, field, kwargs):
    store = Store(tmp_path / "bot.sqlite")
    store.migrate()

    with pytest.raises(ValueError, match=field):
        store.record_evidence(
            evidence_id=f"bad-{field}",
            guild_id=1,
            created_at=datetime.now(UTC),
            **kwargs,
        )


@pytest.mark.parametrize(
    ("evidence_id", "action", "confidence", "score"),
    [
        ("bad-action", "warn", "medium", 50),
        ("bad-confidence", "log", "critical", 50),
        ("bad-score-low", "log", "medium", -1),
        ("bad-score-high", "log", "medium", 101),
    ],
)
def test_evidence_table_rejects_invalid_values(
    tmp_path,
    evidence_id,
    action,
    confidence,
    score,
):
    db_path = tmp_path / "bot.sqlite"
    Store(db_path).migrate()

    with sqlite3.connect(db_path) as conn:
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                """
                INSERT INTO evidence (
                    evidence_id,
                    guild_id,
                    action,
                    confidence,
                    score,
                    created_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    evidence_id,
                    1,
                    action,
                    confidence,
                    score,
                    datetime.now(UTC).isoformat(),
                ),
            )


@pytest.mark.parametrize(
    ("guild_id", "actor_id"),
    [
        (0, 2),
        (1, 0),
    ],
)
def test_config_audit_table_rejects_invalid_ids(tmp_path, guild_id, actor_id):
    db_path = tmp_path / "bot.sqlite"
    Store(db_path).migrate()

    with sqlite3.connect(db_path) as conn:
        with pytest.raises(sqlite3.IntegrityError):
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
                    1,
                    actor_id,
                    "mode",
                    "log_only",
                    "quarantine",
                    datetime.now(UTC).isoformat(),
                ),
            )


@pytest.mark.parametrize("evidence_id", [None, ""])
def test_evidence_table_rejects_missing_evidence_id(tmp_path, evidence_id):
    db_path = tmp_path / "bot.sqlite"
    Store(db_path).migrate()

    with sqlite3.connect(db_path) as conn:
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                """
                INSERT INTO evidence (
                    evidence_id,
                    guild_id,
                    action,
                    confidence,
                    created_at
                ) VALUES (?, ?, ?, ?, ?)
                """,
                (
                    evidence_id,
                    1,
                    "log",
                    "medium",
                    datetime.now(UTC).isoformat(),
                ),
            )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("guild_id", 0),
        ("message_id", 0),
        ("channel_id", 0),
        ("user_id", 0),
    ],
)
def test_evidence_table_rejects_invalid_ids(tmp_path, field, value):
    db_path = tmp_path / "bot.sqlite"
    Store(db_path).migrate()
    values = {
        "evidence_id": f"bad-{field}",
        "guild_id": 1,
        "message_id": None,
        "channel_id": None,
        "user_id": None,
        "action": "log",
        "confidence": "medium",
        "created_at": datetime.now(UTC).isoformat(),
    }
    values[field] = value

    with sqlite3.connect(db_path) as conn:
        with pytest.raises(sqlite3.IntegrityError):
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
                    created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    values["evidence_id"],
                    values["guild_id"],
                    values["message_id"],
                    values["channel_id"],
                    values["user_id"],
                    values["action"],
                    values["confidence"],
                    values["created_at"],
                ),
            )
