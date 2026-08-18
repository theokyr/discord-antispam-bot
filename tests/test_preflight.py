import pytest

from antiscam_bot.preflight import PreflightInput, run_preflight


def test_production_guild_requires_ban_delete_and_log_permissions():
    result = run_preflight(
        PreflightInput(
            guild_id=1,
            mode="production",
            has_message_content_intent=True,
            can_manage_messages=True,
            can_ban_members=False,
            can_write_log_channel=True,
            bot_role_above_targets=True,
            sqlite_writable=True,
            ocr_ready=True,
            qr_ready=True,
            fixture_manifest_readable=True,
        )
    )

    assert result.ok is False
    assert "ban members" in result.errors[0].lower()
    assert "preflight" in result.degraded_components


def test_quarantine_requires_log_channel_but_not_ban_permission():
    result = run_preflight(
        PreflightInput(
            guild_id=1,
            mode="quarantine",
            has_message_content_intent=True,
            can_manage_messages=True,
            can_ban_members=False,
            can_write_log_channel=True,
            bot_role_above_targets=False,
            sqlite_writable=True,
            ocr_ready=True,
            qr_ready=True,
            fixture_manifest_readable=True,
        )
    )

    assert result.ok is True
    assert result.errors == tuple()


def test_quarantine_requires_manage_messages_for_delete():
    result = run_preflight(
        _input(mode="quarantine", can_manage_messages=False),
    )

    assert result.ok is False
    assert "manage messages" in " ".join(result.errors).lower()


def test_quarantine_requires_quarantine_channel_write_access():
    result = run_preflight(
        _input(mode="quarantine", can_write_quarantine_channel=False),
    )

    assert result.ok is False
    assert "quarantine channel" in " ".join(result.errors).lower()
    assert "evidence_logging" in result.degraded_components


def test_production_requires_role_hierarchy():
    result = run_preflight(_input(mode="production", bot_role_above_targets=False))

    assert result.ok is False
    assert "role hierarchy" in " ".join(result.errors).lower()


def test_log_only_does_not_require_delete_or_ban_permissions():
    result = run_preflight(
        _input(
            mode="log_only",
            can_manage_messages=False,
            can_ban_members=False,
            bot_role_above_targets=False,
        )
    )

    assert result.ok is True


def test_missing_message_content_intent_fails_closed():
    result = run_preflight(_input(has_message_content_intent=False))

    assert result.ok is False
    assert "message content" in " ".join(result.errors).lower()


def test_disabled_ocr_does_not_block_preflight():
    result = run_preflight(_input(ocr_enabled=False, ocr_ready=False))

    assert result.ok is True
    assert "ocr" not in result.degraded_components


@pytest.mark.parametrize(
    ("field", "component", "message"),
    [
        ("sqlite_writable", "persistence", "sqlite"),
        ("ocr_ready", "ocr", "ocr"),
        ("qr_ready", "qr", "qr"),
        ("fixture_manifest_readable", "preflight", "fixture manifest"),
    ],
)
def test_dependency_failures_report_degraded_components(field, component, message):
    result = run_preflight(_input(**{field: False}))

    assert result.ok is False
    assert component in result.degraded_components
    assert message in " ".join(result.errors).lower()


def test_preflight_result_owns_immutable_error_copies():
    result = run_preflight(_input(ocr_ready=False))

    assert isinstance(result.errors, tuple)
    assert isinstance(result.degraded_components, frozenset)


@pytest.mark.parametrize("guild_id", [0, -1, True])
def test_preflight_rejects_invalid_guild_id(guild_id):
    with pytest.raises(ValueError, match="guild_id"):
        _input(guild_id=guild_id)


@pytest.mark.parametrize("mode", ["", "staging", True])
def test_preflight_rejects_invalid_mode(mode):
    with pytest.raises(ValueError, match="mode"):
        _input(mode=mode)


@pytest.mark.parametrize(
    "field",
    [
        "has_message_content_intent",
        "can_manage_messages",
        "can_ban_members",
        "can_write_log_channel",
        "bot_role_above_targets",
        "sqlite_writable",
        "ocr_ready",
        "ocr_enabled",
        "qr_ready",
        "fixture_manifest_readable",
        "can_write_quarantine_channel",
    ],
)
def test_preflight_rejects_non_boolean_flags(field):
    with pytest.raises(ValueError, match=field):
        _input(**{field: 1})


def _input(**overrides):
    values = {
        "guild_id": 1,
        "mode": "production",
        "has_message_content_intent": True,
        "can_manage_messages": True,
        "can_ban_members": True,
        "can_write_log_channel": True,
        "bot_role_above_targets": True,
        "sqlite_writable": True,
        "ocr_enabled": True,
        "ocr_ready": True,
        "qr_ready": True,
        "fixture_manifest_readable": True,
        "can_write_quarantine_channel": True,
    }
    values.update(overrides)
    return PreflightInput(**values)
