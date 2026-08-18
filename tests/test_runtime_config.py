from dataclasses import replace

import pytest

from antiscam_bot.models import GuildMode
from antiscam_bot.runtime_config import ConfigMutation, MutationError, apply_mutation
from antiscam_bot.store import Store


def test_dangerous_change_requires_confirmation(tmp_path, make_app_config):
    store = Store(tmp_path / "bot.sqlite")
    store.migrate()
    mutation = ConfigMutation(
        guild_id=1,
        actor_id=2,
        key="thresholds.high_score",
        value=60,
        confirmed=False,
    )
    try:
        apply_mutation(make_app_config(), store, mutation)
    except MutationError as exc:
        assert "confirmation" in str(exc)
    else:
        raise AssertionError("dangerous mutation should fail")


@pytest.mark.parametrize("key", ["thresholds", "detectors", "trusted", "domains", "urls"])
def test_unsupported_dangerous_roots_are_rejected(tmp_path, make_app_config, key):
    store = Store(tmp_path / "bot.sqlite")
    store.migrate()
    mutation = ConfigMutation(
        guild_id=1,
        actor_id=2,
        key=key,
        value="value",
        confirmed=False,
    )

    with pytest.raises(MutationError, match="unsupported"):
        apply_mutation(make_app_config(), store, mutation)


@pytest.mark.parametrize("confirmed", [1, "true", None])
def test_confirmation_must_be_bool(tmp_path, make_app_config, confirmed):
    store = Store(tmp_path / "bot.sqlite")
    store.migrate()
    mutation = ConfigMutation(
        guild_id=1,
        actor_id=2,
        key="channels.mod_log_channel_id",
        value=123,
        confirmed=confirmed,
    )

    with pytest.raises(MutationError, match="confirmed"):
        apply_mutation(make_app_config(), store, mutation)


def test_truthy_confirmation_does_not_confirm_dangerous_change(
    tmp_path,
    make_app_config,
):
    store = Store(tmp_path / "bot.sqlite")
    store.migrate()
    mutation = ConfigMutation(
        guild_id=1,
        actor_id=2,
        key="thresholds.high_score",
        value=90,
        confirmed=1,
    )

    with pytest.raises(MutationError, match="confirmed"):
        apply_mutation(make_app_config(), store, mutation)


def test_threshold_floor_is_enforced(tmp_path, make_app_config):
    store = Store(tmp_path / "bot.sqlite")
    store.migrate()
    mutation = ConfigMutation(
        guild_id=1,
        actor_id=2,
        key="thresholds.high_score",
        value=20,
        confirmed=True,
    )
    try:
        apply_mutation(make_app_config(), store, mutation)
    except MutationError as exc:
        assert "minimum high_score" in str(exc)
    else:
        raise AssertionError("unsafe threshold should fail")


@pytest.mark.parametrize("value", [101, "90", True, None])
def test_high_score_value_must_be_int_in_score_range(tmp_path, make_app_config, value):
    store = Store(tmp_path / "bot.sqlite")
    store.migrate()
    mutation = ConfigMutation(
        guild_id=1,
        actor_id=2,
        key="thresholds.high_score",
        value=value,
        confirmed=True,
    )

    with pytest.raises(MutationError, match="high_score"):
        apply_mutation(make_app_config(), store, mutation)


def test_high_score_must_not_be_below_medium_score(tmp_path, make_app_config):
    store = Store(tmp_path / "bot.sqlite")
    store.migrate()
    config = make_app_config()
    config = replace(
        config,
        thresholds=replace(config.thresholds, medium_score=90, high_score=95),
    )
    mutation = ConfigMutation(
        guild_id=1,
        actor_id=2,
        key="thresholds.high_score",
        value=85,
        confirmed=True,
    )

    with pytest.raises(MutationError, match="medium_score"):
        apply_mutation(config, store, mutation)


@pytest.mark.parametrize(
    ("value", "message"),
    [
        ("invalid", "invalid mode"),
        ("production", "production_guild_ids"),
    ],
)
def test_mode_mutation_uses_runtime_validation(
    tmp_path,
    make_app_config,
    value,
    message,
):
    store = Store(tmp_path / "bot.sqlite")
    store.migrate()
    mutation = ConfigMutation(
        guild_id=1,
        actor_id=2,
        key="mode",
        value=value,
        confirmed=True,
    )

    with pytest.raises(MutationError, match=message):
        apply_mutation(make_app_config(), store, mutation)


def test_mode_mutation_rejects_unhashable_payload(tmp_path, make_app_config):
    store = Store(tmp_path / "bot.sqlite")
    store.migrate()
    mutation = ConfigMutation(
        guild_id=1,
        actor_id=2,
        key="mode",
        value=[],
        confirmed=True,
    )

    with pytest.raises(MutationError, match="mode"):
        apply_mutation(make_app_config(), store, mutation)


def test_mode_mutation_writes_current_mode_before_value(tmp_path, make_app_config):
    store = Store(tmp_path / "bot.sqlite")
    store.migrate()
    config = replace(
        make_app_config(),
        default_mode=GuildMode.QUARANTINE,
        quarantine_allowed_guild_ids=frozenset({1}),
    )
    mutation = ConfigMutation(
        guild_id=1,
        actor_id=2,
        key="mode",
        value="log_only",
        confirmed=True,
    )

    version = apply_mutation(config, store, mutation)
    audit = store.get_config_audit(guild_id=1, version=version)

    assert audit["old_value"] == "quarantine"
    assert audit["new_value"] == "log_only"


def test_mutation_writes_before_after_audit(tmp_path, make_app_config):
    store = Store(tmp_path / "bot.sqlite")
    store.migrate()
    mutation = ConfigMutation(
        guild_id=1,
        actor_id=2,
        key="channels.mod_log_channel_id",
        value=123,
        confirmed=True,
    )
    version = apply_mutation(make_app_config(), store, mutation)
    audit = store.get_config_audit(guild_id=1, version=version)
    assert audit["actor_id"] == 2
    assert audit["key"] == "channels.mod_log_channel_id"
    assert audit["old_value"] == "0"
    assert audit["new_value"] == "123"


def test_repeated_mutation_uses_previous_runtime_value_as_old_value(
    tmp_path,
    make_app_config,
):
    store = Store(tmp_path / "bot.sqlite")
    store.migrate()
    config = make_app_config()

    first_version = apply_mutation(
        config,
        store,
        ConfigMutation(
            guild_id=1,
            actor_id=2,
            key="channels.mod_log_channel_id",
            value=123,
            confirmed=True,
        ),
    )
    second_version = apply_mutation(
        config,
        store,
        ConfigMutation(
            guild_id=1,
            actor_id=2,
            key="channels.mod_log_channel_id",
            value=456,
            confirmed=True,
        ),
    )

    first_audit = store.get_config_audit(guild_id=1, version=first_version)
    second_audit = store.get_config_audit(guild_id=1, version=second_version)

    assert first_audit["old_value"] == "0"
    assert first_audit["new_value"] == "123"
    assert second_audit["old_value"] == "123"
    assert second_audit["new_value"] == "456"


@pytest.mark.parametrize("value", ["x", None, True, 0, -1])
def test_mod_log_channel_id_value_is_validated(tmp_path, make_app_config, value):
    store = Store(tmp_path / "bot.sqlite")
    store.migrate()
    mutation = ConfigMutation(
        guild_id=1,
        actor_id=2,
        key="channels.mod_log_channel_id",
        value=value,
        confirmed=True,
    )

    with pytest.raises(MutationError, match="mod_log_channel_id"):
        apply_mutation(make_app_config(), store, mutation)


@pytest.mark.parametrize("value", ["x", None, True, 0, -1])
def test_quarantine_channel_id_value_is_validated(tmp_path, make_app_config, value):
    store = Store(tmp_path / "bot.sqlite")
    store.migrate()
    mutation = ConfigMutation(
        guild_id=1,
        actor_id=2,
        key="channels.quarantine_channel_id",
        value=value,
        confirmed=True,
    )

    with pytest.raises(MutationError, match="quarantine_channel_id"):
        apply_mutation(make_app_config(), store, mutation)


def test_quarantine_channel_id_writes_before_after_audit(tmp_path, make_app_config):
    store = Store(tmp_path / "bot.sqlite")
    store.migrate()
    mutation = ConfigMutation(
        guild_id=1,
        actor_id=2,
        key="channels.quarantine_channel_id",
        value=456,
        confirmed=True,
    )

    version = apply_mutation(make_app_config(), store, mutation)
    audit = store.get_config_audit(guild_id=1, version=version)

    assert audit["old_value"] == "0"
    assert audit["new_value"] == "456"


@pytest.mark.parametrize(
    "key",
    [
        "arbitrary",
        "thresholds.medium_score",
        "detectors.enabled",
        "trusted.role_ids",
        "domains.allowlist",
        "urls.blocklist",
        "config_admin_user_ids",
        "config_admin_role_ids",
        "__class__",
        "thresholds.__class__",
    ],
)
def test_unsupported_mutation_keys_are_rejected(tmp_path, make_app_config, key):
    store = Store(tmp_path / "bot.sqlite")
    store.migrate()
    mutation = ConfigMutation(
        guild_id=1,
        actor_id=2,
        key=key,
        value="value",
        confirmed=True,
    )

    with pytest.raises(MutationError, match="unsupported"):
        apply_mutation(make_app_config(), store, mutation)


@pytest.mark.parametrize("key", ["", "   ", 123])
def test_mutation_key_must_be_non_empty_string(tmp_path, make_app_config, key):
    store = Store(tmp_path / "bot.sqlite")
    store.migrate()
    mutation = ConfigMutation(
        guild_id=1,
        actor_id=2,
        key=key,
        value="value",
        confirmed=True,
    )

    with pytest.raises(MutationError, match="key"):
        apply_mutation(make_app_config(), store, mutation)


@pytest.mark.parametrize(
    ("field", "kwargs"),
    [
        ("guild_id", {"guild_id": 0}),
        ("actor_id", {"actor_id": "2"}),
        (
            "actor_id",
            {
                "actor_id": "2",
                "key": "thresholds.high_score",
                "value": 60,
                "confirmed": False,
            },
        ),
    ],
)
def test_mutation_ids_are_validated(tmp_path, make_app_config, field, kwargs):
    values = {
        "guild_id": 1,
        "actor_id": 2,
        "key": "channels.mod_log_channel_id",
        "value": 123,
        "confirmed": True,
    }
    values.update(kwargs)
    store = Store(tmp_path / "bot.sqlite")
    store.migrate()
    mutation = ConfigMutation(**values)

    with pytest.raises(ValueError, match=field):
        apply_mutation(make_app_config(), store, mutation)


@pytest.mark.parametrize("guild_id", [0, -1, True, "1"])
def test_invalid_guild_id_is_rejected_before_old_value_lookup(tmp_path, guild_id):
    class ConfigWithForbiddenOldValueLookup:
        def for_guild(self, guild_id):
            raise AssertionError("old value lookup should not run")

    store = Store(tmp_path / "bot.sqlite")
    store.migrate()
    mutation = ConfigMutation(
        guild_id=guild_id,
        actor_id=2,
        key="mode",
        value="log_only",
        confirmed=True,
    )

    with pytest.raises(ValueError, match="guild_id"):
        apply_mutation(ConfigWithForbiddenOldValueLookup(), store, mutation)
