import asyncio
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from antiscam_bot.discord_app import (
    _run_discord_bot,
    execute_decision,
    is_config_admin,
    main,
)
from antiscam_bot.runtime import RuntimeConfigCommandResult


class FakeMessage:
    def __init__(self):
        self.deleted = False

    async def delete(self):
        self.deleted = True


class FakeGuild:
    def __init__(self):
        self.banned = []

    async def ban(self, user, reason):
        self.banned.append((user, reason))


class FakeLog:
    def __init__(self):
        self.payloads = []

    async def send(self, **payload):
        self.payloads.append(payload)


class FailingMessage:
    async def delete(self):
        raise RuntimeError("missing manage messages")


class FailingLog:
    async def send(self, **payload):
        raise RuntimeError("missing log access")


def test_production_decision_deletes_bans_and_logs():
    async def scenario():
        message = FakeMessage()
        guild = FakeGuild()
        log = FakeLog()
        result = await execute_decision(
            "ban_delete_log",
            message=message,
            guild=guild,
            user=99,
            log_channel=log,
            payload={"embed": "e"},
        )
        return message, guild, log, result

    message, guild, log, result = asyncio.run(scenario())

    assert message.deleted is True
    assert guild.banned == [(99, "antiscam high-confidence detection")]
    assert log.payloads == [{"embed": "e"}]
    assert result.errors == tuple()


def test_quarantine_decision_deletes_and_logs_without_ban():
    async def scenario():
        message = FakeMessage()
        guild = FakeGuild()
        log = FakeLog()
        result = await execute_decision(
            "quarantine",
            message=message,
            guild=guild,
            user=99,
            log_channel=log,
            payload={"embed": "e"},
        )
        return message, guild, log, result

    message, guild, log, result = asyncio.run(scenario())

    assert message.deleted is True
    assert guild.banned == []
    assert log.payloads == [{"embed": "e"}]
    assert result.errors == tuple()


def test_delete_log_deletes_and_logs_without_ban():
    async def scenario():
        message = FakeMessage()
        guild = FakeGuild()
        log = FakeLog()
        result = await execute_decision(
            "delete_log",
            message=message,
            guild=guild,
            user=99,
            log_channel=log,
            payload={"embed": "e"},
        )
        return message, guild, log, result

    message, guild, log, result = asyncio.run(scenario())

    assert message.deleted is True
    assert guild.banned == []
    assert log.payloads == [{"embed": "e"}]
    assert result.errors == tuple()


def test_log_decision_only_logs():
    async def scenario():
        message = FakeMessage()
        guild = FakeGuild()
        log = FakeLog()
        result = await execute_decision(
            "log",
            message=message,
            guild=guild,
            user=99,
            log_channel=log,
            payload={"embed": "e"},
        )
        return message, guild, log, result

    message, guild, log, result = asyncio.run(scenario())

    assert message.deleted is False
    assert guild.banned == []
    assert log.payloads == [{"embed": "e"}]
    assert result.errors == tuple()


def test_none_decision_does_not_touch_discord():
    async def scenario():
        message = FakeMessage()
        guild = FakeGuild()
        log = FakeLog()
        result = await execute_decision(
            "none",
            message=message,
            guild=guild,
            user=99,
            log_channel=log,
            payload={"embed": "e"},
        )
        return message, guild, log, result

    message, guild, log, result = asyncio.run(scenario())

    assert message.deleted is False
    assert guild.banned == []
    assert log.payloads == []
    assert result.errors == tuple()


def test_action_failure_is_returned_for_evidence_audit():
    async def scenario():
        guild = FakeGuild()
        log = FakeLog()
        return await execute_decision(
            "quarantine",
            message=FailingMessage(),
            guild=guild,
            user=99,
            log_channel=log,
            payload={"embed": "e"},
        )

    result = asyncio.run(scenario())

    assert result.errors[0]["operation"] == "delete"
    assert "missing manage messages" in result.errors[0]["error"]


def test_delete_failure_blocks_later_ban_after_log_attempt():
    async def scenario():
        guild = FakeGuild()
        log = FakeLog()
        result = await execute_decision(
            "ban_delete_log",
            message=FailingMessage(),
            guild=guild,
            user=99,
            log_channel=log,
            payload={"embed": "e"},
        )
        return guild, log, result

    guild, log, result = asyncio.run(scenario())

    assert guild.banned == []
    assert log.payloads == [{"embed": "e"}]
    assert result.errors[0]["operation"] == "delete"


def test_log_failure_blocks_destructive_actions():
    async def scenario():
        message = FakeMessage()
        guild = FakeGuild()
        result = await execute_decision(
            "ban_delete_log",
            message=message,
            guild=guild,
            user=99,
            log_channel=FailingLog(),
            payload={"embed": "e"},
        )
        return message, guild, result

    message, guild, result = asyncio.run(scenario())

    assert message.deleted is False
    assert guild.banned == []
    assert result.errors == ({"operation": "log", "error": "missing log access"},)


def test_log_failure_is_returned_for_evidence_audit():
    async def scenario():
        return await execute_decision(
            "log",
            message=FakeMessage(),
            guild=FakeGuild(),
            user=99,
            log_channel=FailingLog(),
            payload={"embed": "e"},
        )

    result = asyncio.run(scenario())

    assert result.errors == ({"operation": "log", "error": "missing log access"},)


def test_execute_decision_rejects_unknown_actions():
    async def scenario():
        return await execute_decision(
            "kick",
            message=FakeMessage(),
            guild=FakeGuild(),
            user=99,
            log_channel=FakeLog(),
            payload={},
        )

    with pytest.raises(ValueError, match="unknown action"):
        asyncio.run(scenario())


def test_config_admin_requires_permission_and_allowlist():
    assert is_config_admin(
        user_id=1,
        role_ids={10},
        has_manage_guild=True,
        admin_user_ids={1},
        admin_role_ids=set(),
    )
    assert is_config_admin(
        user_id=2,
        role_ids={10},
        has_manage_guild=True,
        admin_user_ids=set(),
        admin_role_ids={10},
    )
    assert not is_config_admin(
        user_id=2,
        role_ids={10},
        has_manage_guild=True,
        admin_user_ids={1},
        admin_role_ids=set(),
    )
    assert not is_config_admin(
        user_id=1,
        role_ids={10},
        has_manage_guild=False,
        admin_user_ids={1},
        admin_role_ids=set(),
    )
    assert is_config_admin(
        user_id=1,
        role_ids={10},
        has_manage_guild=False,
        has_administrator=True,
        admin_user_ids={1},
        admin_role_ids=set(),
    )


@pytest.mark.parametrize("user_id", [0, -1, True])
def test_config_admin_rejects_invalid_user_id(user_id):
    with pytest.raises(ValueError, match="user_id"):
        is_config_admin(
            user_id=user_id,
            role_ids=set(),
            has_manage_guild=True,
            admin_user_ids={1},
            admin_role_ids=set(),
        )


def test_main_without_token_fails_before_importing_discord(monkeypatch, capsys):
    monkeypatch.delenv("DISCORD_TOKEN", raising=False)

    assert main([]) == 2
    assert "DISCORD_TOKEN" in capsys.readouterr().err


def test_run_discord_bot_wires_events_and_runtime_commands(
    tmp_path,
    monkeypatch,
):
    config_path = tmp_path / "defaults.toml"
    config_text = Path("config/defaults.toml").read_text()
    config_text = config_text.replace("config_admin_user_ids = []", "config_admin_user_ids = [42]")
    config_path.write_text(config_text)
    monkeypatch.setenv("ANTISCAM_CONFIG_PATH", str(config_path))
    monkeypatch.setenv("ANTISCAM_DB_PATH", str(tmp_path / "bot.sqlite"))

    clients: list[FakeDiscordClient] = []
    trees: list[FakeCommandTree] = []
    fake_app_commands = SimpleNamespace(
        CommandTree=lambda client: _new_tree(client, trees),
        Group=FakeCommandGroup,
        describe=lambda **kwargs: (lambda func: func),
    )
    fake_discord = SimpleNamespace(
        Intents=FakeDiscordIntents,
        Client=lambda *, intents: _new_client(intents, clients),
        app_commands=fake_app_commands,
    )
    monkeypatch.setitem(sys.modules, "discord", fake_discord)
    monkeypatch.setitem(sys.modules, "discord.app_commands", fake_app_commands)

    from antiscam_bot import ocr, qr, runtime as runtime_module

    FakeRuntime.instances = []
    monkeypatch.setattr(ocr, "PaddleOcrEngine", FakeReadyEngine)
    monkeypatch.setattr(qr, "QrEngine", FakeReadyEngine)
    monkeypatch.setattr(runtime_module, "AntiscamRuntime", FakeRuntime)

    update_calls = []

    def fake_update(**kwargs):
        update_calls.append(kwargs)
        return RuntimeConfigCommandResult(True, "updated mode", 3)

    monkeypatch.setattr(
        runtime_module,
        "show_runtime_config",
        lambda app_config, store, guild_id: {"mode": "log_only"},
    )
    monkeypatch.setattr(runtime_module, "handle_runtime_config_update", fake_update)

    assert _run_discord_bot("token") == 0
    client = clients[0]
    tree = trees[0]
    runtime = FakeRuntime.instances[0]

    asyncio.run(client.events["on_ready"]())
    assert tree.synced is True
    assert len(tree.commands) == 1

    message = object()
    asyncio.run(client.events["on_message"](message))
    assert runtime.messages == [message]

    group = tree.commands[0]
    show_interaction = FakeInteraction(user_id=42)
    asyncio.run(group.commands["show"](show_interaction))
    assert show_interaction.responses == [("mode: log_only", True)]

    set_interaction = FakeInteraction(user_id=42, roles=(7,))
    asyncio.run(group.commands["set"](set_interaction, "mode", "production", True))
    assert set_interaction.responses == [("updated mode v3", True)]
    assert update_calls[0]["actor_id"] == 42
    assert update_calls[0]["role_ids"] == [7]
    assert update_calls[0]["has_manage_guild"] is True
    assert update_calls[0]["has_administrator"] is False
    assert update_calls[0]["key"] == "mode"
    assert update_calls[0]["value"] == "production"
    assert update_calls[0]["confirmed"] is True
    assert runtime.kwargs["ocr_engine"] is None


def test_run_discord_bot_skips_paddleocr_when_ocr_disabled(tmp_path, monkeypatch):
    config_path = tmp_path / "defaults.toml"
    config_path.write_text(Path("config/defaults.toml").read_text())
    monkeypatch.setenv("ANTISCAM_CONFIG_PATH", str(config_path))
    monkeypatch.setenv("ANTISCAM_DB_PATH", str(tmp_path / "bot.sqlite"))

    clients: list[FakeDiscordClient] = []
    trees: list[FakeCommandTree] = []
    fake_app_commands = SimpleNamespace(
        CommandTree=lambda client: _new_tree(client, trees),
        Group=FakeCommandGroup,
        describe=lambda **kwargs: (lambda func: func),
    )
    fake_discord = SimpleNamespace(
        Intents=FakeDiscordIntents,
        Client=lambda *, intents: _new_client(intents, clients),
        app_commands=fake_app_commands,
    )
    monkeypatch.setitem(sys.modules, "discord", fake_discord)
    monkeypatch.setitem(sys.modules, "discord.app_commands", fake_app_commands)

    from antiscam_bot import ocr, qr, runtime as runtime_module

    def fail_if_constructed():
        raise AssertionError("PaddleOCR should not be constructed when OCR is disabled")

    FakeRuntime.instances = []
    monkeypatch.setattr(ocr, "PaddleOcrEngine", fail_if_constructed)
    monkeypatch.setattr(qr, "QrEngine", FakeReadyEngine)
    monkeypatch.setattr(runtime_module, "AntiscamRuntime", FakeRuntime)

    assert _run_discord_bot("token") == 0
    assert FakeRuntime.instances[0].kwargs["ocr_engine"] is None


def _new_client(intents, clients):
    client = FakeDiscordClient(intents)
    clients.append(client)
    return client


def _new_tree(client, trees):
    tree = FakeCommandTree(client)
    trees.append(tree)
    return tree


class FakeReadyEngine:
    def preflight(self):
        return True


class FakeRuntime:
    instances = []

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.messages = []
        self.preflight_results = []
        self.instances.append(self)

    async def handle_message(self, message):
        self.messages.append(message)

    def set_preflight_result(self, guild_id, errors):
        self.preflight_results.append((guild_id, tuple(errors)))


class FakeDiscordIntents:
    @classmethod
    def default(cls):
        return cls()

    def __init__(self):
        self.message_content = False


class FakeDiscordClient:
    def __init__(self, intents):
        self.intents = intents
        self.events = {}
        self.guilds = []
        self.user = SimpleNamespace(id=500)
        self.token = None

    def event(self, func):
        self.events[func.__name__] = func
        return func

    def run(self, token):
        self.token = token


class FakeCommandTree:
    def __init__(self, client):
        self.client = client
        self.commands = []
        self.synced = False

    def add_command(self, command):
        self.commands.append(command)

    async def sync(self):
        self.synced = True


class FakeCommandGroup:
    def __init__(self, *, name, description):
        self.name = name
        self.description = description
        self.commands = {}

    def command(self, *, name, description):
        def decorator(func):
            self.commands[name] = func
            return func

        return decorator


class FakeInteraction:
    def __init__(self, *, user_id, roles=()):
        self.guild_id = 1
        self.user = SimpleNamespace(
            id=user_id,
            roles=[SimpleNamespace(id=role_id) for role_id in roles],
            guild_permissions=SimpleNamespace(
                manage_guild=True,
                administrator=False,
            ),
        )
        self.responses = []
        self.response = SimpleNamespace(send_message=self._send_message)

    async def _send_message(self, content, *, ephemeral):
        self.responses.append((content, ephemeral))
