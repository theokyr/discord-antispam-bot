from dataclasses import replace
from io import BytesIO

import pytest
from PIL import Image

from antiscam_bot.config import AppConfig
from antiscam_bot.models import GuildMode, OcrConfig
from antiscam_bot.runtime import (
    AntiscamRuntime,
    handle_runtime_config_update,
    resolve_guild_config,
    show_runtime_config,
)
from antiscam_bot.store import Store
from antiscam_bot.worker import QueueResult


def _png() -> bytes:
    image = Image.new("RGB", (80, 40), "white")
    out = BytesIO()
    image.save(out, format="PNG")
    return out.getvalue()


class FakeOcr:
    def extract_text(self, image):
        return "Elon Musk BTC giveaway double your crypto"


class FakeQr:
    def decode(self, image_bytes):
        return ["https://musk-gives.example"]


class SpyQueue:
    def __init__(self):
        self.guild_ids = []

    async def run_job(self, job, *, guild_id=None):
        self.guild_ids.append(guild_id)
        return QueueResult(ok=True, value=await job())

    def health(self):
        return type("Health", (), {"queue_overloaded": False})()


class FakeAttachment:
    def __init__(self, data: bytes, *, filename="scam.png", content_type="image/png"):
        self.filename = filename
        self.content_type = content_type
        self.size = len(data)
        self._data = data
        self.read_count = 0

    async def read(self):
        self.read_count += 1
        return self._data


class FakeRole:
    def __init__(self, role_id):
        self.id = role_id


class FakeAuthor:
    def __init__(self, *, user_id=99, bot=False, roles=()):
        self.id = user_id
        self.bot = bot
        self.roles = [FakeRole(role_id) for role_id in roles]


class FakeChannel:
    def __init__(self, channel_id):
        self.id = channel_id
        self.payloads = []

    async def send(self, **payload):
        self.payloads.append(payload)


class FailingChannel(FakeChannel):
    async def send(self, **payload):
        raise RuntimeError("missing send messages")


class FakeGuild:
    def __init__(self, *, guild_id=1, channels=()):
        self.id = guild_id
        self.channels = {channel.id: channel for channel in channels}
        self.banned = []

    def get_channel(self, channel_id):
        return self.channels.get(channel_id)

    async def ban(self, user, reason):
        self.banned.append((user.id, reason))


class FakeMessage:
    def __init__(self, *, guild, channel, author=None, attachments=(), content=""):
        self.id = 123
        self.guild = guild
        self.channel = channel
        self.author = author or FakeAuthor()
        self.attachments = list(attachments)
        self.content = content
        self.deleted = False

    async def delete(self):
        self.deleted = True


def test_runtime_config_update_changes_effective_mode_without_restart(tmp_path, make_app_config):
    store = _store(tmp_path)
    app_config = _app_config(make_app_config(), production=True)

    result = handle_runtime_config_update(
        app_config=app_config,
        store=store,
        guild_id=1,
        actor_id=42,
        role_ids=(),
        has_manage_guild=True,
        has_administrator=False,
        key="mode",
        value="production",
        confirmed=True,
    )

    assert result.ok is True
    assert result.version == 1
    assert resolve_guild_config(app_config, store, 1).mode is GuildMode.PRODUCTION


def test_runtime_config_update_requires_admin_allowlist(tmp_path, make_app_config):
    store = _store(tmp_path)
    app_config = _app_config(make_app_config(), production=True)

    result = handle_runtime_config_update(
        app_config=app_config,
        store=store,
        guild_id=1,
        actor_id=43,
        role_ids=(),
        has_manage_guild=True,
        has_administrator=False,
        key="mode",
        value="production",
        confirmed=True,
    )

    assert result.ok is False
    assert "not authorized" in result.message
    assert store.latest_config_version(1) == 0


def test_runtime_config_update_accepts_administrator_permission(tmp_path, make_app_config):
    store = _store(tmp_path)
    app_config = _app_config(make_app_config(), production=True)

    result = handle_runtime_config_update(
        app_config=app_config,
        store=store,
        guild_id=1,
        actor_id=42,
        role_ids=(),
        has_manage_guild=False,
        has_administrator=True,
        key="thresholds.high_score",
        value="90",
        confirmed=True,
    )

    assert result.ok is True
    assert resolve_guild_config(app_config, store, 1).thresholds.high_score == 90


def test_runtime_config_show_returns_effective_values(tmp_path, make_app_config):
    store = _store(tmp_path)
    app_config = _app_config(make_app_config(), production=True)
    handle_runtime_config_update(
        app_config=app_config,
        store=store,
        guild_id=1,
        actor_id=42,
        role_ids=(),
        has_manage_guild=True,
        has_administrator=False,
        key="mode",
        value="production",
        confirmed=True,
    )

    shown = show_runtime_config(app_config, store, guild_id=1)

    assert shown["mode"] == "production"
    assert shown["ocr_enabled"] == "true"
    assert shown["high_score"] == "85"


def test_runtime_config_ignores_malformed_legacy_values(tmp_path, make_app_config):
    store = _store(tmp_path)
    app_config = _app_config(make_app_config(), production=True)
    store.record_runtime_config_change(
        guild_id=1,
        actor_id=42,
        key="mode",
        default_old_value="log_only",
        new_value="nonsense",
    )
    store.record_runtime_config_change(
        guild_id=1,
        actor_id=42,
        key="channels.mod_log_channel_id",
        default_old_value="50",
        new_value="0",
    )
    store.record_runtime_config_change(
        guild_id=1,
        actor_id=42,
        key="thresholds.high_score",
        default_old_value="85",
        new_value="oops",
    )

    guild_config = resolve_guild_config(app_config, store, 1)

    assert guild_config.mode is GuildMode.PRODUCTION
    assert guild_config.mod_log_channel_id == 50
    assert guild_config.thresholds.high_score == 85


@pytest.mark.asyncio
async def test_runtime_handles_production_image_message_end_to_end(tmp_path, make_app_config):
    store = _store(tmp_path)
    app_config = _app_config(make_app_config(), production=True)
    runtime = AntiscamRuntime(
        app_config=app_config,
        store=store,
        ocr_engine=FakeOcr(),
        qr_engine=FakeQr(),
        now=lambda: 100,
    )
    log = FakeChannel(50)
    guild = FakeGuild(channels=(log,))
    message = FakeMessage(
        guild=guild,
        channel=FakeChannel(10),
        attachments=(FakeAttachment(_png()),),
    )

    result = await runtime.handle_message(message)

    assert result.status == "processed"
    assert message.deleted is True
    assert guild.banned == [(99, "antiscam high-confidence detection")]
    assert len(log.payloads) == 1
    assert "Antiscam action: ban_delete_log" in log.payloads[0]["content"]
    evidence = store.get_evidence(result.evidence_ids[0])
    assert evidence["action"] == "ban_delete_log"
    assert evidence["sha256"]
    assert "Elon Musk BTC giveaway" in evidence["ocr_snippet"]
    assert evidence["extracted_urls"] == ("https://musk-gives.example",)


@pytest.mark.asyncio
async def test_runtime_runs_analysis_through_queue(tmp_path, make_app_config):
    store = _store(tmp_path)
    app_config = _app_config(make_app_config(), production=True)
    queue = SpyQueue()
    runtime = AntiscamRuntime(
        app_config=app_config,
        store=store,
        ocr_engine=FakeOcr(),
        qr_engine=FakeQr(),
        analysis_queue=queue,
        now=lambda: 100,
    )
    guild = FakeGuild(channels=(FakeChannel(50),))
    message = FakeMessage(
        guild=guild,
        channel=FakeChannel(10),
        attachments=(FakeAttachment(_png()),),
    )

    result = await runtime.handle_message(message)

    assert result.status == "processed"
    assert queue.guild_ids == [1]


@pytest.mark.asyncio
async def test_runtime_blocks_action_without_log_channel(tmp_path, make_app_config):
    store = _store(tmp_path)
    app_config = _app_config(make_app_config(), production=True)
    runtime = AntiscamRuntime(
        app_config=app_config,
        store=store,
        ocr_engine=FakeOcr(),
        qr_engine=FakeQr(),
        now=lambda: 100,
    )
    guild = FakeGuild(channels=())
    message = FakeMessage(
        guild=guild,
        channel=FakeChannel(10),
        attachments=(FakeAttachment(_png()),),
    )

    result = await runtime.handle_message(message)

    assert result.status == "blocked"
    assert result.reason == "missing_log_channel"
    assert message.deleted is False
    assert guild.banned == []
    assert result.evidence_ids == tuple()


@pytest.mark.asyncio
async def test_runtime_log_failure_blocks_destructive_action(tmp_path, make_app_config):
    store = _store(tmp_path)
    app_config = _app_config(make_app_config(), production=True)
    runtime = AntiscamRuntime(
        app_config=app_config,
        store=store,
        ocr_engine=FakeOcr(),
        qr_engine=FakeQr(),
        now=lambda: 100,
    )
    guild = FakeGuild(channels=(FailingChannel(50),))
    message = FakeMessage(
        guild=guild,
        channel=FakeChannel(10),
        attachments=(FakeAttachment(_png()),),
    )

    result = await runtime.handle_message(message)

    assert message.deleted is False
    assert guild.banned == []
    assert result.action_errors == ({"operation": "log", "error": "missing send messages"},)
    evidence = store.get_evidence(result.evidence_ids[0])
    assert evidence["action"] == "ban_delete_log"
    assert evidence["action_errors"] == (
        {"operation": "log", "error": "missing send messages"},
    )


@pytest.mark.asyncio
async def test_runtime_uses_runtime_mode_for_next_message(tmp_path, make_app_config):
    store = _store(tmp_path)
    app_config = _app_config(make_app_config(), production=True, default_mode=GuildMode.LOG_ONLY)
    handle_runtime_config_update(
        app_config=app_config,
        store=store,
        guild_id=1,
        actor_id=42,
        role_ids=(),
        has_manage_guild=True,
        has_administrator=False,
        key="mode",
        value="production",
        confirmed=True,
    )
    runtime = AntiscamRuntime(
        app_config=app_config,
        store=store,
        ocr_engine=FakeOcr(),
        qr_engine=FakeQr(),
        now=lambda: 100,
    )
    log = FakeChannel(50)
    guild = FakeGuild(channels=(log,))
    message = FakeMessage(
        guild=guild,
        channel=FakeChannel(10),
        attachments=(FakeAttachment(_png()),),
    )

    await runtime.handle_message(message)

    assert message.deleted is True
    assert guild.banned


@pytest.mark.asyncio
async def test_runtime_uses_runtime_mod_log_channel_for_next_message(
    tmp_path,
    make_app_config,
):
    store = _store(tmp_path)
    app_config = _app_config(make_app_config(), production=True)
    handle_runtime_config_update(
        app_config=app_config,
        store=store,
        guild_id=1,
        actor_id=42,
        role_ids=(),
        has_manage_guild=True,
        has_administrator=False,
        key="channels.mod_log_channel_id",
        value="70",
        confirmed=True,
    )
    runtime = AntiscamRuntime(
        app_config=app_config,
        store=store,
        ocr_engine=FakeOcr(),
        qr_engine=FakeQr(),
        now=lambda: 100,
    )
    old_log = FakeChannel(50)
    runtime_log = FakeChannel(70)
    guild = FakeGuild(channels=(old_log, runtime_log))
    message = FakeMessage(
        guild=guild,
        channel=FakeChannel(10),
        attachments=(FakeAttachment(_png()),),
    )

    await runtime.handle_message(message)

    assert old_log.payloads == []
    assert len(runtime_log.payloads) == 1
    assert resolve_guild_config(app_config, store, 1).mod_log_channel_id == 70


@pytest.mark.asyncio
async def test_runtime_routes_quarantine_to_quarantine_channel(tmp_path, make_app_config):
    store = _store(tmp_path)
    app_config = _app_config(make_app_config(), quarantine=True)
    runtime = AntiscamRuntime(
        app_config=app_config,
        store=store,
        ocr_engine=FakeOcr(),
        qr_engine=FakeQr(),
        now=lambda: 100,
    )
    mod_log = FakeChannel(50)
    quarantine = FakeChannel(60)
    guild = FakeGuild(channels=(mod_log, quarantine))
    message = FakeMessage(
        guild=guild,
        channel=FakeChannel(10),
        attachments=(FakeAttachment(_png()),),
    )

    result = await runtime.handle_message(message)

    assert result.status == "processed"
    assert message.deleted is True
    assert guild.banned == []
    assert len(mod_log.payloads) == 1
    assert len(quarantine.payloads) == 1
    assert store.get_evidence(result.evidence_ids[0])["action"] == "quarantine"


@pytest.mark.asyncio
async def test_runtime_uses_runtime_quarantine_channel_for_next_message(
    tmp_path,
    make_app_config,
):
    store = _store(tmp_path)
    app_config = _app_config(make_app_config(), quarantine=True)
    handle_runtime_config_update(
        app_config=app_config,
        store=store,
        guild_id=1,
        actor_id=42,
        role_ids=(),
        has_manage_guild=True,
        has_administrator=False,
        key="channels.quarantine_channel_id",
        value="70",
        confirmed=True,
    )
    runtime = AntiscamRuntime(
        app_config=app_config,
        store=store,
        ocr_engine=FakeOcr(),
        qr_engine=FakeQr(),
        now=lambda: 100,
    )
    old_quarantine = FakeChannel(60)
    runtime_quarantine = FakeChannel(70)
    guild = FakeGuild(channels=(FakeChannel(50), old_quarantine, runtime_quarantine))
    message = FakeMessage(
        guild=guild,
        channel=FakeChannel(10),
        attachments=(FakeAttachment(_png()),),
    )

    await runtime.handle_message(message)

    assert old_quarantine.payloads == []
    assert len(runtime_quarantine.payloads) == 1
    assert resolve_guild_config(app_config, store, 1).quarantine_channel_id == 70


@pytest.mark.asyncio
async def test_runtime_blocks_quarantine_without_quarantine_channel(
    tmp_path,
    make_app_config,
):
    store = _store(tmp_path)
    app_config = _app_config(make_app_config(), quarantine=True)
    runtime = AntiscamRuntime(
        app_config=app_config,
        store=store,
        ocr_engine=FakeOcr(),
        qr_engine=FakeQr(),
        now=lambda: 100,
    )
    mod_log = FakeChannel(50)
    guild = FakeGuild(channels=(mod_log,))
    message = FakeMessage(
        guild=guild,
        channel=FakeChannel(10),
        attachments=(FakeAttachment(_png()),),
    )

    result = await runtime.handle_message(message)

    assert result.status == "blocked"
    assert result.reason == "missing_log_channel"
    assert message.deleted is False
    assert mod_log.payloads == []


@pytest.mark.asyncio
async def test_runtime_skips_ignored_channels_before_download(tmp_path, make_app_config):
    store = _store(tmp_path)
    app_config = _app_config(make_app_config(), production=True)
    runtime = AntiscamRuntime(
        app_config=app_config,
        store=store,
        ocr_engine=FakeOcr(),
        qr_engine=FakeQr(),
        ignored_channel_ids={10},
    )
    attachment = FakeAttachment(_png())
    guild = FakeGuild(channels=(FakeChannel(50),))
    message = FakeMessage(
        guild=guild,
        channel=FakeChannel(10),
        attachments=(attachment,),
    )

    result = await runtime.handle_message(message)

    assert result.status == "skipped"
    assert result.reason == "ignored_channel"
    assert attachment.read_count == 0


@pytest.mark.asyncio
async def test_runtime_skips_config_ignored_channels_before_download(
    tmp_path,
    make_app_config,
):
    store = _store(tmp_path)
    app_config = _app_config(
        replace(make_app_config(), ignored_channel_ids=frozenset({10})),
        production=True,
    )
    runtime = AntiscamRuntime(
        app_config=app_config,
        store=store,
        ocr_engine=FakeOcr(),
        qr_engine=FakeQr(),
    )
    attachment = FakeAttachment(_png())
    guild = FakeGuild(channels=(FakeChannel(50),))
    message = FakeMessage(
        guild=guild,
        channel=FakeChannel(10),
        attachments=(attachment,),
    )

    result = await runtime.handle_message(message)

    assert result.status == "skipped"
    assert result.reason == "ignored_channel"
    assert attachment.read_count == 0


@pytest.mark.asyncio
async def test_runtime_skips_trusted_roles_before_download(tmp_path, make_app_config):
    store = _store(tmp_path)
    app_config = _app_config(make_app_config(), production=True)
    runtime = AntiscamRuntime(
        app_config=app_config,
        store=store,
        ocr_engine=FakeOcr(),
        qr_engine=FakeQr(),
        trusted_role_ids={7},
    )
    attachment = FakeAttachment(_png())
    guild = FakeGuild(channels=(FakeChannel(50),))
    message = FakeMessage(
        guild=guild,
        channel=FakeChannel(10),
        author=FakeAuthor(roles=(7,)),
        attachments=(attachment,),
    )

    result = await runtime.handle_message(message)

    assert result.status == "skipped"
    assert result.reason == "trusted_role"
    assert attachment.read_count == 0


@pytest.mark.asyncio
async def test_runtime_skips_config_trusted_roles_before_download(
    tmp_path,
    make_app_config,
):
    store = _store(tmp_path)
    app_config = _app_config(
        replace(make_app_config(), trusted_role_ids=frozenset({7})),
        production=True,
    )
    runtime = AntiscamRuntime(
        app_config=app_config,
        store=store,
        ocr_engine=FakeOcr(),
        qr_engine=FakeQr(),
    )
    attachment = FakeAttachment(_png())
    guild = FakeGuild(channels=(FakeChannel(50),))
    message = FakeMessage(
        guild=guild,
        channel=FakeChannel(10),
        author=FakeAuthor(roles=(7,)),
        attachments=(attachment,),
    )

    result = await runtime.handle_message(message)

    assert result.status == "skipped"
    assert result.reason == "trusted_role"
    assert attachment.read_count == 0


@pytest.mark.asyncio
async def test_runtime_blocks_preflight_failed_guild_before_download(
    tmp_path,
    make_app_config,
):
    store = _store(tmp_path)
    app_config = _app_config(make_app_config(), production=True)
    runtime = AntiscamRuntime(
        app_config=app_config,
        store=store,
        ocr_engine=FakeOcr(),
        qr_engine=FakeQr(),
    )
    runtime.set_preflight_result(1, ("log channel write access is required",))
    attachment = FakeAttachment(_png())
    guild = FakeGuild(channels=(FakeChannel(50),))
    message = FakeMessage(
        guild=guild,
        channel=FakeChannel(10),
        attachments=(attachment,),
    )

    result = await runtime.handle_message(message)

    assert result.status == "blocked"
    assert result.reason == "preflight_failed"
    assert attachment.read_count == 0


@pytest.mark.asyncio
async def test_runtime_rejects_bad_attachment_metadata_before_download(
    tmp_path,
    make_app_config,
):
    store = _store(tmp_path)
    app_config = _app_config(make_app_config(), production=True)
    runtime = AntiscamRuntime(
        app_config=app_config,
        store=store,
        ocr_engine=FakeOcr(),
        qr_engine=FakeQr(),
    )
    attachment = FakeAttachment(b"not image", filename="payload.txt", content_type="text/plain")
    guild = FakeGuild(channels=(FakeChannel(50),))
    message = FakeMessage(
        guild=guild,
        channel=FakeChannel(10),
        attachments=(attachment,),
    )

    result = await runtime.handle_message(message)

    assert result.status == "skipped"
    assert result.reason == "no_eligible_attachments"
    assert attachment.read_count == 0


@pytest.mark.asyncio
async def test_runtime_logs_same_link_message_across_channels_without_attachments(
    tmp_path,
    make_app_config,
):
    store = _store(tmp_path)
    app_config = _app_config(make_app_config(), production=True, ocr_enabled=False)
    runtime = AntiscamRuntime(
        app_config=app_config,
        store=store,
        ocr_engine=None,
        qr_engine=FakeQr(),
        now=lambda: 100,
    )
    log = FakeChannel(50)
    guild = FakeGuild(channels=(log,))
    content = "Claim now https://example.com/drop"

    first = await runtime.handle_message(
        FakeMessage(guild=guild, channel=FakeChannel(10), content=content)
    )
    second = await runtime.handle_message(
        FakeMessage(guild=guild, channel=FakeChannel(11), content=content)
    )
    third_message = FakeMessage(guild=guild, channel=FakeChannel(12), content=content)
    third = await runtime.handle_message(third_message)

    assert first.status == "skipped"
    assert second.status == "skipped"
    assert third.status == "processed"
    assert third.decisions[0].action == "log"
    assert third_message.deleted is False
    assert guild.banned == []
    assert len(log.payloads) == 1
    evidence = store.get_evidence(third.evidence_ids[0])
    assert evidence["action"] == "log"
    assert "burst_same_content_link_or_attachment_three_channels" in evidence["reason"]


@pytest.mark.asyncio
async def test_runtime_message_burst_with_attachment_is_log_only_without_content_gate(
    tmp_path,
    make_app_config,
):
    store = _store(tmp_path)
    app_config = _app_config(make_app_config(), production=True, ocr_enabled=False)
    runtime = AntiscamRuntime(
        app_config=app_config,
        store=store,
        ocr_engine=None,
        qr_engine=FakeQr(),
        now=lambda: 100,
    )
    log = FakeChannel(50)
    guild = FakeGuild(channels=(log,))
    content = "same caption"

    for channel_id in (10, 11):
        await runtime.handle_message(
            FakeMessage(
                guild=guild,
                channel=FakeChannel(channel_id),
                attachments=(FakeAttachment(_png()),),
                content=content,
            )
        )
    third_message = FakeMessage(
        guild=guild,
        channel=FakeChannel(12),
        attachments=(FakeAttachment(_png()),),
        content=content,
    )
    result = await runtime.handle_message(third_message)

    assert result.status == "processed"
    assert result.decisions[0].action == "log"
    assert "insufficient_content_signals" in result.decisions[0].gate_reasons
    assert third_message.deleted is False
    assert guild.banned == []
    assert len(log.payloads) == 1


@pytest.mark.asyncio
async def test_runtime_message_burst_falls_back_when_attachment_decode_fails(
    tmp_path,
    make_app_config,
):
    store = _store(tmp_path)
    app_config = _app_config(make_app_config(), production=True, ocr_enabled=False)
    runtime = AntiscamRuntime(
        app_config=app_config,
        store=store,
        ocr_engine=None,
        qr_engine=FakeQr(),
        now=lambda: 100,
    )
    log = FakeChannel(50)
    guild = FakeGuild(channels=(log,))
    content = "same caption"

    for channel_id in (10, 11):
        await runtime.handle_message(
            FakeMessage(
                guild=guild,
                channel=FakeChannel(channel_id),
                attachments=(FakeAttachment(b"not image"),),
                content=content,
            )
        )
    result = await runtime.handle_message(
        FakeMessage(
            guild=guild,
            channel=FakeChannel(12),
            attachments=(FakeAttachment(b"not image"),),
            content=content,
        )
    )

    assert result.status == "processed"
    assert result.decisions[0].action == "log"
    assert len(log.payloads) == 1
    evidence = store.get_evidence(result.evidence_ids[0])
    assert "burst_same_content_link_or_attachment_three_channels" in evidence["reason"]


def _store(tmp_path):
    store = Store(tmp_path / "bot.sqlite")
    store.migrate()
    return store


def _app_config(
    config: AppConfig,
    *,
    production=False,
    quarantine=False,
    default_mode=GuildMode.PRODUCTION,
    ocr_enabled=True,
) -> AppConfig:
    if quarantine:
        default_mode = GuildMode.QUARANTINE
    return replace(
        config,
        default_mode=default_mode,
        production_guild_ids=frozenset({1} if production else set()),
        quarantine_allowed_guild_ids=frozenset({1} if quarantine else set()),
        config_admin_user_ids=frozenset({42}),
        mod_log_channel_id=50,
        quarantine_channel_id=60,
        ocr=OcrConfig(enabled=ocr_enabled),
    )
