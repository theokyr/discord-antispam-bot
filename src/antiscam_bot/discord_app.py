from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
import os
from pathlib import Path
import sys
from typing import Any


_ALLOWED_ACTIONS = frozenset(
    {"none", "log", "quarantine", "ban_delete_log", "delete_log"}
)
_DELETE_ACTIONS = frozenset({"quarantine", "ban_delete_log", "delete_log"})
_BAN_ACTIONS = frozenset({"ban_delete_log"})
_LOG_ACTIONS = frozenset({"log", "quarantine", "ban_delete_log", "delete_log"})
_BAN_REASON = "antiscam high-confidence detection"


@dataclass(frozen=True)
class ActionExecutionResult:
    errors: Iterable[dict[str, str]] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        frozen_errors: tuple[dict[str, str], ...] = tuple(
            dict(error) for error in self.errors
        )
        for error in frozen_errors:
            if set(error) != {"operation", "error"}:
                raise ValueError("action errors must contain operation and error")
            if any(type(value) is not str or not value for value in error.values()):
                raise ValueError("action errors must contain non-empty string values")
        object.__setattr__(self, "errors", frozen_errors)


async def execute_decision(
    action: str,
    *,
    message: Any,
    guild: Any,
    user: Any,
    log_channel: Any,
    payload: dict[str, Any],
) -> ActionExecutionResult:
    if action not in _ALLOWED_ACTIONS:
        raise ValueError(f"unknown action: {action}")

    errors: list[dict[str, str]] = []

    if action in _LOG_ACTIONS:
        try:
            await log_channel.send(**payload)
        except Exception as exc:
            errors.append({"operation": "log", "error": _error_detail(exc)})
            return ActionExecutionResult(errors=tuple(errors))

    if action in _DELETE_ACTIONS:
        try:
            await message.delete()
        except Exception as exc:
            errors.append({"operation": "delete", "error": _error_detail(exc)})
            return ActionExecutionResult(errors=tuple(errors))

    if action in _BAN_ACTIONS:
        try:
            await guild.ban(user, reason=_BAN_REASON)
        except Exception as exc:
            errors.append({"operation": "ban", "error": _error_detail(exc)})

    return ActionExecutionResult(errors=tuple(errors))


def is_config_admin(
    *,
    user_id: int,
    role_ids: Iterable[int],
    has_manage_guild: bool,
    has_administrator: bool = False,
    admin_user_ids: Iterable[int] = (),
    admin_role_ids: Iterable[int] = (),
) -> bool:
    _require_positive_int("user_id", user_id)
    if type(has_manage_guild) is not bool:
        raise ValueError("has_manage_guild must be a bool")
    if type(has_administrator) is not bool:
        raise ValueError("has_administrator must be a bool")

    roles = _freeze_id_set("role_ids", role_ids)
    admin_users = _freeze_id_set("admin_user_ids", admin_user_ids)
    admin_roles = _freeze_id_set("admin_role_ids", admin_role_ids)

    has_permission = has_manage_guild or has_administrator
    return has_permission and (user_id in admin_users or bool(roles & admin_roles))


def main(argv: list[str] | None = None) -> int:
    token = os.environ.get("DISCORD_TOKEN")
    if not token:
        print("DISCORD_TOKEN is required", file=sys.stderr)
        return 2

    try:
        return _run_discord_bot(token)
    except ImportError as exc:
        print(f"discord.py is unavailable: {exc}", file=sys.stderr)
        return 2


def _run_discord_bot(token: str) -> int:
    import discord
    from discord import app_commands

    from antiscam_bot.config import load_defaults
    from antiscam_bot.detectors import BurstTracker
    from antiscam_bot.ocr import PaddleOcrEngine
    from antiscam_bot.preflight import PreflightInput, run_preflight
    from antiscam_bot.qr import QrEngine
    from antiscam_bot.runtime import (
        AntiscamRuntime,
        handle_runtime_config_update,
        resolve_guild_config,
        show_runtime_config,
    )
    from antiscam_bot.store import Store

    config_path = Path(os.environ.get("ANTISCAM_CONFIG_PATH", "config/defaults.toml"))
    db_path = Path(os.environ.get("ANTISCAM_DB_PATH", "data/antiscam.sqlite"))
    app_config = load_defaults(config_path)
    store = Store(db_path)
    store.migrate()
    ocr_engine = PaddleOcrEngine() if app_config.ocr.enabled else None
    qr_engine = QrEngine()
    ocr_ready = _engine_ready("ocr", ocr_engine) if ocr_engine is not None else False
    qr_ready = _engine_ready("qr", qr_engine)
    fixture_manifest_readable = Path("fixtures/manifest.toml").is_file()
    if (app_config.ocr.enabled and not ocr_ready) or not qr_ready or not fixture_manifest_readable:
        print("startup preflight failed", file=sys.stderr)
        return 2

    intents = discord.Intents.default()
    intents.message_content = True
    client = discord.Client(intents=intents)
    tree = app_commands.CommandTree(client)
    runtime = AntiscamRuntime(
        app_config=app_config,
        store=store,
        ocr_engine=ocr_engine,
        qr_engine=qr_engine,
        burst_tracker=BurstTracker(
            window_seconds=app_config.burst.window_seconds,
            channel_count=app_config.burst.channel_count,
            max_hash_distance=app_config.burst.max_hash_distance,
        ),
    )

    @client.event
    async def on_ready() -> None:
        user = getattr(client, "user", None)
        print(f"antiscam bot connected as {user}")
        await tree.sync()
        for guild in getattr(client, "guilds", ()) or ():
            guild_id = getattr(guild, "id", None)
            if type(guild_id) is not int or guild_id <= 0:
                continue
            guild_config = resolve_guild_config(app_config, store, guild_id)
            me = _guild_me(guild, client)
            permissions = getattr(me, "guild_permissions", None)
            has_admin = bool(getattr(permissions, "administrator", False))
            result = run_preflight(
                PreflightInput(
                    guild_id=guild_id,
                    mode=guild_config.mode,
                    has_message_content_intent=bool(
                        getattr(client.intents, "message_content", False),
                    ),
                    can_manage_messages=has_admin
                    or bool(getattr(permissions, "manage_messages", False)),
                    can_ban_members=has_admin
                    or bool(getattr(permissions, "ban_members", False)),
                    can_write_log_channel=_can_send_to_channel(
                        guild,
                        guild_config.mod_log_channel_id,
                        me,
                    ),
                    bot_role_above_targets=_role_hierarchy_ok(guild, me),
                    sqlite_writable=True,
                    ocr_enabled=guild_config.ocr.enabled,
                    ocr_ready=ocr_ready,
                    qr_ready=qr_ready,
                    fixture_manifest_readable=fixture_manifest_readable,
                    can_write_quarantine_channel=_can_send_to_channel(
                        guild,
                        guild_config.quarantine_channel_id,
                        me,
                    ),
                )
            )
            runtime.set_preflight_result(guild_id, result.errors)
            if not result.ok:
                print(
                    f"antiscam preflight blocked guild {guild_id}: "
                    f"{'; '.join(result.errors)}",
                    file=sys.stderr,
                )

    @client.event
    async def on_message(message: Any) -> None:
        await runtime.handle_message(message)

    antispam = app_commands.Group(
        name="antispam",
        description="Runtime antiscam configuration",
    )

    @antispam.command(name="show", description="Show effective antiscam config")
    async def antispam_show(interaction: Any) -> None:
        if interaction.guild_id is None:
            await interaction.response.send_message("guild only", ephemeral=True)
            return
        if not _interaction_is_config_admin(interaction, app_config):
            await interaction.response.send_message("not authorized", ephemeral=True)
            return
        values = show_runtime_config(app_config, store, int(interaction.guild_id))
        lines = [f"{key}: {value}" for key, value in values.items()]
        await interaction.response.send_message("\n".join(lines), ephemeral=True)

    @antispam.command(name="set", description="Update antiscam runtime config")
    @app_commands.describe(
        key="Runtime key, e.g. mode or thresholds.high_score",
        value="New value",
        confirmed="Confirm dangerous runtime changes",
    )
    async def antispam_set(
        interaction: Any,
        key: str,
        value: str,
        confirmed: bool = False,
    ) -> None:
        if interaction.guild_id is None:
            await interaction.response.send_message("guild only", ephemeral=True)
            return
        permissions = getattr(interaction.user, "guild_permissions", None)
        result = handle_runtime_config_update(
            app_config=app_config,
            store=store,
            guild_id=int(interaction.guild_id),
            actor_id=int(interaction.user.id),
            role_ids=[role.id for role in getattr(interaction.user, "roles", ())],
            has_manage_guild=bool(getattr(permissions, "manage_guild", False)),
            has_administrator=bool(getattr(permissions, "administrator", False)),
            key=key,
            value=value,
            confirmed=confirmed,
        )
        detail = f" v{result.version}" if result.version is not None else ""
        await interaction.response.send_message(
            f"{result.message}{detail}",
            ephemeral=True,
        )

    tree.add_command(antispam)

    client.run(token)
    return 0


def _interaction_is_config_admin(interaction: Any, app_config: Any) -> bool:
    permissions = getattr(interaction.user, "guild_permissions", None)
    return is_config_admin(
        user_id=int(interaction.user.id),
        role_ids=[role.id for role in getattr(interaction.user, "roles", ())],
        has_manage_guild=bool(getattr(permissions, "manage_guild", False)),
        has_administrator=bool(getattr(permissions, "administrator", False)),
        admin_user_ids=app_config.config_admin_user_ids,
        admin_role_ids=app_config.config_admin_role_ids,
    )


def _engine_ready(name: str, engine: Any) -> bool:
    try:
        return bool(engine.preflight())
    except Exception as exc:
        print(f"{name} preflight failed: {_error_detail(exc)}", file=sys.stderr)
        return False


def _guild_me(guild: Any, client: Any) -> Any:
    me = getattr(guild, "me", None)
    if me is not None:
        return me
    get_member = getattr(guild, "get_member", None)
    user = getattr(client, "user", None)
    if callable(get_member) and getattr(user, "id", None) is not None:
        member = get_member(user.id)
        if member is not None:
            return member
    return client.user


def _can_send_to_channel(guild: Any, channel_id: int, member: Any) -> bool:
    if channel_id <= 0:
        return False
    get_channel = getattr(guild, "get_channel", None)
    if not callable(get_channel):
        return False
    channel = get_channel(channel_id)
    if channel is None:
        return False
    permissions_for = getattr(channel, "permissions_for", None)
    if not callable(permissions_for):
        return True
    permissions = permissions_for(member)
    return bool(
        getattr(permissions, "send_messages", False)
        or getattr(permissions, "send_messages_in_threads", False)
    )


def _role_hierarchy_ok(guild: Any, member: Any) -> bool:
    default_role = getattr(guild, "default_role", None)
    top_role = getattr(member, "top_role", None)
    if default_role is None or top_role is None:
        return True
    try:
        return bool(top_role > default_role)
    except TypeError:
        return True


def _require_positive_int(name: str, value: int) -> None:
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive int")


def _freeze_id_set(name: str, values: Iterable[int]) -> frozenset[int]:
    frozen = frozenset(values)
    for value in frozen:
        if type(value) is not int or value <= 0:
            raise ValueError(f"{name} must contain positive ints")
    return frozen


def _error_detail(exc: Exception) -> str:
    return str(exc) or exc.__class__.__name__


if __name__ == "__main__":
    raise SystemExit(main())
