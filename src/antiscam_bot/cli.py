from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
import re
import sys
import tomllib
from typing import Any


_IMAGE_REQUIRED_FIELDS = (
    "id",
    "label",
    "path",
    "source_page_url",
    "direct_asset_url",
    "capture_date",
    "capture_method",
    "provenance_notes",
    "redaction_reviewed",
    "sha256",
    "phash",
    "dhash",
    "ahash",
    "expected_reasons",
    "expected_action",
)
_SOURCE_REQUIRED_FIELDS = ("id", "label", "source_page_url", "notes")
_VALID_LABELS = frozenset({"source", "scam", "benign"})
_VALID_ACTIONS = frozenset({"none", "log", "quarantine", "ban_delete_log", "delete_log"})
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_HEX_HASH_RE = re.compile(r"^[0-9a-f]+$")


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command == "health":
        print("ok")
        return 0

    if args.command == "fixtures":
        return _validate_fixture_manifest(Path(args.manifest))

    parser.print_help(sys.stderr)
    return 2


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="antiscam")
    subcommands = parser.add_subparsers(dest="command")

    subcommands.add_parser("health", help="run local health checks")

    fixtures = subcommands.add_parser("fixtures", help="validate fixture manifest")
    fixtures.add_argument(
        "--manifest",
        default="fixtures/manifest.toml",
        help="fixture manifest path",
    )

    return parser


def _validate_fixture_manifest(path: Path) -> int:
    if not path.exists():
        print(f"manifest not found: {path}", file=sys.stderr)
        return 2

    try:
        raw = tomllib.loads(path.read_text(encoding="utf-8"))
        summary = validate_fixture_manifest(raw, manifest_dir=path.parent)
    except ManifestError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    except OSError as exc:
        print(f"failed reading manifest: {exc}", file=sys.stderr)
        return 2
    except tomllib.TOMLDecodeError as exc:
        print(f"invalid manifest toml: {exc}", file=sys.stderr)
        return 1

    print(f"ok fixtures source={summary.source_count} image={summary.image_count}")
    return 0


class ManifestError(ValueError):
    pass


@dataclass(frozen=True)
class ManifestSummary:
    source_count: int
    image_count: int


def validate_fixture_manifest(
    raw: dict[str, Any],
    *,
    manifest_dir: Path = Path("."),
) -> ManifestSummary:
    if raw.get("schema_version") != 1:
        raise ManifestError("schema_version must be 1")

    fixtures = raw.get("fixtures")
    if not isinstance(fixtures, list):
        raise ManifestError("fixtures must be a list")

    ids: set[str] = set()
    sha256_values: dict[str, str] = {}
    phash_values: dict[str, str] = {}
    source_count = 0
    image_count = 0

    for index, fixture in enumerate(fixtures):
        if not isinstance(fixture, dict):
            raise ManifestError(f"fixture {index} must be a table")

        fixture_id = _require_string(fixture, "id", index)
        if fixture_id in ids:
            raise ManifestError(f"duplicate fixture id: {fixture_id}")
        ids.add(fixture_id)

        label = _require_string(fixture, "label", index)
        if label not in _VALID_LABELS:
            raise ManifestError(f"fixture {fixture_id} has invalid label: {label}")

        if label == "source":
            _validate_source_fixture(fixture, fixture_id)
            source_count += 1
        else:
            _validate_image_fixture(
                fixture,
                fixture_id,
                sha256_values,
                phash_values,
                manifest_dir,
            )
            image_count += 1

    return ManifestSummary(source_count=source_count, image_count=image_count)


def _validate_source_fixture(fixture: dict[str, Any], fixture_id: str) -> None:
    _require_fields(fixture, _SOURCE_REQUIRED_FIELDS, fixture_id, "source")
    _require_url(fixture, "source_page_url", fixture_id)
    _require_string(fixture, "notes", fixture_id)


def _validate_image_fixture(
    fixture: dict[str, Any],
    fixture_id: str,
    sha256_values: dict[str, str],
    phash_values: dict[str, str],
    manifest_dir: Path,
) -> None:
    _require_fields(fixture, _IMAGE_REQUIRED_FIELDS, fixture_id, "image")
    _require_reference_url(fixture, "source_page_url", fixture_id)
    _require_reference_url(fixture, "direct_asset_url", fixture_id)
    relative_path = _require_string(fixture, "path", fixture_id)
    _require_string(fixture, "capture_date", fixture_id)
    _require_string(fixture, "capture_method", fixture_id)
    _require_string(fixture, "provenance_notes", fixture_id)
    if fixture.get("redaction_reviewed") is not True:
        raise ManifestError(f"fixture {fixture_id} must set redaction_reviewed = true")
    _require_expected_reasons(fixture, fixture_id)
    _require_expected_action(fixture, fixture_id)

    sha256 = _require_hash(fixture, "sha256", fixture_id, _SHA256_RE)
    phash = _require_hash(fixture, "phash", fixture_id, _HEX_HASH_RE)
    _require_hash(fixture, "dhash", fixture_id, _HEX_HASH_RE)
    _require_hash(fixture, "ahash", fixture_id, _HEX_HASH_RE)

    _check_duplicate_hash("sha256", sha256, fixture_id, sha256_values)
    _check_duplicate_hash("phash", phash, fixture_id, phash_values)
    _validate_image_hashes(
        path=_resolve_fixture_path(manifest_dir, relative_path),
        fixture_id=fixture_id,
        expected={
            "sha256": sha256,
            "phash": phash,
            "dhash": fixture["dhash"].casefold(),
            "ahash": fixture["ahash"].casefold(),
        },
    )


def _require_fields(
    fixture: dict[str, Any],
    required_fields: tuple[str, ...],
    fixture_id: str,
    label: str,
) -> None:
    for field_name in required_fields:
        if field_name not in fixture:
            raise ManifestError(
                f"fixture {fixture_id} missing required {label} fixture field: {field_name}"
            )


def _require_string(fixture: dict[str, Any], key: str, fixture_id: object) -> str:
    value = fixture.get(key)
    if type(value) is not str or not value:
        raise ManifestError(f"fixture {fixture_id} field {key} must be a non-empty string")
    return value


def _require_url(fixture: dict[str, Any], key: str, fixture_id: str) -> str:
    value = _require_string(fixture, key, fixture_id)
    if not value.startswith(("https://", "http://")):
        raise ManifestError(f"fixture {fixture_id} field {key} must be a URL")
    return value


def _require_reference_url(fixture: dict[str, Any], key: str, fixture_id: str) -> str:
    value = _require_string(fixture, key, fixture_id)
    if not value.startswith(("https://", "http://", "generated://")):
        raise ManifestError(f"fixture {fixture_id} field {key} must be a URL")
    return value


def _require_hash(
    fixture: dict[str, Any],
    key: str,
    fixture_id: str,
    pattern: re.Pattern[str],
) -> str:
    value = _require_string(fixture, key, fixture_id).casefold()
    if not pattern.fullmatch(value):
        raise ManifestError(f"fixture {fixture_id} field {key} must be hex")
    return value


def _require_expected_reasons(fixture: dict[str, Any], fixture_id: str) -> None:
    reasons = fixture.get("expected_reasons")
    if not isinstance(reasons, list) or not reasons:
        raise ManifestError(f"fixture {fixture_id} expected_reasons must be a list")
    if any(type(reason) is not str or not reason for reason in reasons):
        raise ManifestError(f"fixture {fixture_id} expected_reasons must contain strings")


def _require_expected_action(fixture: dict[str, Any], fixture_id: str) -> None:
    action = _require_string(fixture, "expected_action", fixture_id)
    if action not in _VALID_ACTIONS:
        raise ManifestError(f"fixture {fixture_id} expected_action is invalid")


def _check_duplicate_hash(
    name: str,
    value: str,
    fixture_id: str,
    seen: dict[str, str],
) -> None:
    existing_id = seen.get(value)
    if existing_id is not None:
        raise ManifestError(
            f"duplicate {name}: fixture {fixture_id} matches fixture {existing_id}"
        )
    seen[value] = fixture_id


def _validate_image_hashes(
    *,
    path: Path,
    fixture_id: str,
    expected: dict[str, str],
) -> None:
    if not path.exists():
        raise ManifestError(f"fixture {fixture_id} image path not found: {path}")

    from antiscam_bot.image_utils import ImageLimitError, analyze_image_bytes

    try:
        analysis = analyze_image_bytes(
            path.read_bytes(),
            max_bytes=32 * 1024 * 1024,
            max_pixels=40_000_000,
        )
    except ImageLimitError as exc:
        raise ManifestError(f"fixture {fixture_id} image is invalid: {exc}") from exc

    actual = {
        "sha256": analysis.sha256,
        "phash": analysis.phash,
        "dhash": analysis.dhash,
        "ahash": analysis.ahash,
    }
    for key, expected_value in expected.items():
        if actual[key] != expected_value:
            raise ManifestError(
                f"fixture {fixture_id} {key} mismatch: {actual[key]} != {expected_value}"
            )


def _resolve_fixture_path(manifest_dir: Path, relative_path: str) -> Path:
    path = Path(relative_path)
    if path.exists():
        return path
    return manifest_dir / relative_path


if __name__ == "__main__":
    raise SystemExit(main())
