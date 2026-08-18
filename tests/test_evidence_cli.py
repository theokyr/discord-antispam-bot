import os
from pathlib import Path
import subprocess
import sys

import pytest

from antiscam_bot.evidence import EvidenceRecord, build_mod_log_payload


def test_mod_log_payload_excludes_full_message_content():
    record = EvidenceRecord(
        evidence_id="ev_1",
        guild_id=10,
        channel_id=20,
        message_id=30,
        user_id=40,
        action="ban_delete_log",
        score=95,
        reasons=["ocr_crypto_giveaway"],
        sha256="a" * 64,
        ocr_snippet="elon musk btc giveaway",
        extracted_urls=["https://musk-gives.example"],
    )

    payload = build_mod_log_payload(record)

    assert payload["title"] == "Antiscam action: ban_delete_log"
    assert "full_message_content" not in payload
    assert payload["fields"]["evidence_id"] == "ev_1"


def test_mod_log_payload_truncates_ocr_and_urls():
    record = EvidenceRecord(
        evidence_id="ev_1",
        guild_id=10,
        channel_id=20,
        message_id=30,
        user_id=40,
        action="quarantine",
        score=95,
        reasons=["ocr_crypto_giveaway"],
        sha256="a" * 64,
        ocr_snippet="x" * 600,
        extracted_urls=[f"https://example{i}.test" for i in range(10)],
    )

    fields = build_mod_log_payload(record)["fields"]

    assert len(fields["ocr_snippet"]) == 500
    assert fields["extracted_urls"].count("\n") == 4
    assert "example5" not in fields["extracted_urls"]


def test_evidence_record_owns_immutable_collection_copies():
    reasons = ["ocr"]
    urls = ["https://musk-gives.example"]
    record = EvidenceRecord(
        evidence_id="ev_1",
        guild_id=10,
        channel_id=20,
        message_id=30,
        user_id=40,
        action="log",
        score=50,
        reasons=reasons,
        sha256="a" * 64,
        extracted_urls=urls,
    )
    reasons.append("mutated")
    urls.append("https://mutated.example")

    assert record.reasons == ("ocr",)
    assert record.extracted_urls == ("https://musk-gives.example",)


@pytest.mark.parametrize("score", [-1, 101, True, 1.5])
def test_evidence_record_rejects_invalid_score(score):
    with pytest.raises(ValueError, match="score"):
        EvidenceRecord(
            evidence_id="ev_1",
            guild_id=10,
            channel_id=20,
            message_id=30,
            user_id=40,
            action="log",
            score=score,
            reasons=[],
            sha256="a" * 64,
        )


def test_cli_fails_for_missing_manifest(tmp_path):
    result = _run_cli(
        "fixtures",
        "--manifest",
        str(tmp_path / "missing.toml"),
    )

    assert result.returncode == 2
    assert "manifest not found" in result.stderr.lower()


def test_cli_health_succeeds_without_discord_token():
    result = _run_cli("health")

    assert result.returncode == 0
    assert "ok" in result.stdout.lower()


def test_cli_validates_default_source_manifest():
    result = _run_cli("fixtures", "--manifest", "fixtures/manifest.toml")

    assert result.returncode == 0
    assert "ok" in result.stdout.lower()
    assert "source=4" in result.stdout
    assert "image=13" in result.stdout


def test_cli_rejects_image_fixture_missing_required_fields(tmp_path):
    manifest = tmp_path / "manifest.toml"
    manifest.write_text(
        """
schema_version = 1

[[fixtures]]
id = "image-one"
label = "scam"
path = "samples/image-one.png"
""",
        encoding="utf-8",
    )

    result = _run_cli("fixtures", "--manifest", str(manifest))

    assert result.returncode == 1
    assert "missing required image fixture field" in result.stderr.lower()
    assert "source_page_url" in result.stderr


def test_cli_rejects_missing_image_fixture_path(tmp_path):
    manifest = tmp_path / "manifest.toml"
    manifest.write_text(
        """
schema_version = 1

[[fixtures]]
id = "image-one"
label = "scam"
path = "samples/image-one.png"
source_page_url = "https://example.com/one"
direct_asset_url = "https://example.com/one.png"
capture_date = "2026-07-05"
capture_method = "manual"
provenance_notes = "test"
redaction_reviewed = true
sha256 = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
phash = "1111111111111111"
dhash = "2222222222222222"
ahash = "3333333333333333"
expected_reasons = ["exact_fixture_match"]
expected_action = "ban_delete_log"
""",
        encoding="utf-8",
    )

    result = _run_cli("fixtures", "--manifest", str(manifest))

    assert result.returncode == 1
    assert "image path not found" in result.stderr.lower()


def _run_cli(*args):
    env = dict(os.environ)
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1] / "src")
    return subprocess.run(
        [sys.executable, "-m", "antiscam_bot.cli", *args],
        check=False,
        capture_output=True,
        text=True,
        env=env,
    )
