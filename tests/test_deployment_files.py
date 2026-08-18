from pathlib import Path


def test_compose_has_required_runtime_controls():
    compose = Path("docker-compose.yml").read_text()
    assert "restart: unless-stopped" in compose
    assert "healthcheck:" in compose
    assert "logging:" in compose
    assert "antiscam-data:" in compose
    assert "antiscam-logs:" in compose
    assert "antiscam-models:" in compose
    assert "read_only: true" in compose
    assert "tmpfs:" in compose


def test_env_example_does_not_commit_real_token():
    env = Path(".env.example").read_text()
    assert "DISCORD_TOKEN=" in env
    assert "Bot " not in env
    assert "mfa." not in env


def test_dockerfile_copies_config_and_uses_non_root_user():
    dockerfile = Path("Dockerfile").read_text()
    assert "COPY config ./config" in dockerfile
    assert "USER antiscam" in dockerfile
    assert "pip install --no-cache-dir" in dockerfile


def test_readme_documents_runtime_sizing_and_backups():
    readme = Path("README.md").read_text()
    assert "2 vCPU" in readme
    assert "4 GB RAM" in readme
    assert "/data/antiscam.sqlite*" in readme
    assert "WAL" in readme
