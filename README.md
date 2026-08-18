# Mrs. Beats

Mrs. Beats is a Discord moderation bot for recycled crypto-giveaway image spam.
She checks QR codes, image similarity, cross-channel bursts, and optional OCR—because
apparently putting Elon Musk next to a Bitcoin logo is still a business model.

Mrs. Beats is deliberately cautious. Unknown guilds stay in `log_only`, destructive
modes require explicit guild allowlists, and evidence plus moderator logs come before
delete or ban attempts. Missing log channels mean no destructive action. She has
standards.

## Development

Requires Python 3.12+ and the zbar shared library (`libzbar0` on Debian/Ubuntu).
The Docker image includes both. OCR is disabled by default and is not included in
the default image.

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -e ".[dev]" -c constraints.txt
python -m pytest -q
```

Defaults live in `config/defaults.toml`. Keep real credentials in an uncommitted
`.env`; `.env.example` is the deliberately useless template.

## Run

```bash
cp .env.example .env
# Set DISCORD_TOKEN, then configure guild allowlists and the
# mod-log/quarantine channel IDs in config/defaults.toml.
docker compose up -d --build
```

Start in `log_only`. Earn your way to `quarantine` or `production` by reviewing the
evidence first. Moderation by vibes is how innocent messages disappear.

OCR is opt-in and hungry; give it at least 2 vCPU and 4 GB RAM. SQLite uses WAL, so
stop the service or take a filesystem snapshot and back up `/data/antiscam.sqlite*`
before upgrades.
