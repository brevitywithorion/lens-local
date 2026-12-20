"""End-to-end CLI tests for lens-local."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from lens_local.cli import main

ROOT = Path(__file__).resolve().parent.parent
SAMPLES = ROOT / "sample_photos"


@pytest.fixture()
def db(tmp_path: Path) -> Path:
    return tmp_path / "cli.db"


def test_connectors_command(capsys: pytest.CaptureFixture) -> None:
    assert main(["connectors"]) == 0
    out = capsys.readouterr().out
    for name in ("local", "apple-photos", "dropbox", "google-drive", "google-photos"):
        assert name in out
    assert main(["connectors", "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert len(data) == 5
    assert data[2]["requires_auth"] is True


def test_index_incremental_search_status(db: Path, capsys: pytest.CaptureFixture) -> None:
    assert main(["index", "--source", "local", "--path", str(SAMPLES), "--profile", "mock", "--db", str(db), "--json"]) == 0
    first = json.loads(capsys.readouterr().out)
    assert first["indexed"] == 8 and first["skipped"] == 0

    assert main(["index", "--source", "local", "--path", str(SAMPLES), "--profile", "mock", "--db", str(db), "--json"]) == 0
    second = json.loads(capsys.readouterr().out)
    assert second["indexed"] == 0 and second["skipped"] == 8

    assert main(["index", "--source", "local", "--path", str(SAMPLES), "--profile", "mock", "--db", str(db)]) == 0
    assert "skipped 8 unchanged" in capsys.readouterr().out

    # Search without --profile uses the recorded mock profile.
    assert main(["search", "sunset ocean", "--db", str(db), "--json"]) == 0
    res = json.loads(capsys.readouterr().out)
    assert res["profile"] == "mock"
    assert res["results"][0]["display_name"] == "sunset_ocean.png"
    assert "score" in res["results"][0] and "local_path" in res["results"][0]

    assert main(["search", "yellow school bus", "--top-k", "3", "--db", str(db)]) == 0
    lines = capsys.readouterr().out.strip().splitlines()
    assert "yellow_school_bus.png" in lines[2]

    assert main(["search", "sunset ocean", "--source", "dropbox", "--db", str(db), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["results"] == []

    assert main(["status", "--db", str(db), "--json"]) == 0
    status = json.loads(capsys.readouterr().out)
    assert status["total_photos"] == 8
    assert status["profile"] == "mock"
    assert status["by_source"] == {"local": 8}

    assert main(["status", "--db", str(db)]) == 0
    assert "Photos: 8" in capsys.readouterr().out


def test_search_profile_mismatch_exits_nonzero(db: Path, capsys: pytest.CaptureFixture) -> None:
    assert main(["index", "--source", "local", "--path", str(SAMPLES), "--profile", "mock", "--db", str(db)]) == 0
    capsys.readouterr()
    assert main(["search", "sunset ocean", "--profile", "fast", "--db", str(db)]) == 2
    err = capsys.readouterr().err
    assert "profile mismatch" in err
    assert "'mock'" in err
    assert main(["search", "sunset ocean", "--profile", "mock", "--db", str(db)]) == 0


def test_index_profile_mismatch_and_rebuild(db: Path, capsys: pytest.CaptureFixture) -> None:
    assert main(["index", "--source", "local", "--path", str(SAMPLES), "--profile", "mock", "--db", str(db)]) == 0
    capsys.readouterr()
    assert main(["index", "--source", "local", "--path", str(SAMPLES), "--profile", "fast", "--db", str(db)]) == 2
    assert "profile mismatch" in capsys.readouterr().err
    # --rebuild clears the index; the mismatch check is skipped and the mock profile rebuilds cleanly.
    assert main(["index", "--source", "local", "--path", str(SAMPLES), "--profile", "mock", "--db", str(db), "--rebuild", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["indexed"] == 8


def test_search_missing_index(db: Path, capsys: pytest.CaptureFixture) -> None:
    assert main(["search", "anything", "--db", str(db)]) == 2
    assert "no index found" in capsys.readouterr().err


def test_index_missing_path(db: Path, capsys: pytest.CaptureFixture) -> None:
    assert main(["index", "--source", "local", "--db", str(db), "--profile", "mock"]) == 1
    assert "--path" in capsys.readouterr().err


def test_takeout_and_apple_via_cli(db: Path, tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    assert main(["index", "--source", "google-photos", "--takeout-path", str(SAMPLES), "--profile", "mock", "--db", str(db), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["indexed"] == 8
    lib = tmp_path / "Photos Library.photoslibrary" / "originals" / "0"
    lib.mkdir(parents=True)
    (lib / "IMG_1.png").write_bytes((SAMPLES / "blue_coffee_mug.png").read_bytes())
    assert main(["index", "--source", "apple-photos", "--path", str(tmp_path / "Photos Library.photoslibrary"), "--profile", "mock", "--db", str(db), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["indexed"] == 1


def test_auth_status_and_revoke(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    store = tmp_path / "tokens.json"
    from lens_local.oauth import TokenStore

    assert main(["auth", "dropbox", "--status", "--token-store", str(store), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["authorized"] is False
    TokenStore(store).save("dropbox", {"access_token": "secret-value", "refresh_token": "r"})
    assert main(["auth", "dropbox", "--status", "--token-store", str(store), "--json"]) == 0
    out = capsys.readouterr().out
    status = json.loads(out)
    assert status["authorized"] is True and status["has_refresh_token"] is True
    assert "secret-value" not in out
    assert main(["auth", "dropbox", "--revoke", "--token-store", str(store), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["revoked"] is True
    assert main(["auth", "local", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["requires_auth"] is False


def test_console_script_entrypoint(db: Path) -> None:
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"))
    proc = subprocess.run(
        [sys.executable, "-m", "lens_local.cli", "connectors", "--json"],
        capture_output=True, text=True, env=env, cwd=ROOT,
    )
    assert proc.returncode == 0, proc.stderr
    assert len(json.loads(proc.stdout)) == 5
