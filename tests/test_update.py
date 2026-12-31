"""Tests for the updater: skip needless reinstalls, repair a killed one."""

import importlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "hooks"))

import cems_session_start as hook  # noqa: E402

# `cems.commands` re-exports the click command under the same name as the module
update = importlib.import_module("cems.commands.update")


@pytest.mark.parametrize(
    "head, missing, expected",
    [("abc", None, True), ("def", None, False), ("", None, False), ("abc", "cems-mcp", False)],
)
def test_up_to_date_needs_same_commit_and_all_commands(head, missing, expected):
    dist = MagicMock()
    dist.read_text.return_value = json.dumps({"vcs_info": {"commit_id": "abc"}})
    with patch.object(update, "distribution", return_value=dist), \
         patch.object(update.shutil, "which", side_effect=lambda c: None if c == missing else c), \
         patch.object(update.subprocess, "run", return_value=SimpleNamespace(stdout=f"{head}\tHEAD\n" if head else "")):
        assert update._is_up_to_date() is expected


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.delenv("CEMS_AUTO_UPDATE", raising=False)
    monkeypatch.setattr("shutil.which", lambda c: f"/bin/{c}" if c == "uv" else None)
    (tmp_path / ".local" / "bin").mkdir(parents=True)
    return tmp_path


@pytest.mark.parametrize("target", ["gone", "."])
def test_hook_reinstalls_when_links_are_dangling_or_partly_missing(home, target):
    (home / ".local/bin/cems-mcp").symlink_to(home / target)
    with patch.object(hook.subprocess, "Popen") as popen:
        hook._maybe_auto_update()
    command = popen.call_args.args[0]
    assert command[-2:] == ["/bin/uv", str(home / ".local/bin/cems")]
    assert popen.call_args.kwargs["cwd"] == home
    assert "tool install" in command[2] and "update --hooks" in command[2]
    assert "REPAIR" in (home / ".cems/update.log").read_text()


def test_hook_runs_the_update_from_home(home, monkeypatch):
    monkeypatch.setattr("shutil.which", lambda c: f"/bin/{c}")
    with patch.object(hook.subprocess, "Popen") as popen:
        hook._maybe_auto_update()
    assert popen.call_args.args[0] == ["/bin/cems", "update"]
    assert popen.call_args.kwargs["cwd"] == home


def test_hook_leaves_an_uninstalled_cems_alone(home):
    with patch.object(hook.subprocess, "Popen") as popen:
        hook._maybe_auto_update()
    popen.assert_not_called()
