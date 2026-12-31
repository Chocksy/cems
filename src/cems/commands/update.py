"""Update command for CEMS CLI.

Pulls the latest version from GitHub and re-installs hooks/skills.

Usage:
    cems update             # Upgrade package + re-deploy hooks/skills
    cems update --hooks     # Only re-deploy hooks/skills (no package upgrade)
"""

import json
import os
import signal
import shutil
import subprocess
import time
from datetime import datetime, timezone
from importlib.metadata import distribution
from importlib.metadata import version as pkg_version
from pathlib import Path

import click

from cems.cli_utils import console

REPO_URL = "https://github.com/chocksy/cems.git"
PACKAGE_SOURCE = f"cems @ git+{REPO_URL}"
COMMANDS = ("cems", "cems-mcp", "cems-observer", "cems-server")
UPDATE_LOG = Path.home() / ".cems" / "update.log"


def _get_current_version() -> str:
    """Get currently installed CEMS version."""
    try:
        return pkg_version("cems")
    except Exception:
        return "unknown"


def _get_installed_version_fresh() -> str:
    """Get version from a fresh process (bypasses importlib cache)."""
    cems_bin = shutil.which("cems")
    if not cems_bin:
        return "unknown"
    try:
        result = subprocess.run(
            [cems_bin, "--version"],
            capture_output=True, text=True, timeout=10,
        )
        # Output is like "cems, version 0.2.0"
        if result.returncode == 0:
            parts = result.stdout.strip().rsplit(" ", 1)
            if len(parts) == 2:
                return parts[1]
    except (subprocess.TimeoutExpired, OSError):
        pass
    return "unknown"


def _log_update(message: str) -> None:
    """Append a line to ~/.cems/update.log."""
    try:
        UPDATE_LOG.parent.mkdir(parents=True, exist_ok=True)
        ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        with UPDATE_LOG.open("a") as f:
            f.write(f"[{ts}] {message}\n")
    except OSError:
        pass


def _is_up_to_date() -> bool:
    """True if every command exists and the installed commit is GitHub's HEAD.

    `uv tool install --force` deletes and rewrites the live install, so a run
    that gets killed leaves no cems-mcp behind. Only do that for a new commit.
    Any doubt returns False, which reinstalls.
    """
    if not all(shutil.which(command) for command in COMMANDS):
        return False
    try:
        direct_url = json.loads(distribution("cems").read_text("direct_url.json") or "{}")
        installed = direct_url.get("vcs_info", {}).get("commit_id")
        result = subprocess.run(
            ["git", "ls-remote", REPO_URL, "HEAD"],
            capture_output=True, text=True, timeout=30,
        )
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return False
    return bool(installed) and result.stdout.split()[:1] == [installed]


def _upgrade_package() -> bool:
    """Run uv tool install to pull latest from GitHub.

    Returns True if upgrade succeeded.
    """
    uv = shutil.which("uv")
    if not uv:
        console.print("[red]uv not found on PATH. Install it: https://docs.astral.sh/uv/[/red]")
        return False

    console.print("Pulling latest from GitHub...")
    result = subprocess.run(
        [uv, "tool", "install", PACKAGE_SOURCE, "--force"],
        capture_output=True,
        text=True,
    )

    if result.returncode != 0:
        msg = result.stderr.strip()
        console.print(f"[red]Upgrade failed:[/red] {msg}")
        _log_update(f"FAILED: {msg[:200]}")
        return False

    return True


def _redeploy_hooks() -> None:
    """Re-run setup to copy latest hooks/skills.

    Reads saved IDE preferences from ~/.cems/install.conf (written by `cems setup`).
    Falls back to filesystem detection for installs that predate install.conf.
    """
    cems_bin = shutil.which("cems")
    if not cems_bin:
        console.print("[yellow]cems not found on PATH — skipping hook re-deploy[/yellow]")
        console.print("Run manually: [cyan]cems setup[/cyan]")
        return

    # Try saved preferences first (written by cems setup)
    from cems.commands.setup import get_install_preferences
    targets = get_install_preferences()

    if not targets:
        # Fallback: detect from filesystem (for old installs without install.conf)
        if (Path.home() / ".claude" / "hooks" / "cems_session_start.py").exists():
            targets.append("claude")
        if (Path.home() / ".cursor" / "hooks" / "cems_session_start.py").exists():
            targets.append("cursor")
        if (Path.home() / ".codex" / "skills" / "recall").exists():
            targets.append("codex")
        # Goose detection: check config.yaml for CEMS block
        goose_cfg = Path.home() / ".config" / "goose" / "config.yaml"
        if goose_cfg.exists():
            try:
                if "cems" in goose_cfg.read_text().lower():
                    targets.append("goose")
            except OSError:
                pass

    if not targets:
        console.print("[yellow]No existing install found — run [cyan]cems setup[/cyan] to configure[/yellow]")
        return

    console.print(f"  Targets: {', '.join(targets)}")

    # Use the NEW cems binary (just installed) to redeploy
    args = [cems_bin, "setup"]
    for target in targets:
        args.append(f"--{target}")

    # Pass existing credentials so setup doesn't prompt
    # Check project credentials first (matches resolve_credentials precedence)
    from cems.shared.credentials import find_project_credentials, parse_credentials_file
    project_creds_path = find_project_credentials(os.getcwd())
    if project_creds_path:
        creds = parse_credentials_file(project_creds_path)
        args.append("--project")
    else:
        creds_file = Path.home() / ".cems" / "credentials"
        creds = {}
        if creds_file.exists():
            for line in creds_file.read_text().splitlines():
                line = line.strip()
                if line.startswith("CEMS_API_URL="):
                    creds["CEMS_API_URL"] = line.partition("=")[2].strip().strip("'\"")
                elif line.startswith("CEMS_API_KEY="):
                    creds["CEMS_API_KEY"] = line.partition("=")[2].strip().strip("'\"")

    if creds.get("CEMS_API_URL"):
        args.extend(["--api-url", creds["CEMS_API_URL"]])
    if creds.get("CEMS_API_KEY"):
        args.extend(["--api-key", creds["CEMS_API_KEY"]])

    result = subprocess.run(args, text=True)
    if result.returncode != 0:
        console.print("[yellow]Hook re-deploy had errors (see above)[/yellow]")


def _restart_daemon() -> None:
    """Stop the observer daemon so it restarts with updated code.

    Uses SIGKILL directly — all daemon state is persisted to disk,
    so force-killing is safe.  The next hook invocation will auto-respawn
    it via ensure_daemon_running().
    """
    pid_file = Path.home() / ".cems" / "observer" / "daemon.pid"
    try:
        if not pid_file.exists():
            return
        pid = int(pid_file.read_text().strip())
        os.kill(pid, signal.SIGKILL)
        time.sleep(0.5)
        pid_file.unlink(missing_ok=True)
        console.print("  Observer daemon stopped (will auto-restart)")
    except (ValueError, ProcessLookupError, PermissionError, OSError):
        pass


def _restart_mcp_processes() -> None:
    """Kill all running cems-mcp processes so they restart with updated code.

    MCP processes are spawned by IDEs (Claude Code, Cursor, Codex) and persist
    across sessions. After an update, they run old code until killed.
    The IDE will respawn them on the next MCP tool call.
    """
    import subprocess as sp

    try:
        result = sp.run(
            ["pgrep", "-f", "cems-mcp"],
            capture_output=True, text=True, timeout=3,
        )
        if result.returncode != 0:
            return

        pids = [int(p.strip()) for p in result.stdout.strip().splitlines() if p.strip()]
        my_pid = os.getpid()
        killed = 0
        for pid in pids:
            if pid == my_pid:
                continue
            try:
                os.kill(pid, signal.SIGKILL)
                killed += 1
            except (ProcessLookupError, PermissionError):
                pass

        if killed:
            console.print(f"  Stopped {killed} MCP process(es) (will auto-restart)")
    except (sp.TimeoutExpired, FileNotFoundError, OSError):
        pass


@click.command("update")
@click.option("--hooks", "hooks_only", is_flag=True, help="Only re-deploy hooks/skills (skip package upgrade)")
def update_cmd(hooks_only: bool) -> None:
    """Update CEMS to the latest version.

    Pulls the latest code from GitHub and re-deploys hooks/skills
    to pick up any changes.

    \b
    Examples:
        cems update             # Full update (package + hooks)
        cems update --hooks     # Re-deploy hooks only (no package upgrade)
    """
    console.print()
    console.print("[bold]CEMS Update[/bold]")
    console.print()

    old_version = _get_current_version()
    version_changed = False

    if not hooks_only:
        console.print(f"Current version: [cyan]{old_version}[/cyan]")
        console.print()

        if not _is_up_to_date() and not _upgrade_package():
            raise click.Abort()

        # Get version from fresh process (importlib cache won't see the new version)
        new_version = _get_installed_version_fresh()
        if new_version != old_version:
            version_changed = True
            console.print(f"[green]Updated: {old_version} -> {new_version}[/green]")
            _log_update(f"Updated {old_version} -> {new_version}")
        else:
            console.print(f"[green]Already on latest ({new_version})[/green]")
            _log_update(f"Already on latest ({new_version})")
        console.print()

    # Re-deploy hooks/skills only if version changed or --hooks flag used
    if hooks_only or version_changed:
        console.print("Re-deploying hooks and skills...")
        _redeploy_hooks()
    else:
        console.print("[dim]Hooks up to date, skipping re-deploy[/dim]")

    # Restart observer daemon and MCP processes so they pick up updated code
    if hooks_only or version_changed:
        _restart_daemon()
        _restart_mcp_processes()

    console.print()
    console.print("[bold green]Update complete![/bold green]")
