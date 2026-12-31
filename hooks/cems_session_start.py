#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["httpx"]
# ///

"""
CEMS SessionStart Hook - Profile + Foundation Injection

Injects user context at session start:
1. User preferences and guidelines (via /api/memory/profile)
2. Foundation guidelines (via /api/memory/foundation, cached 15min)

Configuration:
  CEMS_API_URL - CEMS server URL (required)
  CEMS_API_KEY - Your CEMS API key (required)
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).parent))
from utils.credentials import CEMSClient
from utils.hook_logger import log_hook_event
from utils.project import get_project_id


def fetch_profile(client: CEMSClient, project: str | None = None, token_budget: int = 2500) -> dict:
    """Fetch profile context from CEMS /api/memory/profile endpoint."""
    try:
        params = {"token_budget": str(token_budget)}
        if project:
            params["project"] = project

        response = client.get("/api/memory/profile", params=params, timeout=8.0)

        if response.status_code == 200:
            return response.json()
        return {}
    except (httpx.RequestError, httpx.TimeoutException, json.JSONDecodeError) as e:
        print(f"CEMS profile fetch error: {e}", file=sys.stderr)
        return {}


# =============================================================================
# Foundation Guidelines Cache
# =============================================================================

FOUNDATION_CACHE_DIR = Path.home() / ".cems" / "cache" / "foundation"
FOUNDATION_CACHE_TTL = 900  # 15 minutes


def _get_foundation_cache_path(project: str | None) -> Path:
    """Get cache file path for foundation guidelines."""
    FOUNDATION_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    if project:
        safe_name = project.replace("/", "_").replace("\\", "_")
        return FOUNDATION_CACHE_DIR / f"{safe_name}.json"
    return FOUNDATION_CACHE_DIR / "global.json"


def fetch_foundation(client: CEMSClient, project: str | None = None) -> list[dict]:
    """Fetch foundation guidelines from CEMS, with local cache."""
    import time

    cache_path = _get_foundation_cache_path(project)

    # Return cached if fresh
    if cache_path.exists():
        try:
            mtime = cache_path.stat().st_mtime
            if time.time() - mtime < FOUNDATION_CACHE_TTL:
                return json.loads(cache_path.read_text())
        except (OSError, json.JSONDecodeError):
            pass

    # Fetch from API
    try:
        url = "/api/memory/foundation"
        if project:
            url += f"?project={project}"

        response = client.get(url)

        if response.status_code != 200:
            # On error, return stale cache if available
            if cache_path.exists():
                try:
                    return json.loads(cache_path.read_text())
                except (OSError, json.JSONDecodeError):
                    pass
            return []

        data = response.json()
        guidelines = data.get("guidelines", [])

        # Write cache (even if empty — avoids re-fetching when no guidelines exist)
        try:
            cache_path.write_text(json.dumps(guidelines, indent=2))
        except OSError:
            pass

        return guidelines

    except (httpx.RequestError, httpx.TimeoutException, json.JSONDecodeError):
        # On network error, return stale cache if available
        if cache_path.exists():
            try:
                return json.loads(cache_path.read_text())
            except (OSError, json.JSONDecodeError):
                pass
        return []


def format_foundation(guidelines: list[dict]) -> str:
    """Format foundation guidelines for context injection."""
    if not guidelines:
        return ""
    lines = []
    for g in guidelines:
        content = g.get("content", "")
        if content:
            lines.append(f"- {content}")
    if not lines:
        return ""
    return "## Foundation Guidelines\n" + "\n".join(lines)


AUTO_UPDATE_INTERVAL = 300  # 5 minutes — background no-op if already latest


def _repair_command() -> list[str] | None:
    """Return the reinstall command if an update was killed halfway, else None.

    A killed `uv tool install` leaves links in ~/.local/bin that point at
    nothing, or only some of the links. After a real uninstall they are all
    gone, so CEMS stays removed.
    The killed run may have been a version change, so the hooks are redeployed too.
    """
    import shutil

    # ponytail: uv's default bin dir only, add `uv tool dir --bin` if someone moves it
    bin_dir = Path.home() / ".local" / "bin"
    links = [bin_dir / name for name in ("cems", "cems-mcp", "cems-observer", "cems-server")]
    uv = shutil.which("uv")
    if uv and any(link.is_symlink() for link in links) and not all(link.exists() for link in links):
        script = (
            '"$1" tool install "cems @ git+https://github.com/chocksy/cems.git" --force'
            ' && "$2" update --hooks >/dev/null 2>&1'
        )
        return ["/bin/sh", "-c", script, "sh", uv, str(links[0])]
    return None


def _maybe_auto_update() -> None:
    """Check if CEMS should auto-update (every 5min, background, non-blocking).

    Checks ~/.cems/.last_update_check timestamp. If older than 5min,
    spawns `cems update` in the background. Respects CEMS_AUTO_UPDATE=0.
    If a killed update left the install broken, reinstalls it instead.
    """
    import shutil
    import time

    # Check if auto-update is disabled
    auto_update = os.environ.get("CEMS_AUTO_UPDATE", "").strip()
    if auto_update == "0":
        return

    # Also check credentials file for the setting
    if not auto_update:
        creds_file = Path.home() / ".cems" / "credentials"
        try:
            if creds_file.exists():
                for line in creds_file.read_text().splitlines():
                    line = line.strip()
                    if line.startswith("CEMS_AUTO_UPDATE="):
                        val = line.partition("=")[2].strip().strip("'\"")
                        if val == "0":
                            return
        except OSError:
            pass

    marker = Path.home() / ".cems" / ".last_update_check"
    now = time.time()

    # Check if we updated recently
    try:
        if marker.exists():
            last_check = marker.stat().st_mtime
            if now - last_check < AUTO_UPDATE_INTERVAL:
                return  # Too soon
    except OSError:
        pass

    # Touch the marker BEFORE updating (prevents concurrent updates)
    try:
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.write_text(str(int(now)))
    except OSError:
        return

    # Run from home: in a project with its own .cems/credentials, the hook redeploy
    # would rewrite that file and skip the global hooks.
    home = Path.home()

    repair = _repair_command()
    if repair:
        with (marker.parent / "update.log").open("a") as log:
            log.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())}] REPAIR: commands missing, reinstalling\n")
            log.flush()
            subprocess.Popen(repair, cwd=home, stdout=log, stderr=log, start_new_session=True)
        return

    # Find cems binary
    cems_bin = shutil.which("cems")
    if not cems_bin:
        return

    # Spawn update in background (completely detached, fire-and-forget)
    try:
        subprocess.Popen(
            [cems_bin, "update"],
            cwd=home,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
    except OSError:
        pass


def main():
    try:
        input_data = json.load(sys.stdin)
        session_id = input_data.get("session_id", "")
        source = input_data.get("source", "startup")
        is_background_agent = input_data.get("is_background_agent", False)
        cwd = input_data.get("cwd", "")

        log_hook_event("SessionStart", session_id, {
            "source": source,
            "is_background_agent": is_background_agent,
        }, input_data=input_data)

        # Skip for background agents and resume (avoid redundant injection)
        if is_background_agent or source == "resume":
            sys.exit(0)

        # Resolve credentials using CWD (per-project or global)
        client = CEMSClient.from_cwd(cwd)

        # Skip if CEMS is not configured
        if not client:
            sys.exit(0)

        # Auto-update check (background, non-blocking)
        try:
            _maybe_auto_update()
        except Exception:
            pass  # Auto-update is best-effort, never block session start

        # Ensure observer daemon is running (spawns if dead)
        try:
            from utils.observer_manager import ensure_daemon_running
            ensure_daemon_running(force_check=True)
        except Exception:
            pass  # Observer is nice-to-have, never block session start

        project = get_project_id(cwd) if cwd else None
        profile = fetch_profile(client, project)
        foundation = fetch_foundation(client, project)

        context_parts = []

        if profile.get("success") and profile.get("context"):
            context_parts.append(f"""<cems-profile>
{profile['context']}
</cems-profile>""")

        if foundation:
            foundation_text = format_foundation(foundation)
            if foundation_text:
                context_parts.append(f"""<cems-foundation>
{foundation_text}

These are foundational principles. Follow them throughout this session.
</cems-foundation>""")

        if not context_parts:
            sys.exit(0)

        context = "\n\n".join(context_parts)

        # Log what we're injecting (for debug dashboard visibility)
        log_hook_event("SessionStartOutput", session_id, {
            "context_len": len(context),
            "has_profile": bool(profile.get("context")),
            "has_foundation": bool(foundation),
            "context_preview": context[:2000],
        })

        # SessionStart: use hookSpecificOutput for structured injection
        print(json.dumps({
            "hookSpecificOutput": {
                "hookEventName": "SessionStart",
                "additionalContext": context
            }
        }))

    except json.JSONDecodeError:
        sys.exit(0)
    except Exception as e:
        print(f"CEMS SessionStart error: {e}", file=sys.stderr)
        sys.exit(0)


if __name__ == "__main__":
    main()
