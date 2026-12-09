"""Settings. Nothing to configure on a standard company server.

Defaults follow the company server layout:

    /subjective/services/worktwins_ai_agents        this code (git checkout, .venv)
    /subjective/data/worktwins_ai_agents            its data (state): WORKTWINS_AI_AGENTS_STATE
      config.env                                    optional overrides (KEY=VALUE, no secrets)
      session/session.json                          live session written by DevAgents
      hf/  ai_users.json  ai_<id>/                  MiniLM, AI user list, per AI user state

The company id is COORDINATION_COMPANY_ID from the DevAgents env
(/etc/subjective-devagents-fastapi.env), which also holds the CLIProxy client key.
Process environment wins over config.env, which wins over the defaults.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path

BUNDLE_ROOT = Path(__file__).resolve().parent.parent
DATASOURCE_NAME = "subjective_aiagentsubjectivesnapshotdatasource_datasource"
DEFAULT_STATE = "/subjective/data/worktwins_ai_agents"
DEVAGENTS_ENV = "/etc/subjective-devagents-fastapi.env"
COMPANY_ID = re.compile(r"^company_[A-Za-z0-9]{1,64}$")


@dataclass(frozen=True)
class Settings:
    company_id: str
    state_root: Path
    users_gateway_url: str
    semantizer_url: str
    devagents_home: str
    workfootprint_dir: Path
    plugin_dir: Path
    cliproxy_env_file: str
    window_minutes: int
    footprint_interval_minutes: int
    directory_refresh_minutes: int
    backfill_since: str

    @property
    def session_file(self) -> Path:
        return self.state_root / "session" / "session.json"

    @property
    def directory_file(self) -> Path:
        return self.state_root / "ai_users.json"

    @property
    def hf_home(self) -> Path:
        return self.state_root / "hf"

    def user_dir(self, user_id: str) -> Path:
        return self.state_root / user_id


def read_env_file(path: Path | str) -> dict:
    """KEY=VALUE lines; comments, blanks and unreadable files are skipped. Values are not printed."""
    values = {}
    try:
        text = Path(path).read_text(encoding="utf-8")
    except OSError:
        return values
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
            value = value[1:-1]
        values[key.strip()] = value
    return values


def _int(value: str, default: int) -> int:
    try:
        return max(1, int(value or default))
    except ValueError:
        return default


def load(environ=None) -> Settings:
    env = dict(os.environ if environ is None else environ)
    state = Path((env.get("WORKTWINS_AI_AGENTS_STATE") or "").strip() or DEFAULT_STATE)
    merged = {**read_env_file(state / "config.env"), **{k: v for k, v in env.items() if str(v).strip()}}
    get = lambda name, default="": (merged.get(name) or "").strip() or default  # noqa: E731
    devagents_env_file = get("CLIPROXY_ENV_FILE", DEVAGENTS_ENV)
    devagents_env = read_env_file(devagents_env_file)
    company = get("WORKTWINS_COMPANY_ID") or (devagents_env.get("COORDINATION_COMPANY_ID") or "").strip()
    if not COMPANY_ID.match(company):
        raise SystemExit(f"No company id: set COORDINATION_COMPANY_ID in {devagents_env_file} "
                         f"(company_setup.sh) or WORKTWINS_COMPANY_ID in {state / 'config.env'}.")
    return Settings(
        company_id=company,
        state_root=state,
        users_gateway_url=get("WORKTWINS_USERS_GATEWAY_URL",
                              "https://subjective-api-gateway.subjectivetechnologies.com/gateway/v1/users").rstrip("/"),
        semantizer_url=get("SEMANTIZER_URL", "https://semantizer.worktwins.com").rstrip("/"),
        devagents_home=get("SUBJECTIVE_DEVAGENTS_HOME",
                           (devagents_env.get("SUBJECTIVE_CHAT_HOME") or "").strip() or "/home/subjective/.subjective_chat"),
        workfootprint_dir=Path(get("WORKFOOTPRINT_DIR", str(BUNDLE_ROOT / "subjective_workfootprint"))),
        plugin_dir=Path(get("WORKTWINS_AI_AGENTS_PLUGIN", str(BUNDLE_ROOT / "plugins" / DATASOURCE_NAME))),
        cliproxy_env_file=devagents_env_file,
        window_minutes=_int(get("WORKTWINS_WINDOW_MINUTES"), 10),
        footprint_interval_minutes=_int(get("WORKTWINS_FOOTPRINT_INTERVAL_MINUTES"), 60),
        directory_refresh_minutes=_int(get("WORKTWINS_DIRECTORY_REFRESH_MINUTES"), 30),
        backfill_since=get("WORKTWINS_BACKFILL_SINCE"),
    )
