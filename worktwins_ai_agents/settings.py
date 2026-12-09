"""Settings from the environment (systemd EnvironmentFile=/etc/worktwins-ai-agents.env)."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path

BUNDLE_ROOT = Path(__file__).resolve().parent.parent
DATASOURCE_NAME = "subjective_aiagentsubjectivesnapshotdatasource_datasource"
# Public Firebase web key of the subjectivetechnologies-login project (also in the dashboard's source).
DEFAULT_FIREBASE_API_KEY = "AIzaSyCZSmCqimB7GMjjdSukuX3J-IHVnvANrXs"
COMPANY_ID = re.compile(r"^company_[A-Za-z0-9]{1,64}$")


@dataclass(frozen=True)
class Settings:
    company_id: str
    state_root: Path
    firebase_api_key: str
    dashboard_url: str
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
    def company_dir(self) -> Path:
        return self.state_root / self.company_id

    @property
    def credentials_file(self) -> Path:
        return self.company_dir / "credentials.json"

    @property
    def directory_file(self) -> Path:
        return self.company_dir / "ai_users.json"


def _int(name: str, default: int) -> int:
    try:
        return max(1, int(os.environ.get(name, "") or default))
    except ValueError:
        return default


def load(environ=None) -> Settings:
    env = os.environ if environ is None else environ
    company = (env.get("WORKTWINS_COMPANY_ID") or "").strip()
    if not COMPANY_ID.match(company):
        raise SystemExit("WORKTWINS_COMPANY_ID is not set to a company id (company_...).")
    get = lambda name, default: (env.get(name) or "").strip() or default  # noqa: E731
    return Settings(
        company_id=company,
        state_root=Path(get("WORKTWINS_AI_AGENTS_STATE", "/var/lib/worktwins_ai_agents")),
        firebase_api_key=get("FIREBASE_API_KEY", DEFAULT_FIREBASE_API_KEY),
        dashboard_url=get("WORKTWINS_DASHBOARD_URL", "https://dashboard.worktwins.com").rstrip("/"),
        users_gateway_url=get("WORKTWINS_USERS_GATEWAY_URL",
                              "https://subjective-api-gateway.subjectivetechnologies.com/gateway/v1/users").rstrip("/"),
        semantizer_url=get("SEMANTIZER_URL", "https://semantizer.worktwins.com").rstrip("/"),
        devagents_home=get("SUBJECTIVE_DEVAGENTS_HOME", "/home/subjective/.subjective_chat"),
        workfootprint_dir=Path(get("WORKFOOTPRINT_DIR", str(BUNDLE_ROOT / "subjective_workfootprint"))),
        plugin_dir=Path(get("WORKTWINS_AI_AGENTS_PLUGIN", str(BUNDLE_ROOT / "plugins" / DATASOURCE_NAME))),
        cliproxy_env_file=get("CLIPROXY_ENV_FILE", "/etc/subjective-devagents-fastapi.env"),
        window_minutes=_int("WORKTWINS_WINDOW_MINUTES", 10),
        footprint_interval_minutes=_int("WORKTWINS_FOOTPRINT_INTERVAL_MINUTES", 60),
        directory_refresh_minutes=_int("WORKTWINS_DIRECTORY_REFRESH_MINUTES", 30),
        backfill_since=get("WORKTWINS_BACKFILL_SINCE", ""),
    )
