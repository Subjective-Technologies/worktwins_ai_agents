"""The company's active AI users, from the user service through the API gateway."""

from __future__ import annotations

import json
import urllib.parse

from .http import HttpError, request_json, write_private
from .settings import Settings

PAGE = 1000


def fetch(settings: Settings, id_token: str) -> list[dict]:
    """Active AI users of the company: user_id, display_name, role_file (no system prompt)."""
    url = f"{settings.users_gateway_url}/companies/{urllib.parse.quote(settings.company_id)}/ai-users"
    users, offset = [], 0
    while True:
        reply = request_json("GET", f"{url}?limit={PAGE}&offset={offset}", token=id_token)
        page = reply.get("results")
        if not isinstance(page, list):
            raise ValueError("unexpected AI user list")
        users += [{"user_id": u["user_id"], "display_name": u.get("display_name") or "",
                   "role_file": u.get("role_file") or ""}
                  for u in page if isinstance(u, dict) and u.get("status") == "active" and u.get("user_id")]
        if len(page) < PAGE:
            return sorted(users, key=lambda u: u["user_id"])
        offset += len(page)


def load(settings: Settings, id_token: str | None) -> tuple[list[dict], str]:
    """Fresh list when the service answers, else the last saved one. Returns (users, source)."""
    if id_token:
        try:
            users = fetch(settings, id_token)
            write_private(settings.directory_file, json.dumps(users, indent=1))
            return users, "user_service"
        except (HttpError, OSError, ValueError, KeyError):
            pass
    try:
        users = json.loads(settings.directory_file.read_text(encoding="utf-8"))
        if isinstance(users, list):
            return users, "cache"
    except (OSError, ValueError):
        pass
    return [], "none"
