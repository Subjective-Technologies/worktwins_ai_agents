"""The live session: a member's verified Firebase ID token, handed over by DevAgents.

DevAgents writes ``<data>/session/session.json`` (mode 600) whenever a member's
request passes its user id + Firebase token + company name check, and only when
the new token outlasts the stored one. This server keeps no long-lived
credential: WorkFootPrints are submitted only while that token is still valid
(at most an hour). The semantizer itself checks that the person is a
collaborator of the company. An expired file is removed.
"""

from __future__ import annotations

import base64
import json
import time
from datetime import datetime, timezone

from .settings import Settings

MIN_REMAINING_SECONDS = 120


class NoLiveSession(Exception):
    """Nobody has used DevAgents through the dashboard within the last hour."""


def jwt_claims(token: str) -> dict:
    """Claims of an ID token, unverified (DevAgents verified it; the semantizer verifies it again)."""
    try:
        payload = token.split(".")[1]
        payload += "=" * (-len(payload) % 4)
        claims = json.loads(base64.urlsafe_b64decode(payload))
        return claims if isinstance(claims, dict) else {}
    except (IndexError, ValueError):
        return {}


class LiveSession:
    def __init__(self, settings: Settings):
        self.settings = settings

    def read(self) -> dict | None:
        """The session while it has at least two minutes left, else None (and an expired file is removed)."""
        path = self.settings.session_file
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if not isinstance(data, dict):
            return None
        token = str(data.get("id_token") or "")
        try:
            expires = float(data.get("expires_at") or 0)
        except (TypeError, ValueError):
            expires = 0.0
        if expires <= time.time():
            self.forget()
            return None
        if not token or expires - time.time() < MIN_REMAINING_SECONDS:
            return None
        if jwt_claims(token).get("sub") != data.get("user_id"):
            return None
        return data

    def id_token(self) -> str:
        data = self.read()
        if not data:
            raise NoLiveSession("No live session: WorkFootPrints are submitted while a collaborator "
                                "uses this company server's DevAgents through the dashboard.")
        return str(data["id_token"])

    def token_or_none(self) -> str | None:
        data = self.read()
        return str(data["id_token"]) if data else None

    def forget(self) -> None:
        try:
            self.settings.session_file.unlink()
        except OSError:
            pass

    def describe(self) -> dict:
        data = self.read()
        if not data:
            return {"live": False}
        expires = float(data["expires_at"])
        return {"live": True, "user_id": data.get("user_id") or "",
                "email": jwt_claims(str(data["id_token"])).get("email") or "",
                "expires_at": datetime.fromtimestamp(expires, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "minutes_left": int((expires - time.time()) // 60)}
