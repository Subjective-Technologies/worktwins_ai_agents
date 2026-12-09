"""Server sign-in: one person's Firebase refresh token, stored at mode 600.

The refresh token belongs to a human collaborator of the company. The service
exchanges it for short-lived ID tokens and submits the AI users' WorkFootPrints
with them. If the token stops working, the person signs in again.

Sign-in paths:
- ``login``: prints a dashboard link; the person signs in there with any provider
  and gets a one-time code, which is pasted here and redeemed for the token.
- ``login --refresh-token-stdin``: the refresh token is given by hand (first tests).
"""

from __future__ import annotations

import base64
import json
import time
import urllib.parse
from datetime import datetime, timezone

from .http import HttpError, request_json, write_private
from .settings import Settings

SECURE_TOKEN_URL = "https://securetoken.googleapis.com/v1/token"


class SignInRequired(Exception):
    """No usable sign-in: run `worktwins-ai-agents login`."""


def jwt_claims(token: str) -> dict:
    """Claims of an ID token, unverified (the services that receive it verify it)."""
    try:
        payload = token.split(".")[1]
        payload += "=" * (-len(payload) % 4)
        claims = json.loads(base64.urlsafe_b64decode(payload))
        return claims if isinstance(claims, dict) else {}
    except (IndexError, ValueError):
        return {}


class Session:
    def __init__(self, settings: Settings):
        self.settings = settings
        self._id_token = ""
        self._expires_at = 0.0

    # ---------------------------------------------------------------- storage

    def stored(self) -> dict:
        try:
            data = json.loads(self.settings.credentials_file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return data if isinstance(data, dict) else {}

    def _save(self, data: dict) -> None:
        write_private(self.settings.credentials_file, json.dumps(data))

    # ----------------------------------------------------------------- tokens

    def _exchange(self, refresh_token: str) -> tuple[str, str, float]:
        try:
            reply = request_json("POST", f"{SECURE_TOKEN_URL}?key={urllib.parse.quote(self.settings.firebase_api_key)}",
                                 form={"grant_type": "refresh_token", "refresh_token": refresh_token})
        except HttpError as exc:
            if exc.status in (400, 401, 403):
                raise SignInRequired("The stored sign-in no longer works; sign in again.") from None
            raise
        id_token = reply.get("id_token") or ""
        if not id_token:
            raise SignInRequired("Firebase returned no ID token; sign in again.")
        return id_token, reply.get("refresh_token") or refresh_token, time.time() + float(reply.get("expires_in") or 3600)

    def id_token(self) -> str:
        if self._id_token and self._expires_at > time.time() + 120:
            return self._id_token
        data = self.stored()
        refresh = str(data.get("refresh_token") or "")
        if not refresh:
            raise SignInRequired("Not signed in; run `worktwins-ai-agents login`.")
        id_token, new_refresh, expires = self._exchange(refresh)
        if new_refresh != refresh:  # Firebase may rotate it
            self._save({**data, "refresh_token": new_refresh})
        self._id_token, self._expires_at = id_token, expires
        return id_token

    # ---------------------------------------------------------------- sign-in

    def sign_in_url(self) -> str:
        return f"{self.settings.dashboard_url}/server-sign-in?company_id={urllib.parse.quote(self.settings.company_id)}"

    def redeem_code(self, code: str) -> str:
        """Exchange the dashboard's one-time code for the person's refresh token."""
        try:
            reply = request_json("POST", f"{self.settings.dashboard_url}/api/server-sign-in/redeem",
                                 body={"code": code.strip(), "company_id": self.settings.company_id})
        except HttpError as exc:
            if exc.status == 404:
                raise SignInRequired("The dashboard has no server sign-in page yet; use --refresh-token-stdin.") from None
            raise SignInRequired(f"The code was not accepted (HTTP {exc.status}).") from None
        token = str(reply.get("refresh_token") or "")
        if not token:
            raise SignInRequired("The code was not accepted.")
        return token

    def sign_in(self, refresh_token: str) -> dict:
        """Check the token, check the person is a collaborator of this company, then store it."""
        id_token, new_refresh, expires = self._exchange(refresh_token.strip())
        claims = jwt_claims(id_token)
        uid = str(claims.get("user_id") or claims.get("sub") or "")
        permissions = self.collaborator_permissions(uid, id_token)
        record = {"refresh_token": new_refresh, "user_id": uid, "email": claims.get("email") or "",
                  "company_id": self.settings.company_id,
                  "signed_in_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
        self._save(record)
        self._id_token, self._expires_at = id_token, expires
        return {"user_id": uid, "email": record["email"], "permissions": permissions}

    def collaborator_permissions(self, uid: str, id_token: str) -> list:
        company = self.settings.company_id
        try:
            reply = request_json("GET", f"{self.settings.dashboard_url}/api/worktwins/companies/"
                                        f"{urllib.parse.quote(company)}/my-permissions", token=id_token)
        except HttpError as exc:
            if exc.status in (401, 403, 404):
                raise SignInRequired(f"This account is not a collaborator of {company}.") from None
            raise
        permissions = reply.get("permissions") or []
        if reply.get("user_id") != uid or reply.get("company_id") != company or not permissions:
            raise SignInRequired(f"This account is not a collaborator of {company}.")
        return list(permissions)

    def sign_out(self) -> bool:
        try:
            self.settings.credentials_file.unlink()
            return True
        except FileNotFoundError:
            return False

    def describe(self) -> dict:
        data = self.stored()
        return {"signed_in": bool(data.get("refresh_token")), "user_id": data.get("user_id") or "",
                "email": data.get("email") or "", "signed_in_at": data.get("signed_in_at") or ""}
