"""Server bundle: generator wrapper, fallback stories, sign-in storage, AI user list, service config."""

from __future__ import annotations

import hashlib
import json
import math
import threading
from pathlib import Path

import pytest

from worktwins_ai_agents import auth, directory, footprint, service
from worktwins_ai_agents.http import HttpError
from worktwins_ai_agents.settings import load

workfootprint = pytest.importorskip("workfootprint")
from workfootprint import _text as T  # noqa: E402
from workfootprint.generator import WorkFootPrintGenerator as G  # noqa: E402

COMPANY = "company_acme1"


@pytest.fixture
def settings(tmp_path):
    return load({"WORKTWINS_COMPANY_ID": COMPANY, "WORKTWINS_AI_AGENTS_STATE": str(tmp_path / "state"),
                 "WORKTWINS_DASHBOARD_URL": "https://dash.test", "WORKTWINS_USERS_GATEWAY_URL": "https://gw.test/users"})


class FakeEmbedder:
    """Deterministic bag-of-words vectors: similar texts get similar vectors."""

    model_id = "sentence-transformers/all-MiniLM-L6-v2"
    revision = "fake-rev"
    dimensions = 384

    def embed(self, texts):
        out = []
        for text in texts:
            vec = [0.0] * 384
            for token in T.content_tokens(text):
                vec[int(hashlib.sha1(T.stem(token).encode()).hexdigest(), 16) % 384] += 1.0
            norm = math.sqrt(sum(v * v for v in vec)) or 1.0
            out.append([v / norm for v in vec])
        return out


def episode(i, minute, task, summary):
    ts = f"2026-12-07T10:{minute:02d}:00+00:00"
    atom = {"id": f"atom_{i}", "ts_prefix": f"2026_12_07_10_{minute:02d}_00", "ts_iso": ts, "work_relevance": "work",
            "rankable": True, "primary_task": task, "dense_summary": summary, "workflow_stage": "",
            "user_intent": "", "screenshot_path": None, "is_placeholder": False, "is_low_signal": False}
    return {"id": f"ep_{i}", "ts_prefix": atom["ts_prefix"], "ts_iso": ts, "status": "complete", "rankable": True,
            "summary": summary, "primary_workflow": task, "goal": task, "work_relevance": "work",
            "is_placeholder": False, "evidence_quality": {"coherent_window": True}, "atoms": [atom]}


EPISODES = [
    episode(1, 0, "Deploying WebSSH2 terminal", "Deployed the WebSSH2 terminal behind the nginx proxy."),
    episode(2, 5, "Debugging nginx proxy errors", "Fixed the nginx proxy timeout errors for the WebSSH2 terminal."),
    episode(3, 10, "Testing the terminal login", "Ran the terminal login tests against the company server."),
]


# ------------------------------------------------------------------ fallback


def test_fallback_proposals_come_from_the_evidence():
    model = footprint.FallbackStoryModel(T)
    assert model.propose("Deploying WebSSH2 terminal") == ("deployed", "WebSSH2 terminal")
    action, subject = model.propose("Fixed the nginx proxy timeout errors for the WebSSH2 terminal")
    assert (action, subject) == ("debugged", "nginx proxy timeout errors")
    assert model.propose("ok") is None
    answer = json.loads(model.complete("sys", "x\nINPUT_JSON:\n" + json.dumps(
        {"units": [{"ref": "u1", "text": "Deploying WebSSH2 terminal | Deployed the terminal."}]}), 100))
    story = answer["stories"][0]
    assert story["refs"] == ["u1"] and story["narrative_segments"][0] == {"ref": "u1", "quote": "Deploying WebSSH2 terminal"}
    assert story["capabilities"][0]["action"] == "deployed"


def test_fallback_stories_pass_the_generators_own_checks(tmp_path):
    gen = G(llm=footprint.FallbackStoryModel(T), embedder=FakeEmbedder(), output_dir=tmp_path, use_lock=False)
    result = gen.generate(EPISODES, {"as_of": "2026-12-07T12:00:00Z"})
    caps = {(c["action_kind"], c["semantic_subject"]) for c in result["capabilities"]}
    assert result["status"] != "empty" and caps, result["warnings"]
    assert ("deployed", "WebSSH2 terminal") in caps, caps
    body = G.build_submission(G.apply_exclusions(result, []), share_representative_text=False)
    assert body["capability_records"] and body["consent"]["share_representative_text"] is False


class _DownClient:
    def __init__(self):
        self.calls = 0

    def complete(self, system, user, max_new_tokens):
        self.calls += 1
        raise RuntimeError("CLIProxy did not answer")


class _JsonClient:
    def complete(self, system, user, max_new_tokens):
        return footprint.FallbackStoryModel(T).complete(system, user, max_new_tokens)


def _run_generate(tmp_path, monkeypatch, client):
    from workfootprint import _runtime as R

    monkeypatch.setattr(footprint.CLIProxyStoryModel, "from_env", classmethod(lambda cls: cls(client)))
    monkeypatch.setattr(R, "MiniLMEmbedder", FakeEmbedder)
    monkeypatch.setitem(R.MANIFEST["embedding"], "revision", "fake-rev")
    job = tmp_path / "jobs" / "job_1"
    job.mkdir(parents=True)
    (job / "input.json").write_text(json.dumps({"episodes": EPISODES}))
    (job / "options.json").write_text(json.dumps({"as_of": "2026-12-07T12:00:00Z", "capture_timezone": "UTC"}))
    sent = []
    args = type("A", (), {"input": str(job / "input.json"), "options": str(job / "options.json"),
                          "job_id": "job_1", "output_dir": str(tmp_path)})
    code = footprint._generate(args, sent.append)
    return code, sent


def test_generate_uses_cliproxy_when_it_answers(tmp_path, monkeypatch):
    code, sent = _run_generate(tmp_path, monkeypatch, _JsonClient())
    result = next(e for e in sent if e.get("event") == "result")
    assert code == 0 and result["written_by"] == "cliproxy" and result["llm_failures"] == 0
    assert (tmp_path / "current.json").exists()


def test_generate_falls_back_when_cliproxy_is_down(tmp_path, monkeypatch):
    client = _DownClient()
    code, sent = _run_generate(tmp_path, monkeypatch, client)
    result = next(e for e in sent if e.get("event") == "result")
    assert code == 0 and result["written_by"] == "fallback" and client.calls >= 1
    current = G.load_current(tmp_path)
    assert current and current["capabilities"], "the fallback run saved a snapshot with capabilities"


def test_non_generate_commands_are_the_packages_own(monkeypatch):
    seen = []
    import workfootprint.__main__ as package_main
    monkeypatch.setattr(package_main, "main", lambda argv: seen.append(argv) or 0)
    assert footprint.main(["submission", "--exclude", ""]) == 0
    assert seen == [["submission", "--exclude", ""]]


# ------------------------------------------------------------------- sign-in


def _token(claims):
    import base64
    payload = base64.urlsafe_b64encode(json.dumps(claims).encode()).decode().rstrip("=")
    return f"h.{payload}.s"


class FakeHttp:
    def __init__(self, permissions=("view",), rotate=None):
        self.permissions = list(permissions)
        self.rotate = rotate
        self.calls = []

    def __call__(self, method, url, *, body=None, form=None, token=None, timeout=30):
        self.calls.append((method, url.split("?")[0], token))
        if "securetoken" in url:
            if form["refresh_token"] == "bad":
                raise HttpError(400)
            return {"id_token": _token({"sub": "uid-1", "user_id": "uid-1", "email": "a@b.c"}),
                    "refresh_token": self.rotate or form["refresh_token"], "expires_in": "3600"}
        if url.endswith("/my-permissions"):
            return {"user_id": "uid-1", "company_id": COMPANY, "permissions": self.permissions}
        if url.endswith("/server-sign-in/redeem"):
            if body["code"] == "404":
                raise HttpError(404)
            return {"refresh_token": "from-code"}
        raise AssertionError(url)


def test_sign_in_checks_the_company_and_stores_the_token_privately(settings, monkeypatch):
    fake = FakeHttp(rotate="rotated-1")
    monkeypatch.setattr(auth, "request_json", fake)
    session = auth.Session(settings)
    who = session.sign_in("refresh-0")
    assert who == {"user_id": "uid-1", "email": "a@b.c", "permissions": ["view"]}
    stored = json.loads(settings.credentials_file.read_text())
    assert stored["refresh_token"] == "rotated-1" and stored["company_id"] == COMPANY
    assert settings.credentials_file.stat().st_mode & 0o777 == 0o600
    assert settings.company_dir.stat().st_mode & 0o777 == 0o700
    assert session.describe()["signed_in"] is True

    fake.rotate = "rotated-2"
    fresh = auth.Session(settings)
    assert auth.jwt_claims(fresh.id_token())["sub"] == "uid-1"
    assert json.loads(settings.credentials_file.read_text())["refresh_token"] == "rotated-2"


def test_sign_in_refuses_non_collaborators_and_bad_tokens(settings, monkeypatch):
    monkeypatch.setattr(auth, "request_json", FakeHttp(permissions=()))
    with pytest.raises(auth.SignInRequired):
        auth.Session(settings).sign_in("refresh-0")
    assert not settings.credentials_file.exists()
    monkeypatch.setattr(auth, "request_json", FakeHttp())
    with pytest.raises(auth.SignInRequired):
        auth.Session(settings).sign_in("bad")
    with pytest.raises(auth.SignInRequired, match="login"):
        auth.Session(settings).id_token()


def test_dashboard_code_is_redeemed_for_the_token(settings, monkeypatch):
    monkeypatch.setattr(auth, "request_json", FakeHttp())
    session = auth.Session(settings)
    assert session.sign_in_url() == f"https://dash.test/server-sign-in?company_id={COMPANY}"
    assert session.redeem_code(" abc ") == "from-code"
    with pytest.raises(auth.SignInRequired, match="refresh-token-stdin"):
        session.redeem_code("404")


# ------------------------------------------------------------------ AI users


def test_ai_user_list_pages_filters_and_falls_back_to_the_saved_copy(settings, monkeypatch):
    pages = {0: [{"user_id": f"ai_{i:04d}", "display_name": "", "role_file": "", "status": "active"}
                 for i in range(1000)],
             1000: [{"user_id": "ai_z", "display_name": "Z", "role_file": "agents/roles/z.md", "status": "active",
                     "system_prompt": "never kept"},
                    {"user_id": "ai_off", "status": "disabled"}]}

    def fake(method, url, *, token=None, **kw):
        assert token == "id-1" and url.startswith(f"https://gw.test/users/companies/{COMPANY}/ai-users")
        return {"results": pages[int(url.split("offset=")[1])]}

    monkeypatch.setattr(directory, "request_json", fake)
    users, source = directory.load(settings, "id-1")
    assert source == "user_service" and len(users) == 1001 and "ai_off" not in {u["user_id"] for u in users}
    assert users[-1] == {"user_id": "ai_z", "display_name": "Z", "role_file": "agents/roles/z.md"}
    assert settings.directory_file.stat().st_mode & 0o777 == 0o600

    def down(*a, **kw):
        raise HttpError(503)

    monkeypatch.setattr(directory, "request_json", down)
    assert directory.load(settings, "id-1") == (users, "cache")
    assert directory.load(settings, None) == (users, "cache")


# ------------------------------------------------------------------- service


def test_service_configures_the_datasource_for_this_company(settings):
    users = [{"user_id": "ai_1", "display_name": "Coder Agent", "role_file": "agents/roles/coder_agent.md"}]
    conn = service.connection(settings, users)
    assert conn["semantizer_target"] == "company_ai_user" and conn["company_id"] == COMPANY
    assert conn["footprint_generator_module"] == "worktwins_ai_agents.footprint"
    assert conn["firebase_credentials_file"] == str(settings.credentials_file)
    assert conn["agent_home_root"] == str(settings.company_dir)
    assert conn["share_representative_text"] is False and conn["include_transcript"] is False
    assert json.loads(conn["ai_users"]) == users
    assert service.connection(settings, users, semantizer_url="http://127.0.0.1:9")["semantizer_url"] == "http://127.0.0.1:9"


def test_service_waits_without_users_and_stops(settings, monkeypatch):
    monkeypatch.setattr(service, "current_users", lambda s, sess: ([], "none"))
    monkeypatch.setattr(service, "prepare_environment", lambda s: None)
    stop = threading.Event()
    thread = threading.Thread(target=service.run, args=(settings, stop))
    thread.start()
    stop.set()
    thread.join(timeout=5)
    assert not thread.is_alive()


def test_service_notices_a_new_sign_in_within_a_minute(settings, monkeypatch):
    answers = [([], "none"), ([{"user_id": "ai_1"}], "user_service")]
    seen = []
    stop = threading.Event()

    def current(s, sess):
        result = answers[min(len(seen), 1)]
        seen.append(result[1])
        return result

    def fake_stream(s, users, stream_stop):
        stop.set()

    monkeypatch.setattr(service, "current_users", current)
    monkeypatch.setattr(service, "prepare_environment", lambda s: None)
    monkeypatch.setattr(service, "_stream", fake_stream)
    monkeypatch.setattr(service, "NOT_SIGNED_IN_POLL_SECONDS", 0.05)
    thread = threading.Thread(target=service.run, args=(settings, stop))
    thread.start()
    thread.join(timeout=5)
    assert not thread.is_alive()
    assert seen[:2] == ["none", "user_service"]


def test_settings_need_a_company(tmp_path):
    with pytest.raises(SystemExit):
        load({"WORKTWINS_COMPANY_ID": "acme"})


def test_generator_commands_find_the_workfootprint_submodule_from_any_folder(tmp_path):
    # company_setup.sh and company_verify.sh run these from their own folder, with no PYTHONPATH.
    import os
    import subprocess
    import sys

    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "WORKFOOTPRINT_DIR")}
    env["WORKFOOTPRINT_DIR"] = str(Path(workfootprint.__file__).resolve().parent.parent)
    env["HF_HOME"] = str(tmp_path / "hf")
    env["HF_HUB_OFFLINE"] = "1"
    root = Path(__file__).resolve().parent.parent
    env["PYTHONPATH"] = str(root)  # this package only, as the editable install provides it
    proc = subprocess.run([sys.executable, "-m", "worktwins_ai_agents.footprint", "status"], cwd=tmp_path,
                          env=env, capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, proc.stderr[-500:]
    events = [json.loads(line) for line in proc.stdout.splitlines() if line.strip()]
    assert events and "embedding" in json.dumps(events)
