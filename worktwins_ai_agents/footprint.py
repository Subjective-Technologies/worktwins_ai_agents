"""`python -m worktwins_ai_agents.footprint generate|submission|status` for company servers.

Same JSON-lines protocol as `python -m workfootprint` (the datasource runs it as
its generator module), but the generator is built with
``llm=`` the company CLIProxy and ``embedder=`` the pinned local MiniLM: no
local language model is ever loaded. The ``workfootprint`` package itself is
not edited; ``submission`` and ``status`` are its own commands.

When CLIProxy answers no batch at all (no provider, proxy down), the run is
repeated with :class:`FallbackStoryModel`: it proposes, from the evidence units
themselves, a quote per unit and capabilities whose action comes from a leading
gerund or the evidence regexes of ``_text.py``. The generator then applies its
own checks (subject and action supported by the evidence, generic and
sensitive subjects dropped), so fallback capabilities meet the same bar.

An AI user's role definition (the datasource's ``ep-definition-`` episodes)
states what it owns and does, in the imperative ("Own deployment and CI/CD"),
not as a record of work done, so the generator's observed-action check would
reject every capability drawn from it. For a story made only of definition
units, :class:`DeclaredRoleGenerator` keeps the model's action as declared; the
subject must still appear in the role text, and generic or sensitive subjects
are still dropped. Stories with any chat evidence keep every check.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import signal
import sys
import threading
from pathlib import Path

from .settings import BUNDLE_ROOT, DATASOURCE_NAME

_CLAUSES = re.compile(r"(?<=[.!?])\s+|\s+\|\s+")
_WORD = re.compile(r"[A-Za-z][A-Za-z0-9+#./-]*")
# Strongest first: the first action whose evidence regex matches a clause is proposed.
_ACTION_ORDER = ("deployed", "tested", "debugged", "configured", "implemented", "designed", "documented",
                 "analyzed", "reviewed", "discussed", "studied")
DEFINITION_EPISODE_PREFIX = "ep-definition-"


def _datasource_module():
    plugin = Path(os.environ.get("WORKTWINS_AI_AGENTS_PLUGIN") or BUNDLE_ROOT / "plugins" / DATASOURCE_NAME)
    name = "SubjectiveAIAgentSubjectiveSnapshotDataSourceDataSource"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, plugin / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


class CLIProxyStoryModel:
    """The generator's llm on CLIProxy; the cache key names the proxy, not a model file."""

    model_id = "cliproxy"
    revision = None
    device = "cliproxy"
    fallback_reason = None

    def __init__(self, client):
        self._client = client
        self.calls = 0
        self.failures = 0

    @classmethod
    def from_env(cls):
        ds = _datasource_module()
        models = [m.strip() for m in (os.environ.get("CLIPROXY_MODELS") or "").split(",") if m.strip()]
        client = ds.CLIProxyTextModel(
            os.environ.get("CLIPROXY_URL") or ds.DEFAULT_CLIPROXY_URL,
            ds._read_secret(os.environ.get("CLIPROXY_KEY_ENV") or ds.DEFAULT_CLIPROXY_KEY_ENV,
                            os.environ.get("CLIPROXY_ENV_FILE") or ds.DEFAULT_ENV_FILE),
            models or list(ds.DEFAULT_CLIPROXY_MODELS), timeout_s=90, backoff_s=600)
        return cls(client)

    def complete(self, system: str, user: str, max_new_tokens: int) -> str:
        self.calls += 1
        try:
            return self._client.complete(system, user, max_new_tokens)
        except Exception:
            self.failures += 1
            raise


class FallbackStoryModel:
    """Answers the story prompt from the evidence units alone (no language model)."""

    model_id = "fallback-evidence"
    revision = "1"
    device = "cpu"
    fallback_reason = "cliproxy_unavailable"

    def __init__(self, text_module):
        self.T = text_module

    def complete(self, system: str, user: str, max_new_tokens: int) -> str:
        payload = json.loads(user.split("INPUT_JSON:\n", 1)[1])
        units = payload.get("units") or []
        refs = [u["ref"] for u in units]
        segments, capabilities, seen = [], [], set()
        for unit in units:
            clauses = [self.T.strip_placeholders(c).rstrip(".!? ") for c in _CLAUSES.split(unit.get("text") or "")]
            clauses = [c for c in clauses if c and not self.T.is_low_signal(c)]
            if clauses:
                segments.append({"ref": unit["ref"], "quote": clauses[0]})
            for clause in clauses[:3]:
                proposal = self.propose(clause)
                if proposal and proposal not in seen and len(capabilities) < 6:
                    seen.add(proposal)
                    capabilities.append({"action": proposal[0], "subject": proposal[1],
                                         "evidence_refs": [unit["ref"]]})
        story = {"refs": refs, "narrative_segments": segments, "capabilities": capabilities}
        return json.dumps({"stories": [story] if refs else []})

    def propose(self, clause: str):
        """(action, subject) from one clause, or None."""
        words = _WORD.findall(clause)
        if not words:
            return None
        gerunds = {g.lower(): a for a, g in self.T.ACTION_GERUND.items()}
        action = gerunds.get(words[0].lower())
        rest = words[1:] if action else words
        if action is None:
            action = next((a for a in _ACTION_ORDER if self.T.action_supported(a, clause)), None)
            if action is None:
                return None
        action = self.T.downgrade_action(action, clause)
        verbs = set(self.T.ACTION_WORDS)
        evidence = self.T.ACTION_EVIDENCE.get(action)
        # Skip leading verbs and stopwords, then take the run of words up to the next stopword (6 at most).
        start = 0
        while start < len(rest) and (rest[start].lower() in self.T.STOPWORDS or rest[start].lower() in verbs
                                     or (evidence is not None and evidence.fullmatch(rest[start]))):
            start += 1
        run = []
        for word in rest[start:]:
            if word.lower() in self.T.STOPWORDS or len(run) == 6:
                break
            run.append(word)
        subject = " ".join(run).strip(" .,;:-")
        if len(run) < 2 or self.T.is_generic(subject):
            return None
        return action, subject


def declared_role_generator(G, T):
    """The generator, accepting declared actions in stories made only of role-definition units."""

    class DeclaredRoleGenerator(G):
        def _accept_capabilities(self, caps, story_refs, refs, story_id, terms):
            units = [refs[r] for r in story_refs if r in refs]
            if not units or not all(str(u.get("episode_id") or "").startswith(DEFINITION_EPISODE_PREFIX)
                                    for u in units):
                return super()._accept_capabilities(caps, story_refs, refs, story_id, terms)
            checks = T.action_supported, T.downgrade_action
            T.action_supported = lambda action, text: True
            T.downgrade_action = lambda action, text: action
            try:
                return super()._accept_capabilities(caps, story_refs, refs, story_id, terms)
            finally:
                T.action_supported, T.downgrade_action = checks

    return DeclaredRoleGenerator


def _generate(args, send) -> int:
    from workfootprint import _runtime as R
    from workfootprint import _text as T
    from workfootprint.generator import WorkFootPrintGenerator
    from workfootprint.__main__ import _read_episodes, _within

    G = declared_role_generator(WorkFootPrintGenerator, T)

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    root = Path(args.output_dir) if args.output_dir else R.default_output_dir()
    input_path = Path(args.input)
    if not _within(input_path, root / "jobs") or not input_path.is_file():
        send({"event": "error", "code": "input_not_allowed", "message": "Input must be a file under the jobs folder."})
        return 2
    options = {}
    if args.options:
        options_path = Path(args.options)
        if not _within(options_path, root / "jobs"):
            send({"event": "error", "code": "input_not_allowed", "message": "Options must be under the jobs folder."})
            return 2
        options = json.loads(options_path.read_text(encoding="utf-8"))
    if args.job_id:
        options["job_id"] = args.job_id
    capture_tz = options.pop("capture_timezone", None)

    cancel = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: cancel.set())
    signal.signal(signal.SIGINT, lambda *_: cancel.set())
    try:
        episodes = _read_episodes(input_path)
    except (OSError, ValueError) as exc:
        send({"event": "error", "code": "input_invalid", "message": str(exc)[:200]})
        return 2

    embedder = R.MiniLMEmbedder()
    story_model = CLIProxyStoryModel.from_env()
    written_by = "cliproxy"
    try:
        generator = G(llm=story_model, embedder=embedder, output_dir=root, capture_timezone=capture_tz,
                      embedding_revision=R.MANIFEST["embedding"]["revision"], use_lock=False)
        result = generator.generate(episodes, dict(options), progress_callback=send, cancellation=cancel)
        if story_model.calls and story_model.failures == story_model.calls:
            written_by = "fallback"
            generator = G(llm=FallbackStoryModel(T), embedder=embedder, output_dir=root,
                          capture_timezone=capture_tz, embedding_revision=R.MANIFEST["embedding"]["revision"],
                          use_lock=False)
            result = generator.generate(episodes, dict(options), progress_callback=send, cancellation=cancel)
    except G.Error as err:
        if err.code != "cancelled":
            send({"event": "error", "code": err.code, "message": err.message[:300]})
        return 130 if err.code == "cancelled" else 2
    send({"event": "result", "snapshot_id": result["snapshot_id"], "status": result["status"],
          "saved_path": result.get("saved_path"), "warnings": result["warnings"], "run": result["run"],
          "written_by": written_by, "llm_calls": story_model.calls, "llm_failures": story_model.failures,
          "source_stats": {k: v for k, v in result["source_stats"].items() if not isinstance(v, dict)}})
    return 0


def _use_workfootprint_dir() -> None:
    """Make the ``workfootprint`` submodule importable when run outside its folder (setup, verify)."""
    folder = str(Path(os.environ.get("WORKFOOTPRINT_DIR") or BUNDLE_ROOT / "subjective_workfootprint"))
    if Path(folder, "workfootprint").is_dir() and folder not in sys.path:
        sys.path.insert(0, folder)


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    _use_workfootprint_dir()
    if not argv or argv[0] != "generate":
        # status, submission, export, install-embedding-model: the package's own commands.
        from workfootprint.__main__ import main as package_main
        return package_main(argv)
    parser = argparse.ArgumentParser(prog="worktwins_ai_agents.footprint")
    parser.add_argument("command", choices=["generate"])
    parser.add_argument("--input", required=True)
    parser.add_argument("--options")
    parser.add_argument("--job-id")
    parser.add_argument("--output-dir")
    args = parser.parse_args(argv)

    out = os.fdopen(os.dup(1), "w", buffering=1, encoding="utf-8")
    os.dup2(2, 1)  # library logs go to stderr; stdout stays JSON lines
    sys.stdout = sys.stderr

    def send(obj):
        out.write(json.dumps(obj, ensure_ascii=False) + "\n")
        out.flush()

    return _generate(args, send)


if __name__ == "__main__":
    sys.exit(main())
