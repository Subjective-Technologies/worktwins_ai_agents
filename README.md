# worktwins_ai_agents

Company-server service that turns the company's AI users' devagents chats into
WorkFootPrints and submits them to the semantizer. One service per company
server, one process, every AI user in turn. Runs as root under
`/subjective/services/worktwins_ai_agents`.

No local language model runs here. Text steps use the company's CLIProxy
(`127.0.0.1:8317`); when no provider answers, a MiniLM-only fallback is used.
Vectors always come from the pinned local MiniLM
(`sentence-transformers/all-MiniLM-L6-v2@1110a243…`).

## Layout

```
/subjective/services/worktwins_ai_agents/
  worktwins_ai_agents/          this package (CLI, service loop, generator wrapper)
  subjective_workfootprint/     git submodule: subjective_workfootprint (copied from worktwins_app)
  plugins/subjective_aiagentsubjectivesnapshotdatasource_datasource/   git submodule: the chat datasource
  systemd/                      unit and env file template
  .venv/                        Python 3.12, CPU torch, transformers (MiniLM only)

/etc/worktwins-ai-agents.env    settings (mode 600), see systemd/worktwins-ai-agents.env.example
/var/lib/worktwins_ai_agents/   state (mode 700)
  hf/                           MiniLM files (HF_HOME)
  <company>/credentials.json    the signed-in collaborator's refresh token (mode 600)
  <company>/ai_users.json       last AI user list from the user service
  <company>/<ai user>/          atoms.jsonl, transcripts/, work_foot_print/ (snapshots, jobs)
```

## How it works

1. The service signs in with the stored refresh token and asks the user service
   (through the API gateway) for the company's active AI users:
   `GET /gateway/v1/users/companies/{company_id}/ai-users`.
2. The AI agent snapshot datasource reads a copy of the local devagents store and
   writes one WorkAtom per AI user, conversation and closed 10-minute window.
   An agent reply belongs to the AI user whose `[agent:<role stem>]` header it
   carries. Each window's redacted transcript is kept next to its atom.
3. While idle, at most every 60 minutes per AI user, it groups the atoms into
   episodes and runs `python -m worktwins_ai_agents.footprint generate`: the
   `workfootprint` generator with `llm=` CLIProxy and `embedder=` MiniLM. If
   CLIProxy answers no batch, the run is repeated with a fallback that proposes
   stories from the evidence itself; the generator's own checks still apply.
4. The footprint is submitted to
   `POST /companies/{company_id}/ai-users/{user_id}/workfootprints` with the
   collaborator's ID token. `share_representative_text` stays off: only vectors
   and weights leave the server.

## Commands

```bash
worktwins-ai-agents login                       # dashboard link + one-time code
worktwins-ai-agents login --refresh-token-stdin # hand-provided refresh token (first tests)
worktwins-ai-agents logout
worktwins-ai-agents status [-v]
worktwins-ai-agents users                       # refresh and print the AI user list
worktwins-ai-agents footprint [--user ai_…]     # build and submit now
worktwins-ai-agents replay ai_… 2026-12-07T01:40:00Z [--transcript]
worktwins-ai-agents run                         # what systemd runs
```

The commands read `/etc/worktwins-ai-agents.env`; from a shell use
`set -a; . /etc/worktwins-ai-agents.env; set +a` first.

## Install

```bash
git clone --recurse-submodules https://github.com/Subjective-Technologies/worktwins_ai_agents.git \
  /subjective/services/worktwins_ai_agents
cd /subjective/services/worktwins_ai_agents
python3.12 -m venv .venv
.venv/bin/pip install --index-url https://download.pytorch.org/whl/cpu torch
.venv/bin/pip install transformers numpy subjective-abstract-data-source-package  # plus the Subjective packages
.venv/bin/pip install --no-deps -e .
HF_HOME=/var/lib/worktwins_ai_agents/hf .venv/bin/python -m worktwins_ai_agents.footprint install-embedding-model
install -m 600 systemd/worktwins-ai-agents.env.example /etc/worktwins-ai-agents.env   # then set the company id
install -m 644 systemd/worktwins-ai-agents.service /etc/systemd/system/
systemctl daemon-reload && systemctl enable --now worktwins-ai-agents
```

`company_setup.sh` does these steps on new company servers.

## Tests

```bash
WORKFOOTPRINT_DIR=$PWD/subjective_workfootprint \
WORKTWINS_AI_AGENTS_PLUGIN=$PWD/plugins/subjective_aiagentsubjectivesnapshotdatasource_datasource \
.venv/bin/python -m pytest -q tests
```
