# worktwins_ai_agents

A company-server service that turns the company AI users' DevAgents chats into
WorkFootPrints and submits them to the semantizer. One service runs per company
server, in one process, for every AI user. It runs as root, with its code in
`/subjective/services/worktwins_ai_agents` and its data in
`/subjective/data/worktwins_ai_agents`.

No local language model runs on the server. Text steps go through the company's
CLIProxy (`127.0.0.1:8317`). When no provider answers, the service falls back to
the pinned local MiniLM alone. Vectors always come from that MiniLM
(`sentence-transformers/all-MiniLM-L6-v2@1110a243…`).

## Layout

The service keeps code and data apart: the code checkout can later become a
Docker image and the data folder a volume.

```
/company_name                                   the company name (DevAgents and CLIProxy read it)
/subjective/services/worktwins_ai_agents/       CODE: this git checkout and its .venv
  worktwins_ai_agents/                            package: CLI, service loop, generator wrapper, submitter
  subjective_workfootprint/                       submodule: the WorkFootPrint generator, copied from worktwins_app
  plugins/…_datasource/                           submodule: the AI agent snapshot datasource
  systemd/  requirements.txt
/subjective/data/worktwins_ai_agents/           DATA (mode 700)
  config.env                                      optional overrides (see systemd/config.env.example)
  session/session.json                            live session, written by DevAgents (mode 600, at most 1 hour)
  hf/                                             pinned MiniLM
  ai_users.json                                   AI user list, cached
  ai_<id>/                                        one folder per AI user:
                                                    atoms.jsonl, transcripts/, work_foot_print/
/<company>/<company>/workspace                  the company workspace; this service never touches it
/root/company_setup/                            setup, verify and restart scripts
```

The service needs no settings file. It reads the company id
(`COORDINATION_COMPANY_ID`), DevAgents' chat store (`SUBJECTIVE_CHAT_HOME`) and
the CLIProxy client key from `/etc/subjective-devagents-fastapi.env`, which
`company_setup.sh` already writes.

## How it works

The service runs two independent parts. The service loop runs once a minute.

1. **Processing runs all the time and needs no sign-in.** The AI agent snapshot
   datasource reads DevAgents' local store, from its first chat on. For each AI
   user, conversation and closed 10-minute window, it writes one WorkAtom. An
   agent reply belongs to the AI user whose `[agent:<role stem>]` header it
   carries. At most every 60 minutes per AI user, while idle, the datasource
   groups the atoms into episodes and runs
   `python -m worktwins_ai_agents.footprint generate`. That command is the
   `workfootprint` generator, with CLIProxy as `llm=` and MiniLM as `embedder=`.
   Each WorkFootPrint is saved under `ai_<id>/work_foot_print/`.

   Each WorkFootPrint also includes the AI user's agent definition. That is its
   role file in the published workflow, which DevAgents keeps under
   `<devagents home>/workflows/<company>/<version>/`, plus its row of the
   registry. So an AI user that has never chatted is still compared with
   everyone else.

   The definition is rebuilt once a day, dated at that run, and at once when the
   role changes. Role text gives instructions, not a record of work done. For
   stories made only of role text, the generator module therefore keeps the
   action as declared. The subject must still appear in that text.
2. **Posting happens only during a live session.** Each time a member's request
   to DevAgents passes its check (user id, Firebase token and company name),
   DevAgents writes that verified token to `session/session.json`. It writes
   the file only when the new token lasts longer than the stored one. While that
   token is still valid, the service does two things:
   - It refreshes the AI user list from the user service:
     `GET /gateway/v1/users/companies/{company_id}/ai-users`.
   - It submits every WorkFootPrint not sent yet to
     `POST /companies/{company_id}/ai-users/{user_id}/workfootprints`.

   The semantizer checks that the person is a collaborator of the company.
   `share_representative_text` stays off, so only vectors and weights leave the
   server.

The server keeps no long-lived credential. Between sessions, WorkFootPrints wait
on the server. A 401 removes the session file. A 403 (not a collaborator, or an
inactive AI user) skips that token. A 409 (a newer snapshot is already on the
server) or a 422 (body refused) is recorded, so the same snapshot is not sent
again.

The AI user list is cached. Processing therefore goes on between sessions.
Before the first session there is no list. The datasource then starts with the
first list, from the first chat, so no chat is lost. Each AI user's progress is
saved, so every chat is processed only once and restarts continue where they
stopped.

## Commands

```bash
worktwins-ai-agents status [-v]              # live session, AI users, atoms, pending and submitted footprints
worktwins-ai-agents users                    # the AI user list (refreshed during a live session)
worktwins-ai-agents footprint [--user ai_…]  # build now, then submit if a session is live
worktwins-ai-agents submit [--user ai_…]     # submit pending footprints now (needs a live session)
worktwins-ai-agents replay ai_… 2026-12-07T01:40:00Z [--transcript]
worktwins-ai-agents run                      # what systemd runs
```

To test against a stand-in semantizer, `footprint` and `submit` also take
`--semantizer-url URL --dev-auth`.

## Install

`company_setup.sh` (in `/root/company_setup`) installs the service. On a server
that already runs DevAgents, `company_setup.sh --ai-agents-only "<Company Name>"`
installs it alone. It runs these steps:

```bash
git clone --recurse-submodules https://github.com/Subjective-Technologies/worktwins_ai_agents.git \
  /subjective/services/worktwins_ai_agents
cd /subjective/services/worktwins_ai_agents
python3.12 -m venv .venv
.venv/bin/pip install --no-deps -r requirements.txt   # the exact tested set, CPU-only torch
.venv/bin/pip install --no-deps -e .
install -d -m 700 -o subjective -g subjective /subjective/data/worktwins_ai_agents /subjective/data/worktwins_ai_agents/session
HF_HOME=/subjective/data/worktwins_ai_agents/hf .venv/bin/python -m worktwins_ai_agents.footprint install-embedding-model
install -m 644 systemd/worktwins-ai-agents.service /etc/systemd/system/
systemctl daemon-reload && systemctl enable --now worktwins-ai-agents
```

## Tests

```bash
.venv/bin/python -m pip install pytest
.venv/bin/python -m pytest -q tests
```
