"""Company-server service that turns the company's AI users' chats into WorkFootPrints.

One process per company server. It reads the local devagents store through the
AI agent snapshot datasource (plugins/), builds WorkFootPrints with the
``workfootprint`` package (subjective_workfootprint/) using the company's
CLIProxy for text and the pinned local MiniLM for vectors, and submits each AI
user's footprint to the semantizer while a collaborator's DevAgents session is
alive (DevAgents hands the verified token over).
No local language model runs here.
"""

__version__ = "0.1.0"
