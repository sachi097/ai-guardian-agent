# AI-Guardian-Agent

Ingest LangSmith traces into Neo4j, query them with an AI “Guardian” agent, and expose tools via an MCP server. Straightforward setup and run steps below.

## Architecture

![Architecture Diagram](./AI-Guardian.png)

## Quick Start

- **Create venv**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

- **Install deps**
```bash
pip install -r requirements.txt
```

- **Configure env**
```bash
cp .env.example .env
# Fill values in .env
```

- **Required keys (.env)**
  - **LangSmith**: `LANGSMITH_API_KEY`, `LANGSMITH_ENDPOINT`, `LANGSMITH_ORG_ID` (optional)
  - **Neo4j**: `NEO4J_URI`, `NEO4J_USER` or `NEO4J_USERNAME`, `NEO4J_PASSWORD`, `NEO4J_DATABASE`
  - **Sync defaults** (optional): `DEFAULT_PROJECT`, `DEFAULT_SINCE`, `DEFAULT_LIMIT`
  - **AWS (Guardian/MCP)**: `MODEL_REGION`, `AWS_MODEL_ID_4`, `AWS_EMBEDDING_MODEL_ID` (optional), `BOTO_CLIENT` (default: bedrock-runtime)

Ensure Neo4j is running and reachable (e.g., `neo4j://localhost:7687`).

## Ingestion CLI (`src/ls_to_neo4j/cli.py`)

- **Sync one project**
```bash
python -m src.ls_to_neo4j.cli sync --project "My Project"
```

- **Sync all projects**
```bash
python -m src.ls_to_neo4j.cli sync
```

- **Since/limit**
```bash
python -m src.ls_to_neo4j.cli sync --project "My Project" --since 2024-10-01T00:00:00 --limit 1000
```

- **Export traces (grouped + optional JSONL)**
```bash
python -m src.ls_to_neo4j.cli export-traces --project "My Project" --days 30 --jsonl-out flattened_traces.jsonl
```

- **Export a single trace**
```bash
python -m src.ls_to_neo4j.cli export-trace --trace-id <TRACE_ID> --project "My Project" --out flattened_traces_with_meta.json
```

- **Live ingest discovered traces**
```bash
python -m src.ls_to_neo4j.cli ingest-traces-live --project "My Project" --days 30 --max-workers 4
```

- **Import grouped JSON**
```bash
python -m src.ls_to_neo4j.cli import-grouped all_traces_grouped.json --project "local-import"
```

## Guardian Agent (`src/agents/guardian_agent.py`)

- Purpose: Generate Cypher from questions, query Neo4j, optionally build/search a Neo4j vector index for semantic context, and return results (with optional graph HTML).
- Env required: `MODEL_REGION`, `AWS_MODEL_ID_4`, `NEO4J_URI`, `NEO4J_USER` or `NEO4J_USERNAME`, `NEO4J_PASSWORD`, `NEO4J_DATABASE`.
- Usage (import and call within your app):
```python
from src.agents.guardian_agent import GuardianAgent

agent = GuardianAgent()
print(agent.answer("What models are used?"))
```

## MCP Server (`src/mcp/ai_workflow_security_server.py`)

- Start the server
```bash
python -m src.mcp.ai_workflow_security_server
```

- Tools exposed
  - **hybrid_retrieve**: Run Cypher + optional vector search over `guardian_all_index`.
  - **semantic_search_text**: Vector search using Bedrock embeddings (if configured).
  - **visualize_graph**: Return PyVis HTML from a Cypher projection.

### MCP server config (example)

Add this to your MCP client's servers config (adjust paths and envs as needed):

```json
{
  "ai-workflow-security": {
    "command": "path to venv/python",
    "args": [
      "-m",
      "src.mcp.ai_workflow_security_server"
    ],
    "env": {
      "PYTHONPATH": "path to code repository",
      "NEO4J_URI": "",
      "NEO4J_USERNAME": "",
      "NEO4J_PASSWORD": "",
      "NEO4J_DATABASE": "",
      "MODEL_REGION": "",
      "AWS_EMBEDDING_MODEL_ID": ""
    }
  }
}
```

## Index Rebuild CLI (`src/knowledge_graph/index_cli.py`)

- Rebuild the Neo4j vector index used by the Guardian/MCP tools from graph content.
```bash
python -m src.knowledge_graph.index_cli rebuild-index --limit 1000 --index-name guardian_all_index --node-label RAGChunk
```

---

Minimal by design. For details, explore:
- `src/ls_to_neo4j/` for ingestion and CLI
- `src/agents/` for the Guardian agent
- `src/mcp/` for the MCP server and tools


## LangChain App Used

[YT-Navigator](https://github.com/wassim249/YT-Navigator)