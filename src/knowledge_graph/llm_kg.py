from __future__ import annotations

import os
import uuid
from typing import Any, Dict, Optional

from rich import print

from .config import SETTINGS
from .neo4j_client import Neo4jConfig, Neo4jService

try:
    from langchain_openai import ChatOpenAI  # type: ignore
    from langchain_core.output_parsers import StrOutputParser  # type: ignore
    from langchain_core.prompts import ChatPromptTemplate  # type: ignore
    HAVE_LC = True
except Exception:
    HAVE_LC = False


def _schema_template() -> Dict[str, Any]:
    return {
        "trace": {
            "trace_id": None,
            "name": None,
            "run_type": None,
            "parent_run_id": None,
            "start_time": None,
            "end_time": None,
            "status": None,
            "tags": [],
            "number_of_runs": 0,
        },
        "runs": [
            {
                "id": None,
                "trace_id": None,
                "name": None,
                "run_type": None,
                "parent_run_id": None,
                "start_time": None,
                "end_time": None,
                "status": None,
                "tags": [],
            }
        ],
        "agent": {"agent_id": None},
        "llm": {"model_name": None},
        "input": {
            "messages": [
                {
                    "content": None,
                    "additional_kwargs": {},
                    "response_metadata": {},
                    "type": None,
                    "id": None,
                    "example": False,
                }
            ]
        },
        "output": {
            "messages": [
                {
                    "content": None,
                    "additional_kwargs": {},
                    "response_metadata": {},
                    "type": None,
                    "id": None,
                    "example": False,
                }
            ]
        },
        "tools": [
            {"name": None}
        ],
        "tool_calls": [
            {
                "tool_call": {
                    "name": None,
                    "args": {},
                    "id": None,
                    "type": "tool_call",
                },
                "tool_result": {
                    "content": None,
                    "type": "tool",
                    "name": None,
                    "id": None,
                    "tool_call_id": None,
                    "status": None,
                },
            }
        ],
    }


def _llm_generate_schema(text: str) -> Dict[str, Any]:
    if not HAVE_LC or not os.getenv("OPENAI_API_KEY"):
        return _schema_template()
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You convert input into a JSON knowledge graph matching an exact schema. "
                "Return ONLY JSON. Use the provided fields and ignore real values; if unknown, use null/empty.",
            ),
            (
                "human",
                "Schema (keys only, values null/empty):\n{schema}\n\nInput:\n{text}\n\nReturn JSON with these top-level keys: trace, runs, agent, llm, input, output, tools, tool_calls.",
            ),
        ]
    )
    chain = prompt | ChatOpenAI(model="gpt-4o-mini", temperature=0) | StrOutputParser()
    out = chain.invoke({"schema": _schema_template(), "text": text})
    import json

    try:
        return json.loads(out)
    except Exception:
        return _schema_template()


def _safe(v: Optional[str]) -> str:
    return str(v) if v else ""


def build_graph_from_text(project_name: str, text: str) -> None:
    kg = _llm_generate_schema(text)

    cfg = Neo4jConfig(
        uri=SETTINGS.neo4j_uri,
        user=SETTINGS.neo4j_user,
        password=SETTINGS.neo4j_password,
        database=SETTINGS.neo4j_database,
    )
    neo = Neo4jService(cfg)
    try:
        neo.ensure_constraints()

        trace = kg.get("trace") or {}
        trace_id = trace.get("trace_id") or str(uuid.uuid4())
        neo._write(
            """
            MERGE (p:Project {name: $project_name})
            MERGE (t:Trace {id: $trace_id})
            SET t.trace_id=$trace_id,
                t.name=$trace_name,
                t.run_type=$trace_run_type,
                t.parent_run_id=$trace_parent_run_id,
                t.start_time=$trace_start_time,
                t.end_time=$trace_end_time,
                t.status=$trace_status,
                t.tags=$trace_tags,
                t.number_of_runs=$number_of_runs
            MERGE (p)-[:HAS_TRACE]->(t)
            """,
            {
                "project_name": project_name,
                "trace_id": trace_id,
                "trace_name": _safe(trace.get("name")),
                "trace_run_type": _safe(trace.get("run_type")),
                "trace_parent_run_id": _safe(trace.get("parent_run_id")),
                "trace_start_time": _safe(trace.get("start_time")),
                "trace_end_time": _safe(trace.get("end_time")),
                "trace_status": _safe(trace.get("status")),
                "trace_tags": trace.get("tags") or [],
                "number_of_runs": int(trace.get("number_of_runs") or 0),
            },
        )

        runs = kg.get("runs") or []
        created_run_ids = []
        for r in runs:
            run_id = r.get("id") or str(uuid.uuid4())
            neo._write(
                """
                MATCH (t:Trace {id: $trace_id})
                MERGE (r:Run {id: $run_id})
                SET r.name=$name,
                    r.type=$run_type,
                    r.start_time=$start_time,
                    r.end_time=$end_time,
                    r.status=$status,
                    r.tags=$tags,
                    r.trace_url=null
                MERGE (t)-[:has_a_run]->(r)
                """,
                {
                    "trace_id": trace_id,
                    "run_id": run_id,
                    "name": _safe(r.get("name")),
                    "run_type": _safe(r.get("run_type")),
                    "start_time": _safe(r.get("start_time")),
                    "end_time": _safe(r.get("end_time")),
                    "status": _safe(r.get("status")),
                    "tags": r.get("tags") or [],
                },
            )
            created_run_ids.append(run_id)

        if created_run_ids:
            run_id = created_run_ids[0]
        else:
            run_id = str(uuid.uuid4())
            neo._write(
                """
                MATCH (t:Trace {id: $trace_id})
                MERGE (r:Run {id: $run_id})
                MERGE (t)-[:has_a_run]->(r)
                """,
                {"trace_id": trace_id, "run_id": run_id},
            )

        agent = kg.get("agent") or {}
        agent_id = agent.get("agent_id") or f"agent:{trace_id}"
        neo._write(
            """
            MATCH (r:Run {id: $run_id})
            MERGE (a:Agent {agent_id: $agent_id})
            MERGE (r)-[:has_a_agent]->(a)
            """,
            {"run_id": run_id, "agent_id": agent_id},
        )

        llm = kg.get("llm") or {}
        model_name = llm.get("model_name")
        if model_name:
            neo._write(
                """
                MATCH (a:Agent {agent_id: $agent_id})
                MERGE (l:LLM {model_name: $model_name})
                MERGE (a)-[:uses]->(l)
                """,
                {"agent_id": agent_id, "model_name": str(model_name)},
            )

        neo._write(
            """
            MATCH (t:Trace {id: $trace_id})
            MERGE (ti:Input {id: $in_id})
              ON CREATE SET ti.trace_id=$trace_id
            MERGE (to:Output {id: $out_id})
              ON CREATE SET to.trace_id=$trace_id
            MERGE (t)-[:has_an_input]->(ti)
            MERGE (t)-[:has_an_output]->(to)
            """,
            {"trace_id": trace_id, "in_id": f"{trace_id}:trace:input", "out_id": f"{trace_id}:trace:output"},
        )
        for idx, m in enumerate((kg.get("input") or {}).get("messages") or []):
            mid = str(uuid.uuid4())
            neo._write(
                """
                MATCH (ti:Input {id: $in_id})
                MERGE (m:Message {id: $mid})
                SET m.content=$content,
                    m.role=$role,
                    m.msg_id=$src_id,
                    m.type=$src_type,
                    m.example=coalesce($example,false)
                MERGE (ti)-[:has_message]->(m)
                """,
                {
                    "in_id": f"{trace_id}:trace:input",
                    "mid": mid,
                    "content": m.get("content"),
                    "role": m.get("type"),
                    "src_id": m.get("id"),
                    "src_type": m.get("type"),
                    "example": m.get("example"),
                },
            )
        for idx, m in enumerate((kg.get("output") or {}).get("messages") or []):
            mid = str(uuid.uuid4())
            neo._write(
                """
                MATCH (to:Output {id: $out_id})
                MERGE (m:Message {id: $mid})
                SET m.content=$content,
                    m.role=$role,
                    m.msg_id=$src_id,
                    m.type=$src_type,
                    m.example=coalesce($example,false)
                MERGE (to)-[:has_message]->(m)
                """,
                {
                    "out_id": f"{trace_id}:trace:output",
                    "mid": mid,
                    "content": m.get("content"),
                    "role": m.get("type"),
                    "src_id": m.get("id"),
                    "src_type": m.get("type"),
                    "example": m.get("example"),
                },
            )

        for t in kg.get("tools") or []:
            tname = t.get("name") or "unknown_tool"
            neo._write(
                """
                MATCH (a:Agent {agent_id: $agent_id})
                MERGE (tool:Tool {name: $name})
                MERGE (a)-[:has_access_to]->(tool)
                """,
                {"agent_id": agent_id, "name": tname},
            )

        for tc in kg.get("tool_calls") or []:
            tc_id = (tc.get("tool_call") or {}).get("id") or str(uuid.uuid4())
            tool_name = (tc.get("tool_call") or {}).get("name") or "unknown_tool"
            neo._write(
                """
                MATCH (a:Agent {agent_id: $agent_id})
                MERGE (tool:Tool {name: $tool_name})
                MERGE (a)-[:has_access_to]->(tool)
                MERGE (tcall:ToolCall {id: $tc_id})
                MERGE (tool)-[:has_calls]->(tcall)
                """,
                {"agent_id": agent_id, "tool_name": tool_name, "tc_id": tc_id},
            )

        print(f"[bold green]Built knowledge graph for project={project_name} trace_id={trace_id}[/bold green]")
    finally:
        neo.close()


if __name__ == "__main__":
    sample_text = ""
    build_graph_from_text(project_name=SETTINGS.default_project or "llm-kg", text=sample_text)
