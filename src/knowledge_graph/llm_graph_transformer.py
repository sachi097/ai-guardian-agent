from __future__ import annotations

import argparse
import asyncio
import json
import uuid
from typing import Any, Dict, List

from .config import SETTINGS
from .neo4j_client import Neo4jConfig, Neo4jService


async def run(texts: List[str], model: str, allowed_nodes: list[str] | None = None, allowed_relationships: list | None = None, include_source: bool = False, base_entity_label: bool = False) -> None:
    try:
        from langchain_experimental.graph_transformers import LLMGraphTransformer  # type: ignore
        from langchain_openai import ChatOpenAI  # type: ignore
        from langchain_core.documents import Document  # type: ignore
        from langchain_community.graphs import Neo4jGraph  # type: ignore
    except ImportError as e:
        raise SystemExit(
            "Missing LangChain dependencies for LLM path. Install with:\n"
            "  pip install \"langchain>=0.2\" \"langchain-experimental>=0.0.58\" langchain-openai langchain-community\n"
            f"ImportError: {e}"
        )

    llm = ChatOpenAI(temperature=0, model=model)
    transformer = LLMGraphTransformer(
        llm=llm,
        allowed_nodes=allowed_nodes,
        allowed_relationships=allowed_relationships,
    )

    docs = [Document(page_content=t) for t in texts]
    graph_docs = await transformer.aconvert_to_graph_documents(docs)

    graph = Neo4jGraph(
        url=SETTINGS.neo4j_uri,
        username=SETTINGS.neo4j_user,
        password=SETTINGS.neo4j_password,
        database=SETTINGS.neo4j_database,
    )

    graph.add_graph_documents(
        graph_docs,
        include_source=include_source,
        baseEntityLabel=base_entity_label,
    )


def _safe(v: object | None) -> str:
    return str(v) if v is not None else ""


def write_schema_graph_to_neo(project_name: str, kg: Dict[str, Any]) -> None:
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
        created_run_ids: List[str] = []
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

        for m in (kg.get("input") or {}).get("messages") or []:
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

        for m in (kg.get("output") or {}).get("messages") or []:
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

        print(f"Inserted schema-based KG for project={project_name} trace_id={trace_id}")
    finally:
        neo.close()


def _first(lst: list[Any] | None) -> Any | None:
    return lst[0] if lst else None


def _extract_model_from_runs(runs: list[Dict[str, Any]]) -> str | None:
    # Prefer explicit metadata.model_name
    for r in runs:
        meta = r.get("metadata") or {}
        mn = meta.get("model_name") or meta.get("llm_model") or meta.get("openai_model") or meta.get("anthropic_model")
        if mn:
            return str(mn)
    # Try outputs.messages[*].response_metadata.model_name
    for r in runs:
        outputs = r.get("outputs") or {}
        msgs = isinstance(outputs, dict) and outputs.get("messages") or None
        if isinstance(msgs, list):
            for m in msgs:
                if isinstance(m, dict):
                    rm = m.get("response_metadata")
                    if isinstance(rm, dict) and rm.get("model_name"):
                        return str(rm.get("model_name"))
    return None


def _extract_messages_simple(io_field: Any) -> Dict[str, Any]:
    # Returns {"messages": [{content, type, id, example, additional_kwargs, response_metadata}...]}
    out: Dict[str, Any] = {"messages": []}
    if not isinstance(io_field, dict):
        return out
    msgs = io_field.get("messages")
    if not isinstance(msgs, list):
        return out
    for m in msgs:
        if isinstance(m, dict):
            out["messages"].append({
                "content": m.get("content"),
                "type": m.get("type") or m.get("role"),
                "id": m.get("id"),
                "example": m.get("example"),
                "additional_kwargs": m.get("additional_kwargs") if isinstance(m.get("additional_kwargs"), dict) else {},
                "response_metadata": m.get("response_metadata") if isinstance(m.get("response_metadata"), dict) else {},
            })
    return out


def map_grouped_to_schema(data: Dict[str, Any]) -> list[Dict[str, Any]]:
    kgs: list[Dict[str, Any]] = []
    traces = data.get("traces")
    if not isinstance(traces, list):
        return kgs
    for runs in traces:
        if not isinstance(runs, list) or not runs:
            continue
        # pick root run: parent_run_id is None if available, else first
        root = None
        for r in runs:
            if r.get("parent_run_id") in (None, "", "null"):
                root = r
                break
        if root is None:
            root = runs[0]

        trace_id = str(root.get("trace_id") or root.get("id") or uuid.uuid4())
        number_of_runs = len(root.get("child_run_ids") or [])

        trace = {
            "trace_id": trace_id,
            "name": root.get("name"),
            "run_type": root.get("run_type"),
            "parent_run_id": root.get("parent_run_id"),
            "start_time": root.get("start_time"),
            "end_time": root.get("end_time"),
            "status": root.get("status"),
            "tags": root.get("tags") or [],
            "number_of_runs": number_of_runs,
        }

        runs_norm: list[Dict[str, Any]] = []
        for r in runs:
            runs_norm.append({
                "id": r.get("id"),
                "trace_id": r.get("trace_id") or trace_id,
                "name": r.get("name"),
                "run_type": r.get("run_type"),
                "parent_run_id": r.get("parent_run_id"),
                "start_time": r.get("start_time"),
                "end_time": r.get("end_time"),
                "status": r.get("status"),
                "tags": r.get("tags") or [],
            })

        agent = {"agent_id": f"agent:{trace_id}"}
        llm = {"model_name": _extract_model_from_runs(runs)}

        inputs = _extract_messages_simple(root.get("inputs"))
        outputs = _extract_messages_simple(root.get("outputs"))

        kg = {
            "trace": trace,
            "runs": runs_norm,
            "agent": agent,
            "llm": llm,
            "input": inputs,
            "output": outputs,
            "tools": [],
            "tool_calls": [],
        }
        kgs.append(kg)
    return kgs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--text", type=str, help="Inline text to transform (LLM path)", default=None)
    parser.add_argument("--file", type=str, help="Path to a text file to transform (LLM path)", default=None)
    parser.add_argument("--json", type=str, help="Path to JSON file with your schema (direct ingest path)", default=None)
    parser.add_argument("--project", type=str, help="Project name for Neo4j", default=None)
    parser.add_argument("--model", type=str, default="gpt-4o-mini")
    parser.add_argument("--include-source", action="store_true")
    parser.add_argument("--base-entity-label", action="store_true")
    parser.add_argument("--allowed-node", action="append", dest="allowed_nodes")
    parser.add_argument("--allowed-rel", action="append", dest="allowed_rels")
    args = parser.parse_args()

    # Direct JSON ingest path (no LLM)
    if args.json:
        with open(args.json, "r", encoding="utf-8") as f:
            kg = json.load(f)
        project = args.project or (SETTINGS.default_project or "llm-kg")
        # Accept either exact-schema JSON or grouped JSON with top-level "traces"
        if isinstance(kg, dict) and isinstance(kg.get("traces"), list):
            for mapped in map_grouped_to_schema(kg):
                write_schema_graph_to_neo(project, mapped)
        else:
            write_schema_graph_to_neo(project, kg)
        return

    # LLM path from text/file
    texts: List[str] = []
    if args.text:
        texts.append(args.text)
    if args.file:
        with open(args.file, "r", encoding="utf-8") as f:
            texts.append(f.read())
    if not texts:
        texts = [""]

    allowed_nodes = args.allowed_nodes
    allowed_relationships = args.allowed_rels

    asyncio.run(
        run(
            texts=texts,
            model=args.model,
            allowed_nodes=allowed_nodes,
            allowed_relationships=allowed_relationships,
            include_source=args.include_source,
            base_entity_label=args.base_entity_label,
        )
    )


if __name__ == "__main__":
    main()
