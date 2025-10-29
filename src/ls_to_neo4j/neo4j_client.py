from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime
from typing import Any, Dict, Iterable, Optional

from neo4j import GraphDatabase, Result
import uuid
import json
import hashlib


@dataclass
class Neo4jConfig:
    uri: str
    user: str
    password: str
    database: Optional[str] = None


class Neo4jService:
    def __init__(self, cfg: Neo4jConfig) -> None:
        self.driver = GraphDatabase.driver(cfg.uri, auth=(cfg.user, cfg.password))
        self.database = cfg.database

    def close(self) -> None:
        self.driver.close()

    def _write(self, cypher: str, params: Dict[str, Any]) -> None:
        def _work(tx):
            tx.run(cypher, **params).consume()

        if self.database:
            with self.driver.session(database=self.database) as session:  # type: ignore[arg-type]
                session.execute_write(_work)
        else:
            with self.driver.session() as session:
                session.execute_write(_work)

    def _read(self, cypher: str, params: Dict[str, Any]) -> list:
        def _work(tx):
            result = tx.run(cypher, **params)
            return [record.data() for record in result]

        if self.database:
            with self.driver.session(database=self.database) as session:  # type: ignore[arg-type]
                return session.execute_read(_work)
        else:
            with self.driver.session() as session:
                return session.execute_read(_work)

    def ensure_constraints(self) -> None:
        cyphers = [
            "CREATE CONSTRAINT IF NOT EXISTS FOR (p:Project) REQUIRE p.name IS UNIQUE",
            "CREATE CONSTRAINT IF NOT EXISTS FOR (r:Run) REQUIRE r.id IS UNIQUE",
            "CREATE CONSTRAINT IF NOT EXISTS FOR (tr:Trace) REQUIRE tr.id IS UNIQUE",
            "CREATE CONSTRAINT IF NOT EXISTS FOR (inp:Input) REQUIRE inp.id IS UNIQUE",
            "CREATE CONSTRAINT IF NOT EXISTS FOR (out:Output) REQUIRE out.id IS UNIQUE",
            "CREATE CONSTRAINT IF NOT EXISTS FOR (msg:Message) REQUIRE msg.id IS UNIQUE",
            "CREATE CONSTRAINT IF NOT EXISTS FOR (m:Model) REQUIRE (m.name, m.provider) IS UNIQUE",
            "CREATE CONSTRAINT IF NOT EXISTS FOR (l:Library) REQUIRE (l.name, l.version) IS UNIQUE",
            "CREATE CONSTRAINT IF NOT EXISTS FOR (pl:Platform) REQUIRE (pl.name, pl.version) IS UNIQUE",
            "CREATE CONSTRAINT IF NOT EXISTS FOR (t:Tag) REQUIRE t.name IS UNIQUE",
            "CREATE CONSTRAINT IF NOT EXISTS FOR (d:Dependency) REQUIRE (d.name, d.version) IS UNIQUE",
            "CREATE CONSTRAINT IF NOT EXISTS FOR (s:Session) REQUIRE s.id IS UNIQUE",
            "CREATE CONSTRAINT IF NOT EXISTS FOR (st:IngestionState) REQUIRE st.key IS UNIQUE",
            "CREATE CONSTRAINT IF NOT EXISTS FOR (ag:Agent) REQUIRE ag.agent_id IS UNIQUE",
            "CREATE CONSTRAINT IF NOT EXISTS FOR (tool:Tool) REQUIRE tool.name IS UNIQUE",
            "CREATE CONSTRAINT IF NOT EXISTS FOR (llm:LLM) REQUIRE llm.name IS UNIQUE",
            "CREATE CONSTRAINT IF NOT EXISTS FOR (tc:ToolCall) REQUIRE tc.id IS UNIQUE",
        ]
        for c in cyphers:
            self._write(c, {})

    def upsert_run_graph(self, project_name: str, run: Dict[str, Any]) -> None:
        """Upsert a run, metadata nodes, tags, and relationships.
        Expects run per LangSmith run data format.
        """
        # Normalize inputs
        run_id_raw = run.get("id") or run.get("run_id")
        run_id = str(run_id_raw) if run_id_raw is not None else None
        name = run.get("name")
        run_type = run.get("run_type")
        trace_id_raw = run.get("trace_id")
        trace_id = str(trace_id_raw) if trace_id_raw is not None else None
        start_time = run.get("start_time")
        end_time = run.get("end_time")
        error = run.get("error")
        status = run.get("status")
        inputs = _jsonify(run.get("inputs"))
        outputs = _jsonify(run.get("outputs"))
        tags = run.get("tags") or []
        if not isinstance(tags, list):
            tags = [tags]
        tags = [str(t) for t in tags]
        # Prefer metadata; fallback to extra provided by LangSmith
        metadata = run.get("metadata") or run.get("extra") or {}
        trace_url = run.get("url") or run.get("trace_url")
        parent_run_id_raw = run.get("parent_run_id")
        parent_run_id = str(parent_run_id_raw) if parent_run_id_raw is not None else None

        # Extract security/governance relevant metadata
        model_name = (
            metadata.get("model_name")
            or metadata.get("model")
            or metadata.get("llm_model")
            or metadata.get("openai_model")
            or metadata.get("anthropic_model")
        )
        model_provider = metadata.get("model_provider") or metadata.get("provider")
        library_name = metadata.get("langchain_version") and "langchain" or None
        library_version = metadata.get("langchain_version")
        platform_name = metadata.get("platform") or metadata.get("runtime") or metadata.get("environment")
        platform_version = metadata.get("platform_version") or metadata.get("python_version")

        # Per-run fallbacks: try outputs.messages[*].response_metadata for model/platform
        try:
            outs_raw = run.get("outputs") or {}
            msgs = outs_raw.get("messages") if isinstance(outs_raw, dict) else None
            if isinstance(msgs, list):
                for m in msgs:
                    if isinstance(m, dict):
                        rm = m.get("response_metadata")
                        if isinstance(rm, dict):
                            if not model_name and (rm.get("model_name") or rm.get("model")):
                                model_name = str(rm.get("model_name") or rm.get("model"))
                            if not model_provider and rm.get("provider"):
                                model_provider = str(rm.get("provider"))
                            if not platform_name and rm.get("provider"):
                                platform_name = str(rm.get("provider"))
                            if not platform_version and (rm.get("api_version") or rm.get("version")):
                                platform_version = str(rm.get("api_version") or rm.get("version"))
                            # Do not break; allow later messages to override only missing fields
        except Exception:
            pass
        deps = []
        deps_meta = metadata.get("dependencies") or metadata.get("deps") or {}
        if isinstance(deps_meta, dict):
            deps = [(k, str(v)) for k, v in deps_meta.items()]
        elif isinstance(deps_meta, list):
            for entry in deps_meta:
                if isinstance(entry, dict) and "name" in entry and "version" in entry:
                    deps.append((entry["name"], str(entry["version"])) )

        cypher = """
        MERGE (p:Project {name: $project_name})
        MERGE (t:Trace {id: $trace_id})
        MERGE (p)-[:HAS_TRACE]->(t)
        WITH p, t
        MERGE (r:Run {id: $run_id})
          ON CREATE SET r.name=$name, r.type=$run_type, r.created_at=timestamp()
          ON MATCH SET r.updated_at=timestamp()
        SET r.start_time=$start_time,
            r.end_time=$end_time,
            r.status=$status,
            r.error=$error,
            r.trace_url=$trace_url,
            r.latency_ms = CASE
              WHEN $start_time IS NOT NULL AND $end_time IS NOT NULL THEN toInteger(datetime($end_time).epochMillis - datetime($start_time).epochMillis)
              ELSE r.latency_ms
            END,
            r.inputs=$inputs_json,
            r.outputs=$outputs_json,
            r.tags=$tags
        MERGE (p)-[:HAS_RUN]->(r)
        MERGE (t)-[:has_a_run]->(r)
        SET t.run_count = coalesce(t.run_count, 0) + 1
        WITH r, p
        FOREACH (tag IN $tags | MERGE (t:Tag {name: tag}) MERGE (r)-[:HAS_TAG]->(t))
        WITH r
        CALL {
          WITH r
          WITH r WHERE $model_name IS NOT NULL
          MERGE (m:Model {name: $model_name, provider: coalesce($model_provider, "unknown")})
          MERGE (r)-[:USES_MODEL]->(m)
        }
        CALL {
          WITH r
          WITH r WHERE $library_name IS NOT NULL AND $library_version IS NOT NULL
          MERGE (l:Library {name: $library_name, version: $library_version})
          MERGE (r)-[:USES_LIBRARY]->(l)
        }
        CALL {
          WITH r
          WITH r WHERE $platform_name IS NOT NULL
          MERGE (pl:Platform {name: $platform_name, version: coalesce($platform_version, "")})
          MERGE (r)-[:RUNS_ON]->(pl)
        }
        WITH r
        UNWIND $dependencies AS dep
        MERGE (d:Dependency {name: dep.name, version: dep.version})
        MERGE (r)-[:HAS_DEPENDENCY]->(d)
        RETURN r.id AS id
        """

        params = {
            "project_name": str(project_name) if project_name is not None else None,
            "trace_id": str(trace_id) if trace_id is not None else None,
            "run_id": str(run_id) if run_id is not None else None,
            "name": str(name) if name is not None else None,
            "run_type": str(run_type) if run_type is not None else None,
            "start_time": run_to_iso(start_time),
            "end_time": run_to_iso(end_time),
            "status": str(status) if status is not None else None,
            "error": str(error) if error is not None else None,
            "trace_url": str(trace_url) if trace_url is not None else None,
            "inputs_json": _to_json(inputs),
            "outputs_json": _to_json(outputs),
            "tags": tags,
            "model_name": str(model_name) if model_name is not None else None,
            "model_provider": str(model_provider) if model_provider is not None else None,
            "library_name": str(library_name) if library_name is not None else None,
            "library_version": str(library_version) if library_version is not None else None,
            "platform_name": str(platform_name) if platform_name is not None else None,
            "platform_version": str(platform_version) if platform_version is not None else None,
            "dependencies": [{"name": str(n), "version": str(v)} for (n, v) in deps],
        }
        self._write(cypher, params)

        # Agent (per trace) and LLM link for EVERY run
        if trace_id:
            agent_id = _stable_agent_id(trace_id)
            self._write(
                """
                MATCH (r:Run {id: $run_id})
                MERGE (a:Agent {agent_id: $agent_id})
                MERGE (r)-[:has_a_agent]->(a)
                """,
                {"run_id": run_id, "agent_id": agent_id},
            )
            if model_name:
                self._write(
                    """
                    MATCH (a:Agent {agent_id: $agent_id})
                    MERGE (l:LLM {name: $model_name})
                    MERGE (a)-[:uses]->(l)
                    """,
                    {"agent_id": agent_id, "model_name": str(model_name)},
                )

        if parent_run_id:
            self._write(
                """
                MATCH (child:Run {id: $child_id})
                MERGE (parent:Run {id: $parent_id})
                MERGE (parent)-[:PARENT_OF]->(child)
                """,
                {"child_id": run_id, "parent_id": parent_run_id},
            )

        # Per-run Input messages (capture message type and id info) for ANY run
        try:
            run_input_id = f"{run_id}:run:input" if run_id else None
            input_messages_full = _extract_full_messages(inputs)
            if run_input_id and input_messages_full:
                self._write(
                    """
                    MATCH (r:Run {id: $run_id})
                    MERGE (ri:Input {id: $run_input_id})
                      ON CREATE SET ri.run_id=$run_id
                    MERGE (r)-[:has_an_input]->(ri)
                    """,
                    {"run_id": run_id, "run_input_id": run_input_id},
                )
                for idx, m in enumerate(input_messages_full):
                    mid = _message_id(trace_id, run_id, "run_in", idx, m)
                    src_additional = m.get("additional_kwargs") if isinstance(m.get("additional_kwargs"), (dict, list)) else None
                    src_resp = m.get("response_metadata") if isinstance(m.get("response_metadata"), (dict, list)) else None
                    self._write(
                        """
                        MATCH (ri:Input {id: $run_input_id})
                        MERGE (msg:Message {id: $mid})
                        SET msg.content=$content,
                            msg.role=$role,
                            msg.type=$msg_type,
                            msg.msg_id=$msg_id,
                            msg.id_path=$id_path,
                            msg.order=$order,
                            msg.raw_json=$raw_json,
                            msg.additional_kwargs_json=$src_additional_json,
                            msg.response_metadata_json=$src_resp_json
                        MERGE (ri)-[:has_message]->(msg)
                        """,
                        {
                            "run_input_id": run_input_id,
                            "mid": mid,
                            "content": m.get("content"),
                            "role": m.get("role"),
                            "msg_type": m.get("type"),
                            "msg_id": m.get("msg_id"),
                            "id_path": m.get("id_path"),
                            "order": idx,
                            "raw_json": _to_json(m.get("raw")),
                            "src_additional_json": _to_json(src_additional),
                            "src_resp_json": _to_json(src_resp),
                        },
                    )
        except Exception:
            pass

        # Root run special handling: build Trace properties and Trace-level IO/messages, Agent/LLM, Tools/ToolCalls
        if parent_run_id is None and trace_id is not None:
            # Fallbacks from outputs messages if not present in metadata
            if not model_name:
                try:
                    outs = run.get("outputs") or {}
                    msgs = outs.get("messages") if isinstance(outs, dict) else None
                    if isinstance(msgs, list):
                        for m in msgs:
                            if isinstance(m, dict):
                                rm = m.get("response_metadata")
                                if isinstance(rm, dict) and rm.get("model_name"):
                                    model_name = str(rm.get("model_name"))
                                    break
                except Exception:
                    pass
            if not model_provider or not platform_name:
                try:
                    outs = run.get("outputs") or {}
                    msgs = outs.get("messages") if isinstance(outs, dict) else None
                    if isinstance(msgs, list):
                        for m in msgs:
                            if isinstance(m, dict):
                                rm = m.get("response_metadata")
                                if isinstance(rm, dict):
                                    if not model_provider and rm.get("provider"):
                                        model_provider = str(rm.get("provider"))
                                    if not platform_name and rm.get("provider"):
                                        platform_name = str(rm.get("provider"))
                                    if not platform_version and (rm.get("api_version") or rm.get("version")):
                                        platform_version = str(rm.get("api_version") or rm.get("version"))
                                    break
                except Exception:
                    pass
            # Update trace properties as per spec
            number_of_runs = len(run.get("child_run_ids") or [])
            self._write(
                """
                MATCH (tr:Trace {id: $trace_id})
                SET tr.trace_id=$trace_id,
                    tr.name=$trace_name,
                    tr.run_type=$trace_run_type,
                    tr.parent_run_id=$trace_parent_run_id,
                    tr.start_time=$trace_start_time,
                    tr.end_time=$trace_end_time,
                    tr.status=$trace_status,
                    tr.tags=$trace_tags,
                    tr.number_of_runs=$number_of_runs
                """,
                {
                    "trace_id": trace_id,
                    "trace_name": name,
                    "trace_run_type": run_type,
                    "trace_parent_run_id": parent_run_id,
                    "trace_start_time": run_to_iso(start_time),
                    "trace_end_time": run_to_iso(end_time),
                    "trace_status": status,
                    "trace_tags": tags,
                    "number_of_runs": number_of_runs,
                },
            )

            # Trace-level IO
            trace_input_id = f"{trace_id}:trace:input"
            trace_output_id = f"{trace_id}:trace:output"
            input_messages = _extract_messages(inputs)
            output_messages = _extract_messages(outputs)
            self._write(
                """
                MATCH (tr:Trace {id: $trace_id})
                MERGE (ti:Input {id: $trace_input_id})
                  ON CREATE SET ti.trace_id=$trace_id
                MERGE (to:Output {id: $trace_output_id})
                  ON CREATE SET to.trace_id=$trace_id
                MERGE (tr)-[:has_an_input]->(ti)
                MERGE (tr)-[:has_an_output]->(to)
                """,
                {"trace_id": trace_id, "trace_input_id": trace_input_id, "trace_output_id": trace_output_id},
            )
            for idx, msg in enumerate(input_messages or []):
                mid = _message_id(trace_id, trace_id, "trace_in", idx, msg)
                # preserve original fields where available
                src_id = msg.get("id")
                src_type = msg.get("type") or msg.get("role")
                src_example = msg.get("example")
                src_additional = msg.get("additional_kwargs") if isinstance(msg.get("additional_kwargs"), (dict, list)) else None
                src_resp = msg.get("response_metadata") if isinstance(msg.get("response_metadata"), (dict, list)) else None
                self._write(
                    """
                    MATCH (ti:Input {id: $trace_input_id})
                    MERGE (m:Message {id: $mid})
                    SET m.content=$content,
                        m.role=$role,
                        m.msg_id=$src_id,
                        m.type=$src_type,
                        m.example=$src_example,
                        m.additional_kwargs_json=$src_additional_json,
                        m.response_metadata_json=$src_resp_json
                    MERGE (ti)-[:has_message]->(m)
                    """,
                    {"trace_input_id": trace_input_id, "mid": mid, "content": msg.get("content"), "role": msg.get("role"), "src_id": src_id, "src_type": src_type, "src_example": src_example, "src_additional_json": _to_json(src_additional), "src_resp_json": _to_json(src_resp)},
                )
            for idx, msg in enumerate(output_messages or []):
                mid = _message_id(trace_id, trace_id, "trace_out", idx, msg)
                src_id = msg.get("id")
                src_type = msg.get("type") or msg.get("role")
                src_example = msg.get("example")
                src_additional = msg.get("additional_kwargs") if isinstance(msg.get("additional_kwargs"), (dict, list)) else None
                src_resp = msg.get("response_metadata") if isinstance(msg.get("response_metadata"), (dict, list)) else None
                self._write(
                    """
                    MATCH (to:Output {id: $trace_output_id})
                    MERGE (m:Message {id: $mid})
                    SET m.content=$content,
                        m.role=$role,
                        m.msg_id=$src_id,
                        m.type=$src_type,
                        m.example=$src_example,
                        m.additional_kwargs_json=$src_additional_json,
                        m.response_metadata_json=$src_resp_json
                    MERGE (to)-[:has_message]->(m)
                    """,
                    {"trace_output_id": trace_output_id, "mid": mid, "content": msg.get("content"), "role": msg.get("role"), "src_id": src_id, "src_type": src_type, "src_example": src_example, "src_additional_json": _to_json(src_additional), "src_resp_json": _to_json(src_resp)},
                )

            # Agent/LLM already handled for every run above

            # Tools and ToolCalls from messages in outputs
            tool_calls = _extract_tool_calls(outputs)
            for tc in tool_calls:
                tool_name = tc.get("name") or "unknown_tool"
                tc_id = tc.get("id") or _message_id(trace_id, run_id, "toolcall", 0, tc)
                self._write(
                    """
                    MATCH (a:Agent {agent_id: $agent_id})
                    MERGE (t:Tool {name: $tool_name})
                    MERGE (a)-[:has_access_to]->(t)
                    MERGE (tc:ToolCall {id: $tc_id})
                      ON CREATE SET tc.tool_call_json=$tool_call_json, tc.tool_result_json=$tool_result_json
                      ON MATCH SET tc.tool_call_json=$tool_call_json, tc.tool_result_json=$tool_result_json
                    MERGE (t)-[:has_calls]->(tc)
                    """,
                    {
                        "agent_id": agent_id,
                        "tool_name": tool_name,
                        "tc_id": tc_id,
                        "tool_call_json": _to_json({
                            "name": tc.get("name"),
                            "args": tc.get("args"),
                            "id": tc.get("id"),
                            "type": "tool_call",
                        }),
                        "tool_result_json": _to_json(tc.get("result")),
                    },
                )

    def upsert_ingestion_state(self, key: str, last_ts: datetime) -> None:
        cypher = """
        MERGE (s:IngestionState {key: $key})
        SET s.last_ingested_at = $ts
        """
        self._write(cypher, {"key": key, "ts": last_ts.isoformat()})

    def read_ingestion_state(self, key: str) -> Optional[datetime]:
        cypher = "MATCH (s:IngestionState {key: $key}) RETURN s.last_ingested_at AS ts"
        rows = self._read(cypher, {"key": key})
        if rows:
            ts = rows[0].get("ts")
            if ts:
                return datetime.fromisoformat(ts)  # type: ignore[arg-type]
        return None


def run_to_iso(dt: Optional[object]) -> Optional[str]:
    if dt is None:
        return None
    if isinstance(dt, str):
        s = dt.strip()
        # Normalize 'YYYY-MM-DD HH:MM:SS[.fff]' -> 'YYYY-MM-DDTHH:MM:SS[.fff]'
        if len(s) >= 19 and "T" not in s and " " in s[:26]:
            # replace only the first space between date and time
            parts = s.split(" ", 1)
            if len(parts) == 2 and parts[0].count("-") == 2 and ":" in parts[1]:
                s = parts[0] + "T" + parts[1]
        return s
    if isinstance(dt, datetime):
        return dt.isoformat()
    try:
        # LangSmith may return pendulum/arrow-like objects
        return str(dt)
    except Exception:
        return None


def _jsonify(value: Any) -> Any:
    """Recursively convert values to Neo4j-serializable primitives.
    - uuid.UUID -> str
    - datetime -> isoformat str
    - bytes -> base16 str
    - objects with model_dump/dict -> dict
    """
    if value is None:
        return None
    if isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, uuid.UUID):
        return str(value)
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, bytes):
        try:
            return value.decode("utf-8")
        except Exception:
            return value.hex()
    if isinstance(value, dict):
        return {str(_jsonify(k)): _jsonify(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_jsonify(v) for v in value]
    # Try pydantic-like
    if hasattr(value, "model_dump"):
        return _jsonify(value.model_dump())
    if hasattr(value, "dict"):
        try:
            return _jsonify(value.dict())  # type: ignore
        except Exception:
            pass
    # Fallback to string
    return str(value)


def _to_json(value: Any) -> str:
    try:
        return json.dumps(value, ensure_ascii=False, default=str)
    except Exception:
        try:
            return json.dumps(_jsonify(value), ensure_ascii=False, default=str)
        except Exception:
            return json.dumps(str(value))


def _message_id(trace_id: Optional[str], run_id: Optional[str], side: str, idx: int, msg: Dict[str, Any]) -> str:
    base = f"{trace_id}|{run_id}|{side}|{idx}|{str(msg.get('role'))}|{str(msg.get('content'))}"
    return hashlib.sha1(base.encode("utf-8", errors="ignore")).hexdigest()


def _extract_messages(io_obj: Any) -> list[Dict[str, Any]]:
    msgs: list[Dict[str, Any]] = []
    if io_obj is None:
        return msgs
    try:
        if isinstance(io_obj, dict):
            # Common patterns: {"messages": [...]}
            if isinstance(io_obj.get("messages"), list):
                for m in io_obj.get("messages"):
                    content = None
                    role = None
                    if isinstance(m, dict):
                        role = m.get("type") or m.get("role")
                        c = m.get("content")
                        if isinstance(c, str):
                            content = c
                        elif isinstance(c, list):
                            # LangChain content parts
                            parts = []
                            for part in c:
                                if isinstance(part, dict):
                                    if part.get("type") == "text" and part.get("text"):
                                        parts.append(str(part.get("text")))
                                    elif part.get("text"):
                                        parts.append(str(part.get("text")))
                                elif isinstance(part, str):
                                    parts.append(part)
                            content = "\n".join(parts)
                    elif isinstance(m, str):
                        content = m
                    if content is not None:
                        msgs.append({"role": role, "content": content})
            else:
                # Sometimes IO is directly a message-like payload
                if "content" in io_obj and isinstance(io_obj.get("content"), str):
                    msgs.append({"role": io_obj.get("role"), "content": io_obj.get("content")})
        elif isinstance(io_obj, list):
            for m in io_obj:
                if isinstance(m, dict) and isinstance(m.get("content"), str):
                    msgs.append({"role": m.get("role") or m.get("type"), "content": m.get("content")})
                elif isinstance(m, str):
                    msgs.append({"role": None, "content": m})
    except Exception:
        # Best-effort; ignore parsing errors
        pass
    return msgs


def _extract_full_messages(io_obj: Any) -> list[Dict[str, Any]]:
    msgs: list[Dict[str, Any]] = []
    if io_obj is None:
        return msgs
    try:
        # Normalize potential list-of-lists structure in LangChain kwargs
        def _flatten_messages(mv: Any) -> list:
            if isinstance(mv, list) and mv and isinstance(mv[0], list):
                result = []
                for sub in mv:
                    if isinstance(sub, list):
                        result.extend(sub)
                return result
            return mv if isinstance(mv, list) else []

        if isinstance(io_obj, dict):
            mv = io_obj.get("messages")
            mv = _flatten_messages(mv)
            if isinstance(mv, list) and mv:
                for m in mv:
                    # LangChain serialized message: {id: [...], kwargs: {...}, type: 'constructor', ...}
                    if isinstance(m, dict) and ("kwargs" in m or "id" in m):
                        raw = m
                        id_path = None
                        msg_id = None
                        msg_type = None
                        role = None
                        content = None
                        if isinstance(m.get("id"), list) and m.get("id"):
                            try:
                                id_elems = [str(x) for x in m.get("id")]
                                id_path = "/".join(id_elems)
                                msg_type = id_elems[-1]
                            except Exception:
                                pass
                        kwargs = m.get("kwargs") if isinstance(m.get("kwargs"), dict) else {}
                        # Prefer kwargs.type for role/type when present
                        if isinstance(kwargs, dict):
                            content = kwargs.get("content")
                            msg_id = kwargs.get("id")
                            role = kwargs.get("type") or role
                        # Fallbacks
                        if not role:
                            role = m.get("type") or msg_type
                        # Normalize common message classes
                        if role in ("SystemMessage", "HumanMessage", "AIMessage", "ToolMessage"):
                            msg_type = role
                        # Allow OpenAI-like structure nested in kwargs
                        if content is None and isinstance(kwargs, dict) and isinstance(kwargs.get("content"), (str, list)):
                            c = kwargs.get("content")
                            if isinstance(c, str):
                                content = c
                            elif isinstance(c, list):
                                parts = []
                                for part in c:
                                    if isinstance(part, dict):
                                        if part.get("type") == "text" and part.get("text"):
                                            parts.append(str(part.get("text")))
                                        elif part.get("text"):
                                            parts.append(str(part.get("text")))
                                    elif isinstance(part, str):
                                        parts.append(part)
                                content = "\n".join(parts)
                        msgs.append({
                            "role": role,
                            "type": msg_type or role,
                            "content": content,
                            "msg_id": msg_id,
                            "id_path": id_path,
                            "raw": raw,
                            "additional_kwargs": kwargs.get("additional_kwargs") if isinstance(kwargs, dict) else None,
                            "response_metadata": kwargs.get("response_metadata") if isinstance(kwargs, dict) else None,
                        })
                    # OpenAI-style message dict
                    elif isinstance(m, dict) and ("role" in m or "content" in m):
                        content = m.get("content")
                        role = m.get("role")
                        msg_type = m.get("type") or role
                        msgs.append({
                            "role": role,
                            "type": msg_type,
                            "content": content,
                            "msg_id": m.get("id"),
                            "id_path": None,
                            "raw": m,
                            "additional_kwargs": m.get("additional_kwargs") if isinstance(m.get("additional_kwargs"), (dict, list)) else None,
                            "response_metadata": m.get("response_metadata") if isinstance(m.get("response_metadata"), (dict, list)) else None,
                        })
                    elif isinstance(m, str):
                        msgs.append({
                            "role": None,
                            "type": None,
                            "content": m,
                            "msg_id": None,
                            "id_path": None,
                            "raw": m,
                        })
        elif isinstance(io_obj, list):
            # Already a list of message-like dicts
            mv = _flatten_messages(io_obj)
            for m in mv:
                if isinstance(m, dict):
                    content = m.get("content")
                    role = m.get("role") or m.get("type")
                    msgs.append({
                        "role": role,
                        "type": m.get("type") or role,
                        "content": content,
                        "msg_id": m.get("id"),
                        "id_path": None,
                        "raw": m,
                        "additional_kwargs": m.get("additional_kwargs") if isinstance(m.get("additional_kwargs"), (dict, list)) else None,
                        "response_metadata": m.get("response_metadata") if isinstance(m.get("response_metadata"), (dict, list)) else None,
                    })
                elif isinstance(m, str):
                    msgs.append({
                        "role": None,
                        "type": None,
                        "content": m,
                        "msg_id": None,
                        "id_path": None,
                        "raw": m,
                    })
    except Exception:
        pass
    return msgs


def _stable_agent_id(trace_id: Optional[str]) -> str:
    # One agent per trace (as per user's spec) – make it stable across re-ingestion
    return f"agent:{trace_id}"


def _json_clean(value: Any) -> Any:
    """Return a Neo4j-friendly primitive structure (dict/list/str/num/bool/None)."""
    return _jsonify(value)


def _extract_tool_calls(outputs: Any) -> list[Dict[str, Any]]:
    """Extract tool calls and results from LangSmith-like outputs messages.
    Returns list of {name, args, id, result}.
    """
    results: list[Dict[str, Any]] = []
    try:
        if not isinstance(outputs, dict):
            return results
        msgs = outputs.get("messages")
        if not isinstance(msgs, list):
            return results
        # Build index of tool messages by tool_call_id or name
        tool_msgs_by_id: Dict[str, Dict[str, Any]] = {}
        tool_msgs_by_name: Dict[str, Dict[str, Any]] = {}
        for m in msgs:
            if isinstance(m, dict) and (m.get("type") == "tool" or m.get("type") == "ToolMessage"):
                tcid = m.get("tool_call_id") or m.get("id")
                if tcid:
                    tool_msgs_by_id[str(tcid)] = m
                nm = m.get("name")
                if nm:
                    tool_msgs_by_name[str(nm)] = m
        # Find AI messages with tool_calls
        for m in msgs:
            if not isinstance(m, dict):
                continue
            if (m.get("type") == "ai" or m.get("type") == "AIMessage") and isinstance(m.get("additional_kwargs"), dict):
                tk = m["additional_kwargs"].get("tool_calls")
                if not isinstance(tk, list):
                    continue
                for tc in tk:
                    if not isinstance(tc, dict):
                        continue
                    func = tc.get("function") or {}
                    name = func.get("name") if isinstance(func, dict) else tc.get("name")
                    args_raw = func.get("arguments") if isinstance(func, dict) else tc.get("arguments")
                    try:
                        args = json.loads(args_raw) if isinstance(args_raw, str) else args_raw
                    except Exception:
                        args = args_raw
                    tc_id = tc.get("id")
                    # Pair with tool result
                    tool_msg = None
                    if tc_id and str(tc_id) in tool_msgs_by_id:
                        tool_msg = tool_msgs_by_id[str(tc_id)]
                    elif name and str(name) in tool_msgs_by_name:
                        tool_msg = tool_msgs_by_name[str(name)]
                    result_content = tool_msg.get("content") if isinstance(tool_msg, dict) else None
                    results.append({
                        "name": name,
                        "args": args,
                        "id": tc_id,
                        "result": result_content,
                    })
    except Exception:
        pass
    return results
