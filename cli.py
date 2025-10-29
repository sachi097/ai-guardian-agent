from __future__ import annotations

import sys
from datetime import datetime
from typing import Optional

import typer
from rich import print

from .config import SETTINGS
from .ingest import ingest
from .langsmith_client import LangSmithService
from .neo4j_client import Neo4jConfig, Neo4jService
import json
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta

app = typer.Typer(add_completion=False, no_args_is_help=True)


@app.command()
def sync(
    project: Optional[str] = typer.Option(None, help="Project name to sync. If omitted, syncs all projects."),
    since: Optional[str] = typer.Option(None, help="ISO8601 start timestamp; if omitted uses stored state."),
    limit: Optional[int] = typer.Option(None, help="Max runs to fetch per project."),
):
    eff_project = project or SETTINGS.default_project
    eff_since = None
    if since or SETTINGS.default_since:
        eff_since = datetime.fromisoformat((since or SETTINGS.default_since))
    eff_limit = limit or (SETTINGS.default_limit or None)

    print(f"[bold cyan]Sync starting[/bold cyan] project={eff_project} since={eff_since} limit={eff_limit}")
    ingest(project=eff_project, since=eff_since, limit=eff_limit)
    print("[bold green]Sync completed[/bold green]")


@app.command("list-runs")
def list_runs(
    project: Optional[str] = typer.Option(None, help="Project name to list runs from."),
    since: Optional[str] = typer.Option(None, help="ISO8601 start timestamp to filter."),
    limit: Optional[int] = typer.Option(10, help="Max runs to fetch."),
    run_type: Optional[str] = typer.Option(None, help="Optional run type filter (llm, chain, tool, etc)."),
):
    eff_project = project or SETTINGS.default_project
    eff_since = datetime.fromisoformat(since) if since else None

    ls = LangSmithService(
        api_key=SETTINGS.langsmith_api_key,
        endpoint=SETTINGS.langsmith_endpoint,
    )
    print(f"[bold cyan]Listing runs[/bold cyan] project={eff_project} since={eff_since} limit={limit} type={run_type}")
    count = 0
    for run in ls.iter_runs(project_name=eff_project, start_time=eff_since, limit=limit, run_type=run_type):
        rid = run.get("id") or run.get("run_id")
        meta = run.get("metadata") or {}
        meta_keys = list(meta.keys())
        print(
            {
                "id": str(rid),
                "name": run.get("name"),
                "type": run.get("run_type"),
                "status": run.get("status"),
                "start_time": str(run.get("start_time")),
                "end_time": str(run.get("end_time")),
                "tags": run.get("tags"),
                "metadata_keys": meta_keys,
            }
        )
        count += 1
    print(f"[bold green]Total runs listed: {count}[/bold green]")


@app.command("show-run")
def show_run(
    run_id: str = typer.Argument(..., help="Run ID to fetch."),
):
    ls = LangSmithService(
        api_key=SETTINGS.langsmith_api_key,
        endpoint=SETTINGS.langsmith_endpoint,
    )
    run = ls.get_run(run_id)
    print("[bold cyan]Run[/bold cyan]")
    print(json.dumps(run, indent=2, default=str))
    print("[bold cyan]Metadata[/bold cyan]")
    print(json.dumps(run.get("metadata") or {}, indent=2, default=str))


@app.command("export-flattened")
def export_flattened(
    project: Optional[str] = typer.Option(None, help="Project name to export traces from."),
    days: int = typer.Option(30, help="Number of days back to include."),
    batch_size: int = typer.Option(50, help="Batch size for fetching root runs."),
    max_workers: int = typer.Option(2, help="Max worker threads when fetching root runs."),
    out: Optional[str] = typer.Option(None, help="Optional path to write JSON lines output."),
):
    """Export a flattened trace view: one row per trace/root run with aggregated child tool usage.
    Output: JSON lines, each with {run_id, run_name, run_type, inputs, outputs, tools_involved}.
    """
    eff_project = project or SETTINGS.default_project
    if not eff_project:
        print("[bold red]Project is required (pass --project or set DEFAULT_PROJECT)[/bold red]")
        raise typer.Exit(code=1)

    ls = LangSmithService(
        api_key=SETTINGS.langsmith_api_key,
        endpoint=SETTINGS.langsmith_endpoint,
    )

    start_time = datetime.now() - timedelta(days=days)
    print(f"[bold cyan]Exporting flattened traces[/bold cyan] project={eff_project} since={start_time.isoformat()} ...")

    tool_runs_by_parent: dict[str, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
    trace_ids: list[str] = []
    # List tool runs with minimal select fields
    for run in ls.iter_runs(
        project_name=eff_project,
        start_time=start_time,
        run_type="tool",
        select=["trace_id", "name", "run_type"],
    ):
        trace_id = str(run.get("trace_id"))
        name = str(run.get("name"))
        if trace_id:
            tool_runs_by_parent[trace_id]["tools_involved"].add(name)
    trace_ids = list(tool_runs_by_parent.keys())

    # Fetch root runs in batches concurrently
    def fetch_batch(ids: list[str]):
        results = []
        for root in ls.iter_runs(
            project_name=eff_project,
            run_ids=ids,  # type: ignore[arg-type]
            select=["id", "trace_id", "name", "inputs", "outputs", "run_type", "extra", "tags"],
        ):
            results.append(root)
        return results

    batches = [trace_ids[i : i + batch_size] for i in range(0, len(trace_ids), batch_size)]
    data = []
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = [pool.submit(fetch_batch, b) for b in batches]
        for fut in futures:
            root_runs = fut.result()
            for root_run in root_runs:
                rid = str(root_run.get("id"))
                trace_id = str(root_run.get("trace_id")) if root_run.get("trace_id") else rid
                agg = tool_runs_by_parent.get(rid, {})
                tools = sorted(list(agg.get("tools_involved", set())))
                data.append(
                    {
                        "run_id": rid,
                        "trace_id": trace_id,
                        "run_name": root_run.get("name"),
                        "run_type": root_run.get("run_type"),
                        "inputs": root_run.get("inputs"),
                        "outputs": root_run.get("outputs"),
                        "metadata": root_run.get("metadata") or root_run.get("extra") or {},
                        "tools_involved": tools,
                    }
                )

    # Output
    if out:
        with open(out, "w", encoding="utf-8") as f:
            for row in data:
                f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
        print(f"[bold green]Wrote {len(data)} rows to {out}[/bold green]")
    else:
        for row in data[:10]:
            print(json.dumps(row, indent=2, default=str))
        if len(data) > 10:
            print(f"[dim]... {len(data)-10} more rows (use --out to write all)[/dim]")

@app.command("export-traces")
def export_traces(
    project: Optional[str] = typer.Option(None, help="Project to export."),
    days: int = typer.Option(30, help="How many days back to consider when discovering traces."),
    limit_traces: Optional[int] = typer.Option(None, help="Optional max number of traces to export."),
    out: str = typer.Option("all_traces_grouped.json", help="Output JSON file with traces array (each trace is an array of runs)."),
    jsonl_out: Optional[str] = typer.Option(None, help="Optional JSONL output path (one run per line) if you also want flat output."),
):
    """Discover recent traces automatically and export ALL runs for each trace.
    Default output is grouped JSON: { "traces": [ [runs...], [runs...] ] }.
    Optionally also write a flat JSONL via --jsonl-out.
    """
    eff_project = project or SETTINGS.default_project
    if not eff_project:
        print("[bold red]Project is required (pass --project or set DEFAULT_PROJECT)[/bold red]")
        raise typer.Exit(code=1)

    ls = LangSmithService(
        api_key=SETTINGS.langsmith_api_key,
        endpoint=SETTINGS.langsmith_endpoint,
    )

    start_time = datetime.now() - timedelta(days=days)
    print(f"[bold cyan]Discovering traces[/bold cyan] project={eff_project} since={start_time.isoformat()} ...")

    # Step 1: list runs to derive unique root trace_ids (parent_run_id is None)
    discovery_select = [
        "id",
        "trace_id",
        "parent_run_id",
        "name",
        "run_type",
        "start_time",
    ]
    root_trace_ids: list[str] = []
    seen = set()
    for r in ls.iter_runs(project_name=eff_project, start_time=start_time, select=discovery_select):
        if r.get("parent_run_id") is None and r.get("trace_id"):
            tid = str(r.get("trace_id"))
            if tid not in seen:
                seen.add(tid)
                root_trace_ids.append(tid)
                if limit_traces and len(root_trace_ids) >= limit_traces:
                    break

    print(f"[bold cyan]Found {len(root_trace_ids)} traces[/bold cyan]")

    # Step 2: for each trace_id, fetch all runs and write as JSONL
    select_fields = [
        "id",
        "trace_id",
        "name",
        "run_type",
        "parent_run_id",
        "start_time",
        "end_time",
        "status",
        "inputs_preview",
        "outputs_preview",
        "inputs",
        "outputs",
        "extra",
        "tags",
        "child_run_ids",
    ]

    count_runs = 0
    traces: list[list[dict]] = []
    # Optional JSONL writer
    jsonl_file = open(jsonl_out, "w", encoding="utf-8") if jsonl_out else None
    try:
        for tid in root_trace_ids:
            runs_list: list[dict] = []
            for r in ls.iter_runs(project_name=eff_project, trace_id=tid, select=select_fields):
                row = {
                    "id": r.get("id"),
                    "trace_id": r.get("trace_id"),
                    "name": r.get("name"),
                    "run_type": r.get("run_type"),
                    "parent_run_id": r.get("parent_run_id"),
                    "start_time": r.get("start_time"),
                    "end_time": r.get("end_time"),
                    "status": r.get("status"),
                    "inputs": r.get("inputs"),
                    "inputs_preview": r.get("inputs_preview"),
                    "outputs": r.get("outputs"),
                    "outputs_preview": r.get("outputs_preview"),
                    "metadata": r.get("metadata") or r.get("extra") or {},
                    "tags": r.get("tags") or [],
                    "child_run_ids": r.get("child_run_ids") or [],
                }
                runs_list.append(row)
                count_runs += 1
                if jsonl_file:
                    jsonl_file.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
            # Sort within a trace by start_time for readability
            runs_list.sort(key=lambda x: str(x.get("start_time") or ""))
            traces.append(runs_list)
    finally:
        if jsonl_file:
            jsonl_file.close()

    with open(out, "w", encoding="utf-8") as f:
        json.dump({"traces": traces}, f, ensure_ascii=False, indent=2, default=str)

    print(f"[bold green]Wrote {count_runs} runs from {len(root_trace_ids)} traces to {out}[/bold green]")


@app.command("export-trace")
def export_trace(
    trace_id: Optional[str] = typer.Option(None, help="Trace ID to export runs for."),
    root_run_id: Optional[str] = typer.Option(None, help="Root run ID (if unknown trace_id)."),
    project: Optional[str] = typer.Option(None, help="Project name."),
    out: Optional[str] = typer.Option(None, help="Output file (JSON). If omitted, prints first items."),
):
    """Export ALL runs within a trace (hierarchy and metadata).
    Attempts fast path by filtering on trace_id; falls back to recursive crawl from root_run_id.
    Each item includes: id, trace_id, name, run_type, parent_run_id, start/end/status, inputs/outputs previews, extra(metadata), tags, child_run_ids.
    """
    eff_project = project or SETTINGS.default_project
    if not eff_project:
        print("[bold red]Project is required (pass --project or set DEFAULT_PROJECT)[/bold red]")
        raise typer.Exit(code=1)

    ls = LangSmithService(
        api_key=SETTINGS.langsmith_api_key,
        endpoint=SETTINGS.langsmith_endpoint,
    )

    # Resolve trace_id from root_run_id if needed
    if not trace_id and root_run_id:
        rr = ls.get_run(root_run_id)
        trace_id = str(rr.get("trace_id") or rr.get("id"))
    if not trace_id and not root_run_id:
        print("[bold red]Provide --trace-id or --root-run-id[/bold red]")
        raise typer.Exit(code=1)

    select_fields = [
        "id",
        "trace_id",
        "name",
        "run_type",
        "parent_run_id",
        "start_time",
        "end_time",
        "status",
        "inputs_preview",
        "outputs_preview",
        "inputs",
        "outputs",
        "extra",
        "tags",
        "child_run_ids",
    ]

    # Try direct list by trace_id
    runs: list[dict] = []
    try:
        for r in ls.iter_runs(project_name=eff_project, trace_id=trace_id, select=select_fields):
            runs.append(r)
    except Exception:
        runs = []

    # Fallback: crawl from root_run_id if direct filter failed or returned empty
    if not runs:
        if not root_run_id:
            # try read root from trace_id == run_id
            root_run_id = trace_id
        visited = set()
        queue = [root_run_id]
        while queue:
            batch = []
            while queue and len(batch) < 50:
                rid = queue.pop(0)
                if rid and rid not in visited:
                    visited.add(rid)
                    batch.append(rid)
            if not batch:
                break
            for r in ls.iter_runs(project_name=eff_project, run_ids=batch, select=select_fields):
                runs.append(r)
                for cid in (r.get("child_run_ids") or []):
                    if cid not in visited:
                        queue.append(str(cid))

    # Normalize minimal output with metadata
    out_items = []
    for r in runs:
        out_items.append(
            {
                "id": r.get("id"),
                "trace_id": r.get("trace_id"),
                "name": r.get("name"),
                "run_type": r.get("run_type"),
                "parent_run_id": r.get("parent_run_id"),
                "start_time": r.get("start_time"),
                "end_time": r.get("end_time"),
                "status": r.get("status"),
                "inputs": r.get("inputs"),
                "inputs_preview": r.get("inputs_preview"),
                "outputs": r.get("outputs"),
                "outputs_preview": r.get("outputs_preview"),
                "metadata": r.get("metadata") or r.get("extra") or {},
                "tags": r.get("tags") or [],
                "child_run_ids": r.get("child_run_ids") or [],
            }
        )

    # Sort by start_time if available
    out_items.sort(key=lambda x: str(x.get("start_time") or ""))

    if out:
        with open(out, "w", encoding="utf-8") as f:
            json.dump(out_items, f, ensure_ascii=False, indent=2, default=str)
        print(f"[bold green]Wrote {len(out_items)} runs to {out}[/bold green]")
        print(f"Project={eff_project} Trace={trace_id}")
    else:
        for item in out_items[:10]:
            print(json.dumps(item, indent=2, default=str))
        if len(out_items) > 10:
            print(f"[dim]... {len(out_items)-10} more runs (use --out to write all)[/dim]")


@app.command("ingest-traces-live")
def ingest_traces_live(
    project: Optional[str] = typer.Option(None, help="Project to ingest from LangSmith."),
    days: int = typer.Option(30, help="Window of days back to discover traces."),
    limit_traces: Optional[int] = typer.Option(None, help="Max number of traces to ingest."),
    max_workers: int = typer.Option(4, help="Parallelism for per-trace ingestion."),
):
    """Discover recent traces from LangSmith and ingest each trace on-the-fly into Neo4j.
    For each discovered trace_id, fetch all runs in that trace and immediately call upsert_run_graph()
    for each run, producing the exact schema (Trace/Run/Agent/LLM, Trace IO/messages, Tools/ToolCalls).
    """
    eff_project = project or SETTINGS.default_project
    if not eff_project:
        print("[bold red]Project is required (pass --project or set DEFAULT_PROJECT)[/bold red]")
        raise typer.Exit(code=1)

    ls = LangSmithService(
        api_key=SETTINGS.langsmith_api_key,
        endpoint=SETTINGS.langsmith_endpoint,
    )

    start_time = datetime.now() - timedelta(days=days)
    print(f"[bold cyan]Discovering traces[/bold cyan] project={eff_project} since={start_time.isoformat()} ...")

    # Step 1: discover root traces
    discovery_select = [
        "id",
        "trace_id",
        "parent_run_id",
        "name",
        "run_type",
        "start_time",
    ]
    root_trace_ids: list[str] = []
    seen = set()
    for r in ls.iter_runs(project_name=eff_project, start_time=start_time, select=discovery_select):
        if r.get("parent_run_id") is None and r.get("trace_id"):
            tid = str(r.get("trace_id"))
            if tid not in seen:
                seen.add(tid)
                root_trace_ids.append(tid)
                if limit_traces and len(root_trace_ids) >= limit_traces:
                    break

    print(f"[bold cyan]Found {len(root_trace_ids)} traces[/bold cyan]")

    # Step 2: ingest each trace concurrently, run-by-run
    select_fields = [
        "id",
        "trace_id",
        "name",
        "run_type",
        "parent_run_id",
        "start_time",
        "end_time",
        "status",
        "inputs",
        "outputs",
        "extra",
        "tags",
        "child_run_ids",
    ]

    neo = Neo4jService(
        Neo4jConfig(
            uri=SETTINGS.neo4j_uri,
            user=SETTINGS.neo4j_user,
            password=SETTINGS.neo4j_password,
            database=SETTINGS.neo4j_database,
        )
    )

    def ingest_one_trace(tid: str) -> int:
        count = 0
        try:
            # Fetch all runs for this trace
            runs: list[dict] = []
            for r in ls.iter_runs(project_name=eff_project, trace_id=tid, select=select_fields):
                runs.append(r)
            # Sort for determinism
            runs.sort(key=lambda x: str(x.get("start_time") or ""))
            # Ingest each run immediately
            for run in runs:
                neo.upsert_run_graph(eff_project, run)
                count += 1
            print(f"[green]Ingested {count} runs for trace {tid}[/green]")
        except Exception as e:
            print(f"[red]Failed to ingest trace {tid}: {e}[/red]")
        return count

    try:
        neo.ensure_constraints()
        total = 0
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            for c in pool.map(ingest_one_trace, root_trace_ids):
                total += c
        print(f"[bold green]Live ingested {total} runs across {len(root_trace_ids)} traces[/bold green]")
    finally:
        neo.close()


@app.command("import-grouped")
def import_grouped(
    file: str = typer.Argument(..., help="Path to all_traces_grouped.json (schema: {\"traces\": [[runs...], ...]})"),
    project: Optional[str] = typer.Option(None, help="Project name to associate runs with (defaults to DEFAULT_PROJECT)"),
):
    """Import a grouped traces JSON file and create/update the Neo4j graph.
    This uses the same upsert_run_graph logic used for live LangSmith ingestion,
    but reads runs from the local JSON file.
    """
    eff_project = project or SETTINGS.default_project or "local-import"
    print(f"[bold cyan]Importing grouped traces[/bold cyan] file={file} project={eff_project}")

    with open(file, "r", encoding="utf-8") as f:
        data = json.load(f)

    traces = data.get("traces") or []

    neo = Neo4jService(
        Neo4jConfig(
            uri=SETTINGS.neo4j_uri,
            user=SETTINGS.neo4j_user,
            password=SETTINGS.neo4j_password,
            database=SETTINGS.neo4j_database,
        )
    )
    try:
        neo.ensure_constraints()
        total = 0
        for runs in traces:
            if not isinstance(runs, list):
                continue
            for run in runs:
                if not isinstance(run, dict):
                    continue
                neo.upsert_run_graph(eff_project, run)
                total += 1
        print(f"[bold green]Imported {total} runs from {len(traces)} traces[/bold green]")
    finally:
        neo.close()

if __name__ == "__main__":
    app()
