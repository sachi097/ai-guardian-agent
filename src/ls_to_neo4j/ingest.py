from __future__ import annotations

from datetime import datetime
from typing import Optional

from tqdm import tqdm

from .config import SETTINGS
from .langsmith_client import LangSmithService
from .neo4j_client import Neo4jConfig, Neo4jService


def ingest(
    project: Optional[str] = None,
    since: Optional[datetime] = None,
    limit: Optional[int] = None,
) -> None:
    ls = LangSmithService(
        api_key=SETTINGS.langsmith_api_key,
        endpoint=SETTINGS.langsmith_endpoint,
    )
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

        # Resolve project name or iterate all
        projects = [project] if project else [p["name"] for p in ls.list_projects()]

        for proj in projects:
            state_key = f"langsmith:{proj}"
            effective_since = since
            previous = neo.read_ingestion_state(state_key)
            if effective_since is None and previous is not None:
                effective_since = previous

            runs_iter = ls.iter_runs(project_name=proj, start_time=effective_since, limit=limit)
            count = 0
            for run in tqdm(runs_iter, desc=f"Ingesting {proj}"):
                neo.upsert_run_graph(proj, run)
                count += 1
                # Track the max end_time as last_ingested_at
                end = run.get("end_time") or run.get("start_time")
                if end:
                    try:
                        neo.upsert_ingestion_state(state_key, _to_dt(end))
                    except Exception:
                        pass
            # Optionally, finalize state using current time if no runs
            if count == 0:
                neo.upsert_ingestion_state(state_key, datetime.utcnow())
    finally:
        neo.close()


def _to_dt(dt_like) -> datetime:
    if isinstance(dt_like, datetime):
        return dt_like
    # Try ISO parse
    return datetime.fromisoformat(str(dt_like))
