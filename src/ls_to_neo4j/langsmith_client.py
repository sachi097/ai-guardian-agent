from __future__ import annotations

from datetime import datetime
from typing import Dict, Generator, Iterable, List, Optional

from langsmith import Client


class LangSmithService:
    def __init__(
        self,
        api_key: Optional[str] = None,
        endpoint: Optional[str] = None,
    ) -> None:
        # Installed langsmith version does not accept organization_id in Client()
        self.client = Client(api_key=api_key, api_url=endpoint)

    def list_projects(self) -> List[Dict]:
        results: List[Dict] = []
        for p in self.client.list_projects():
            if isinstance(p, dict):
                results.append(p)
            else:
                data = None
                if hasattr(p, "model_dump"):
                    data = p.model_dump()
                elif hasattr(p, "dict"):
                    try:
                        data = p.dict()  # type: ignore
                    except Exception:
                        data = None
                if not isinstance(data, dict):
                    # minimal fallback
                    try:
                        data = {
                            "id": getattr(p, "id", None),
                            "name": getattr(p, "name", None),
                        }
                    except Exception:
                        data = {"name": str(p)}
                results.append(data)
        return results

    def iter_runs(
        self,
        project_name: Optional[str] = None,
        start_time: Optional[datetime] = None,
        end_time: Optional[datetime] = None,
        limit: Optional[int] = None,
        run_type: Optional[str] = None,
        filter: Optional[str] = None,
        **kwargs,
    ) -> Iterable[Dict]:
        """Yield runs using LangSmith list_runs with optional filters.
        Fields per https://docs.langchain.com/langsmith/run-data-format
        """
        params = {
            "project_name": project_name,
            "start_time": start_time,
            "end_time": end_time,
            "run_type": run_type,
            "filter": filter,
            **kwargs,
        }
        # Remove None values to avoid API issues
        params = {k: v for k, v in params.items() if v is not None}
        for run in self.client.list_runs(limit=limit, **params):
            # Normalize Pydantic Run model to dict for downstream .get() access
            if isinstance(run, dict):
                yield run
            else:
                data = None
                if hasattr(run, "model_dump"):
                    data = run.model_dump()
                elif hasattr(run, "dict"):
                    data = run.dict()  # type: ignore
                else:
                    try:
                        data = {k: getattr(run, k) for k in dir(run) if not k.startswith("_")}
                    except Exception:
                        data = {"id": str(run)}
                yield data

    def get_run(self, run_id: str) -> Dict:
        r = self.client.read_run(run_id)
        if isinstance(r, dict):
            return r
        if hasattr(r, "model_dump"):
            return r.model_dump()
        if hasattr(r, "dict"):
            return r.dict()  # type: ignore
        return {k: getattr(r, k) for k in dir(r) if not k.startswith("_")}
