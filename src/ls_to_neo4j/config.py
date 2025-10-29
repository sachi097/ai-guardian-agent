import os
from dataclasses import dataclass
from datetime import datetime
from typing import Optional

from dotenv import load_dotenv

load_dotenv()


def _getenv(name: str, default: Optional[str] = None) -> Optional[str]:
    val = os.getenv(name)
    return val if (val is not None and val != "") else default


@dataclass
class Settings:
    # LangSmith
    langsmith_api_key: str = _getenv("LANGSMITH_API_KEY", "")
    langsmith_endpoint: str = _getenv("LANGSMITH_ENDPOINT", "https://api.smith.langchain.com")
    langsmith_org_id: Optional[str] = _getenv("LANGSMITH_ORG_ID")

    # Neo4j
    neo4j_uri: str = _getenv("NEO4J_URI", "neo4j://localhost:7687")
    neo4j_user: str = _getenv("NEO4J_USER", "neo4j")
    neo4j_password: str = _getenv("NEO4J_PASSWORD", "neo4j")
    neo4j_database: Optional[str] = _getenv("NEO4J_DATABASE", "neo4j")

    # Defaults
    default_project: Optional[str] = _getenv("DEFAULT_PROJECT")
    default_since: Optional[str] = _getenv("DEFAULT_SINCE")  # ISO8601
    default_limit: Optional[int] = int(_getenv("DEFAULT_LIMIT", "0") or 0)


SETTINGS = Settings()
