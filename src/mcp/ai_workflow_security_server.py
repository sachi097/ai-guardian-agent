import os
import json
from typing import List, Optional, Dict, Any

from neo4j import GraphDatabase
from pyvis.network import Network
from fastmcp import FastMCP
import boto3
from langchain_aws import BedrockEmbeddings


# Environment-driven Neo4j configuration
NEO4J_URI = os.environ.get("NEO4J_URI")
NEO4J_USERNAME = os.environ.get("NEO4J_USERNAME") or os.environ.get("NEO4J_USER")
NEO4J_PASSWORD = os.environ.get("NEO4J_PASSWORD")
NEO4J_DATABASE = os.environ.get("NEO4J_DATABASE")

if not NEO4J_URI or not NEO4J_USERNAME or not NEO4J_PASSWORD:
    raise RuntimeError("NEO4J_URI, NEO4J_USERNAME/NEO4J_USER, and NEO4J_PASSWORD must be set in the environment.")


def get_driver():
    return GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USERNAME, NEO4J_PASSWORD))


# Optional Bedrock embeddings (server-side) so clients need not supply vectors
_EMBEDDINGS = None
_BEDROCK_REGION = os.environ.get("MODEL_REGION")
_AWS_EMBEDDING_MODEL_ID = os.environ.get("AWS_EMBEDDING_MODEL_ID", "amazon.titan-embed-text-v2:0")


def get_embeddings() -> Optional[BedrockEmbeddings]:
    global _EMBEDDINGS
    if _EMBEDDINGS is not None:
        return _EMBEDDINGS
    if not _BEDROCK_REGION:
        return None
    client = boto3.client("bedrock-runtime", _BEDROCK_REGION)
    _EMBEDDINGS = BedrockEmbeddings(client=client, model_id=_AWS_EMBEDDING_MODEL_ID, region_name=_BEDROCK_REGION)
    return _EMBEDDINGS


def embed_text(text: str) -> Optional[List[float]]:
    emb = get_embeddings()
    if emb is None:
        return None
    vecs = emb.embed_documents([text or ""])  # returns List[List[float]]
    return vecs[0] if vecs else None


def run_cypher(query: str, params: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
    params = params or {}
    with get_driver().session(database=NEO4J_DATABASE) as session:
        records = session.run(query, params)
        return [r.data() for r in records]


def vector_query_nodes(index_name: str, embedding: List[float], k: int = 5) -> List[Dict[str, Any]]:
    # Neo4j native vector index query; assumes the index exists on label/property created earlier by your pipeline
    query = (
        "CALL db.index.vector.queryNodes($index_name, $k, $embedding) "
        "YIELD node, score RETURN score, node.text AS text, node.metadata AS metadata LIMIT $k"
    )
    return run_cypher(query, {"index_name": index_name, "k": k, "embedding": embedding})


def render_graph_from_rows(rows: List[Dict[str, Any]]) -> str:
    """
    Render a PyVis HTML graph using rows returned by a Cypher projection with columns:
      n_labels, n_id, n_props, r_type, r_id, r_props, m_labels, m_id, m_props
    """
    net = Network(height="600px", width="100%", directed=True, bgcolor="#FFFFFF")
    net.toggle_physics(True)
    added = set()

    def labelize(labels):
        if isinstance(labels, (list, tuple)):
            return ":".join(labels)
        return str(labels)

    def fmt_props(props):
        props = props or {}
        items = []
        for i, (k, v) in enumerate(props.items()):
            if i >= 10:
                break
            items.append(f"{k}: {v if isinstance(v, (str, int, float, bool)) else json.dumps(v) }")
        return "\n".join(items)

    for r in rows:
        n_id = r.get("n_id"); m_id = r.get("m_id")
        n_labels = labelize(r.get("n_labels")); m_labels = labelize(r.get("m_labels"))
        n_props = r.get("n_props") or {}; m_props = r.get("m_props") or {}
        r_type = r.get("r_type") or "rel"
        if n_id and n_id not in added:
            net.add_node(n_id, label=n_labels, title=fmt_props(n_props), shape="dot")
            added.add(n_id)
        if m_id and m_id not in added:
            net.add_node(m_id, label=m_labels, title=fmt_props(m_props), shape="dot")
            added.add(m_id)
        if n_id and m_id:
            net.add_edge(n_id, m_id, label=r_type)
    return net.generate_html()


mcp = FastMCP("ai-workflow-security")


@mcp.tool(
    name="hybrid_retrieve",
    description=(
        "Hybrid retriever over Neo4j graph + vector index. "
        "Inputs: a Cypher query (required) and optional query_embedding or query_text (for vector search). "
        "Returns: graph_rows from Cypher and retrieved from vector index (guardian_all_index).\n\n"
        "Examples:\n"
        "- Cypher to fetch tool call results:\n"
        "  MATCH (:Trace)-[:has_a_run]->(:Run)-[:has_a_agent]->(:Agent)-[:has_access_to]->(:Tool)-[:has_calls]->(tc:ToolCall)\n"
        "  RETURN tc LIMIT 10\n"
        "- Cypher to fetch platform properties:\n"
        "  MATCH (p:Platform) RETURN properties(p) AS platform LIMIT 5\n"
        "- Vector query: pass query_embedding (list of floats) or query_text (string) and k to search index 'guardian_all_index'.\n"
        "  If query_text is provided and Bedrock env is configured, the server will embed it automatically."
    ),
)
def hybrid_retrieve(cypher: str, k: int = 5, query_embedding: Optional[List[float]] = None, query_text: Optional[str] = None) -> Dict[str, Any]:
    """
    Run the provided Cypher against Neo4j and optionally a vector similarity search over 'guardian_all_index'.
    - cypher: Cypher to execute for graph context.
    - k: top-k vector results to return (default 5).
    - query_embedding: embedding vector for the query; if provided, performs vector similarity query.
    - query_text: plaintext query; if provided and Bedrock env is configured, server computes embedding.
    """
    rows = run_cypher(cypher)
    retrieved = []
    if query_embedding is None and query_text:
        try:
            query_embedding = embed_text(query_text)
        except Exception:
            query_embedding = None
    if query_embedding is not None:
        try:
            retrieved = vector_query_nodes("guardian_all_index", query_embedding, k)
        except Exception:
            retrieved = []
    return {"graph_rows": rows, "retrieved": retrieved}


@mcp.tool(
    name="semantic_search_text",
    description=(
        "Vector similarity search over Neo4j index 'guardian_all_index' for a plaintext query. "
        "Server computes the embedding via AWS Bedrock if MODEL_REGION is configured. Returns top-k results."
    ),
)
def semantic_search_text(query: str, k: int = 5) -> Dict[str, Any]:
    """
    Compute a Bedrock embedding for the plaintext query (if configured) and run Neo4j vector query.
    """
    embedding = embed_text(query)
    if embedding is None:
        return {"retrieved": [], "error": "Embeddings not configured on server (set MODEL_REGION and AWS_EMBEDDING_MODEL_ID)."}
    try:
        results = vector_query_nodes("guardian_all_index", embedding, k)
    except Exception as e:
        return {"retrieved": [], "error": str(e)}
    return {"retrieved": results}


@mcp.tool(
    name="visualize_graph",
    description=(
        "Visualize a subgraph returned by a Cypher query as HTML (PyVis). "
        "The Cypher must return the following columns: \n"
        "  n_labels, n_id, n_props, r_type, r_id, r_props, m_labels, m_id, m_props.\n"
        "Returns: HTML string to embed in a client UI."
    ),
)
def visualize_graph(cypher: str) -> Dict[str, Any]:
    """
    Execute the given Cypher (must project the visualization fields) and render the result as PyVis HTML.
    """
    rows = run_cypher(cypher)
    if not rows:
        return {"html": "", "count": 0}
    html = render_graph_from_rows(rows)
    return {"html": html, "count": len(rows)}


if __name__ == "__main__":
    # Start the MCP server
    mcp.run()
