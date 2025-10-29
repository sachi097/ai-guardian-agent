import os
from dotenv import load_dotenv
import json
from typing import List, Dict, Any

import typer
import boto3
from langchain_aws import BedrockEmbeddings
from langchain_community.graphs import Neo4jGraph
from langchain_community.vectorstores import Neo4jVector
from rich import print

load_dotenv()
app = typer.Typer(add_completion=False, no_args_is_help=True)

def _chunk_text(text: str, max_chars: int = 3500, overlap: int = 200) -> List[str]:
    if not text:
        return []
    n = len(text)
    if n <= max_chars:
        return [text]
    chunks = []
    start = 0
    step = max_chars - overlap if max_chars > overlap else max_chars
    while start < n:
        end = min(start + max_chars, n)
        chunks.append(text[start:end])
        if end == n:
            break
        start = end - overlap
    return chunks


def _get_neo4j_graph() -> Neo4jGraph:
    return Neo4jGraph(
        url=os.environ.get("NEO4J_URI"),
        username=os.environ.get("NEO4J_USERNAME") or os.environ.get("NEO4J_USER"),
        password=os.environ.get("NEO4J_PASSWORD"),
        database=os.environ.get("NEO4J_DATABASE"),
    )


def _get_bedrock_embeddings() -> BedrockEmbeddings:
    region = os.environ.get("MODEL_REGION")
    model_id = os.environ.get("AWS_EMBEDDING_MODEL_ID", "amazon.titan-embed-text-v2:0")
    if not region:
        raise RuntimeError("MODEL_REGION must be set for embeddings.")
    client = boto3.client("bedrock-runtime", region)
    return BedrockEmbeddings(client=client, model_id=model_id, region_name=region)


@app.command("rebuild-index")
def rebuild_index(
    limit: int = typer.Option(1000, help="Max items per source to index."),
    index_name: str = typer.Option("guardian_all_index", help="Neo4j vector index name."),
    node_label: str = typer.Option("RAGChunk", help="Node label for stored chunks."),
):
    """
    Rebuild a Neo4j vector index from graph content:
      - ToolCall.tool_result/tool_call
      - Trace Message content
      - Node and Relationship properties
    Stores chunks under the given node label and index name.
    """
    graph = _get_neo4j_graph()

    print(f"[bold cyan]Collecting graph texts (limit={limit})...[/bold cyan]")
    tool_rows = graph.query(
        """
MATCH (:Trace)-[:has_a_run]->(:Run)-[:has_a_agent]->(:Agent)-[:has_access_to]->(:Tool)-[:has_calls]->(tc:ToolCall)
WITH tc, coalesce(tc.tool_result_json, tc.tool_call_json, '') AS raw
RETURN raw AS text, 'ToolCall' AS type, elementId(tc) AS node_id
ORDER BY node_id DESC LIMIT $limit
""",
        params={"limit": limit},
    )
    msg_rows = graph.query(
        """
MATCH (t:Trace)
OPTIONAL MATCH (t)-[:has_a_run]->(:Run)-[:has_an_input]->(:Input)-[:has_message]->(rim:Message)
OPTIONAL MATCH (t)-[:has_an_input]->(:Input)-[:has_message]->(tim:Message)
OPTIONAL MATCH (t)-[:has_an_output]->(:Output)-[:has_message]->(tom:Message)
WITH collect({text: rim.content, type:'RunInputMessage', node_id: elementId(rim)})
   + collect({text: tim.content, type:'TraceMessage', node_id: elementId(tim)})
   + collect({text: tom.content, type:'TraceMessage', node_id: elementId(tom)}) AS xs
UNWIND xs AS x
WITH x WHERE x.text IS NOT NULL AND x.text <> ''
RETURN x.text AS text, x.type AS type, x.node_id AS node_id
ORDER BY node_id DESC LIMIT $limit
""",
        params={"limit": limit},
    )
    node_rows = graph.query(
        """
MATCH (n)
WITH labels(n) AS labels, elementId(n) AS node_id, apoc.convert.toJson(properties(n)) AS text
RETURN text, labels, node_id
ORDER BY node_id DESC LIMIT $limit
""",
        params={"limit": limit},
    )
    rel_rows = graph.query(
        """
MATCH ()-[r]->()
WITH type(r) AS rel_type, elementId(r) AS rel_id, apoc.convert.toJson(properties(r)) AS text
RETURN text, rel_type, rel_id
ORDER BY rel_id DESC LIMIT $limit
""",
        params={"limit": limit},
    )

    texts: List[str] = []
    metadatas: List[Dict[str, Any]] = []

    def add_text(raw_text: str, meta: Dict[str, Any]):
        if not raw_text:
            return
        for idx, chunk in enumerate(_chunk_text(str(raw_text), max_chars=3500, overlap=200)):
            m = dict(meta)
            m["chunk_index"] = idx
            texts.append(chunk)
            metadatas.append(m)

    for r in tool_rows:
        add_text(r.get("text"), {"kind": "ToolCall", "node_id": r.get("node_id")})
    for r in msg_rows:
        add_text(r.get("text"), {"kind": r.get("type"), "node_id": r.get("node_id")})
    for r in node_rows:
        t = r.get("text")
        if t and t != "{}":
            lbls = r.get("labels") or []
            prefix = f"labels={','.join(lbls)} " if lbls else ""
            add_text(prefix + str(t), {"kind": "Node", "labels": lbls, "node_id": r.get("node_id")})
    for r in rel_rows:
        t = r.get("text")
        if t and t != "{}":
            rtype = r.get("rel_type")
            prefix = f"rel_type={rtype} " if rtype else ""
            add_text(prefix + str(t), {"kind": "Relationship", "type": rtype, "rel_id": r.get("rel_id")})

    if not texts:
        print("[yellow]No texts collected; nothing to index.[/yellow]")
        raise typer.Exit(code=0)

    print(f"[bold cyan]Indexing {len(texts)} chunks into Neo4j (index={index_name}, label={node_label})...[/bold cyan]")
    embeddings = _get_bedrock_embeddings()

    batch_size = 100
    total = 0
    vectorstore = None

    for i in range(0, len(texts), batch_size):
        bt = texts[i:i + batch_size]
        bm = metadatas[i:i + batch_size]
        if vectorstore is None:
            vectorstore = Neo4jVector.from_texts(
                texts=bt,
                embedding=embeddings,
                metadatas=bm,
                index_name=index_name,
                node_label=node_label,
                url=os.environ.get("NEO4J_URI"),
                username=os.environ.get("NEO4J_USERNAME") or os.environ.get("NEO4J_USER"),
                password=os.environ.get("NEO4J_PASSWORD"),
                database=os.environ.get("NEO4J_DATABASE"),
            )
            total += len(bt)
        else:
            vectorstore.add_texts(bt, metadatas=bm)
            total += len(bt)

    print(f"[bold green]Indexed {total} chunks into '{index_name}'[/bold green]")


if __name__ == "__main__":
    app()
