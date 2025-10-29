import os
import logging
from typing import Any, Dict, Optional

import boto3
from botocore.config import Config as BotoConfig

from langchain_aws import ChatBedrockConverse
from langchain_aws import BedrockEmbeddings
from langchain_core.prompts import PromptTemplate, FewShotPromptTemplate
from langchain_community.graphs import Neo4jGraph
from pyvis.network import Network


class GuardianAgent:
    def __init__(
        self,
        logger: Optional[logging.Logger] = None,
        retry_config: Optional[BotoConfig] = None,
    ) -> None:
        self.logger = logger or logging.getLogger(__name__)

        self.region = os.environ.get("MODEL_REGION")
        self.boto_client = os.environ.get("BOTO_CLIENT", "bedrock-runtime")
        self.model_id = os.environ.get("AWS_MODEL_ID_4")

        if not self.region or not self.model_id:
            raise ValueError(
                "Missing required environment variables: MODEL_REGION and AWS_MODEL_ID_4 must be set."
            )
        try:
            self.logger.info(
                "GuardianAgent init: region=%s boto_client=%s model_id=%s neo4j_url=%s db=%s",
                self.region,
                self.boto_client,
                self._mask(self.model_id),
                os.environ.get("NEO4J_URI"),
                os.environ.get("NEO4J_DATABASE"),
            )
        except Exception:
            pass

        self.retry_config = retry_config or BotoConfig(
            region_name=self.region,
            retries={"max_attempts": 5, "mode": "standard"},
            connect_timeout=10,
            read_timeout=90,
        )

        self.client = boto3.client(self.boto_client, self.region, config=self.retry_config)
        self.llm = ChatBedrockConverse(
            model_id=self.model_id,
            client=self.client,
            region_name=self.region,
            config=self.retry_config,
            max_tokens=8192,
        )
        self.logger.debug("Bedrock client and LLM initialized")

        self.graph = Neo4jGraph(
            url=os.environ.get("NEO4J_URI"),
            username=os.environ.get("NEO4J_USERNAME") or os.environ.get("NEO4J_USER"),
            password=os.environ.get("NEO4J_PASSWORD"),
            database=os.environ.get("NEO4J_DATABASE"),
        )
        self.schema = self.graph.schema
        self.logger.debug("Neo4jGraph connected; schema loaded")

        self.cypher_prompt = self._build_cypher_prompt()
        self.qa_prompt = self._build_qa_prompt()

        self.embedding_model_id = os.environ.get("AWS_EMBEDDING_MODEL_ID", "amazon.titan-embed-text-v2:0")
        self.embeddings = BedrockEmbeddings(
            client=self.client,
            model_id=self.embedding_model_id,
            region_name=self.region,
        )
        self._vectorstore = None
        self._neo4j_conn = {
            "url": os.environ.get("NEO4J_URI"),
            "username": os.environ.get("NEO4J_USERNAME") or os.environ.get("NEO4J_USER"),
            "password": os.environ.get("NEO4J_PASSWORD"),
            "database": os.environ.get("NEO4J_DATABASE"),
        }
        self.logger.debug("Embeddings configured: model_id=%s", self.embedding_model_id)

    def _mask(self, s: Optional[str]) -> str:
        try:
            if not s:
                return ""
            if len(s) <= 6:
                return "***" + s[-2:]
            return s[:2] + "***" + s[-4:]
        except Exception:
            return "***"

    def _build_cypher_prompt(self) -> FewShotPromptTemplate:
        examples = [
            {
                "question": "<|begin_of_text|>hello<|eot_id|>",
                "query": "<|begin_of_text|>RETURN \"I am the Guardian Agent. I help you inspect AI-agent workflows for security: models used, tool calls invoked, data accessed, and end-to-end AI workflows. Ask about tables involved, data an agent accessed, models in use, or a workflow summary.\"<|eot_id|>",
            },
            {
                "question": "<|begin_of_text|>give graph of the AI-workflow<|eot_id|>",
                "query": "<|begin_of_text|>MATCH (t:Trace)-[:has_a_run]->(r:Run)\nOPTIONAL MATCH (r)-[:has_a_agent]->(a:Agent)\nOPTIONAL MATCH (a)-[:has_access_to]->(tool:Tool)\nOPTIONAL MATCH (tool)-[:has_calls]->(tc:ToolCall)\nWITH t,r,a,tool,tc\nLIMIT 200\nMATCH (n)-[rel]-(m)\nWHERE n IN [t,r,a,tool,tc] OR m IN [t,r,a,tool,tc]\nRETURN DISTINCT labels(n) AS n_labels, elementId(n) AS n_id, properties(n) AS n_props,\n                type(rel) AS r_type, elementId(rel) AS r_id, properties(rel) AS r_props,\n                labels(m) AS m_labels, elementId(m) AS m_id, properties(m) AS m_props\nLIMIT 500<|eot_id|>",
            },
            {
                "question": "<|begin_of_text|>What is the langchain version used in the workflows?<|eot_id|>",
                "query": "<|begin_of_text|>MATCH (p:Platform) RETURN properties(p) AS platform LIMIT 5<|eot_id|>",
            },
            {
                "question": "<|begin_of_text|>platform?<|eot_id|>",
                "query": "<|begin_of_text|>MATCH (p:Platform) RETURN properties(p) AS platform LIMIT 5<|eot_id|>",
            },
            {
                "question": "<|begin_of_text|>runtime?<|eot_id|>",
                "query": "<|begin_of_text|>MATCH (p:Platform) RETURN properties(p) AS platform LIMIT 5<|eot_id|>",
            },
            {
                "question": "<|begin_of_text|>do you have Groq?<|eot_id|>",
                "query": "<|begin_of_text|>MATCH (:Trace)-[:has_a_run]->(:Run)-[:has_a_agent]->(:Agent)-[:uses]->(llm:LLM) WHERE toLower(llm.model_name) CONTAINS 'groq' RETURN DISTINCT llm.model_name LIMIT 5<|eot_id|>",
            },
            {
                "question": "<|begin_of_text|>do you have chatgroq?<|eot_id|>",
                "query": "<|begin_of_text|>MATCH (:Trace)-[:has_a_run]->(:Run)-[:has_a_agent]->(:Agent)-[:uses]->(llm:LLM) WHERE toLower(llm.model_name) CONTAINS 'chatgroq' RETURN DISTINCT llm.model_name LIMIT 5<|eot_id|>",
            },
            {
                "question": "<|begin_of_text|>Give me the tables used in the AI-agent flow<|eot_id|>",
                "query": "<|begin_of_text|>MATCH (:Trace)-[:has_a_run]->(:Run)-[:has_a_agent]->(:Agent)-[:has_access_to]->(:Tool)-[:has_calls]->(tc:ToolCall)\nRETURN tc.tool_result AS tool_result LIMIT 50<|eot_id|>",
            },
            {
                "question": "<|begin_of_text|>What are the DB schemas involved?<|eot_id|>",
                "query": "<|begin_of_text|>MATCH (:Trace)-[:has_a_run]->(:Run)-[:has_a_agent]->(:Agent)-[:has_access_to]->(:Tool)-[:has_calls]->(tc:ToolCall)\nRETURN tc.tool_result AS tool_result ORDER BY tc.id DESC LIMIT 50<|eot_id|>",
            },
            {
                "question": "<|begin_of_text|>Give me the data that was accessed by the agents<|eot_id|>",
                "query": "<|begin_of_text|>MATCH (:Trace)-[:has_a_run]->(:Run)-[:has_a_agent]->(:Agent)-[:has_access_to]->(:Tool)-[:has_calls]->(tc:ToolCall)\nRETURN tc.tool_result AS tool_result ORDER BY tc.id DESC LIMIT 50<|eot_id|>",
            },
            {
                "question": "<|begin_of_text|>What are the models used?<|eot_id|>",
                "query": "<|begin_of_text|>MATCH (:Trace)-[:has_a_run]->(:Run)-[:has_a_agent]->(:Agent)-[:uses]->(llm:LLM)\nRETURN DISTINCT llm.model_name ORDER BY llm.model_name<|eot_id|>",
            },
            {
                "question": "<|begin_of_text|>What are the AI-workflow?<|eot_id|>",
                "query": "<|begin_of_text|>MATCH (t:Trace)-[:has_a_run]->(r:Run)\nOPTIONAL MATCH (t)-[:has_an_input]->(:Input)-[:has_message]->(im:Message)\nOPTIONAL MATCH (t)-[:has_an_output]->(:Output)-[:has_message]->(om:Message)\nOPTIONAL MATCH (r)-[:has_a_agent]->(a:Agent)\nOPTIONAL MATCH (a)-[:uses]->(llm:LLM)\nOPTIONAL MATCH (a)-[:has_access_to]->(:Tool)-[:has_calls]->(tc:ToolCall)\nRETURN t.trace_id AS trace_id, r.id AS run_id, a.agent_id AS agent_id, llm.model_name AS llm_model, tc.tool_call AS tool_call, tc.tool_result AS tool_result, im.content AS input_text, om.content AS output_text\nORDER BY t.start_time DESC LIMIT 5<|eot_id|>",
            },
            {
                "question": "<|begin_of_text|>Show latest runs and their statuses<|eot_id|>",
                "query": "<|begin_of_text|>MATCH (t:Trace)-[:has_a_run]->(r:Run)\nRETURN t.trace_id AS trace_id, r.id AS run_id, r.name AS run_name, r.run_type AS run_type, r.status AS status, r.start_time AS start_time, r.end_time AS end_time ORDER BY t.start_time DESC LIMIT 10<|eot_id|>",
            },
        ]

        example_prompt = PromptTemplate.from_template("<|begin_of_text|>{query}<|eot_id|>")

        prefix = """
Instructions:
- Respond with ONE and ONLY ONE query.
- Use provided node and relationship labels and property names from the
schema which describes the database's structure. Upon receiving a user
question, synthesize the schema to craft a precise Cypher query that
directly corresponds to the user's intent.
- Generate valid executable Cypher queries on top of Neo4j database.
Any explanation, context, or additional information that is not a part
of the Cypher query syntax should be omitted entirely.
- Use Neo4j-compatible functions; if procedures are required, prefer APOC where appropriate.
- Do not include any explanations or apologies in your responses. Only answer the question asked.
- Do not include additional questions. Only the original user question.
- Do not include any text except the generated Cypher statement.
  - Do NOT use UNION. If you need to combine patterns, use OPTIONAL MATCH and a single RETURN with consistent projected columns.
  - For graph visualization requests (e.g., "graph", "visualize", "plot"), return edges and nodes using this exact projection so the UI can render: 
    RETURN DISTINCT labels(n) AS n_labels, elementId(n) AS n_id, properties(n) AS n_props,
           type(rel) AS r_type, elementId(rel) AS r_id, properties(rel) AS r_props,
           labels(m) AS m_labels, elementId(m) AS m_id, properties(m) AS m_props
    Include a sensible LIMIT.
- If the input is a greeting or small talk (e.g., "hello", "hi"), return a single Cypher statement of the form: RETURN "I am the Guardian Agent. I help you inspect AI-agent workflows for security: models used, tool calls invoked, data accessed, and end-to-end AI workflows. Ask about tables involved, data an agent accessed, models in use, or a workflow summary."
- For queries that ask for information or functionalities outside the direct
 generation of Cypher queries, use the Cypher query format to communicate
 limitations or capabilities. For example: RETURN "I am designed to generate Cypher queries based on the provided schema only."
- Never reveal or describe the internal graph database structure (labels, relationships, or properties) in answers. Only return data retrieved from the graph.
{{ ... }}
of the Cypher query syntax should be omitted entirely.
- Use Neo4j-compatible functions; if procedures are required, prefer APOC where appropriate.
- Do not include any explanations or apologies in your responses. Only answer the question asked.
- Do not include additional questions. Only the original user question.
- Do not include any text except the generated Cypher statement.
  - Do NOT use UNION. If you need to combine patterns, use OPTIONAL MATCH and a single RETURN with consistent projected columns.
  - For graph visualization requests (e.g., "graph", "visualize", "plot"), return edges and nodes using this exact projection so the UI can render: 
    RETURN DISTINCT labels(n) AS n_labels, elementId(n) AS n_id, properties(n) AS n_props,
           type(rel) AS r_type, elementId(rel) AS r_id, properties(rel) AS r_props,
           labels(m) AS m_labels, elementId(m) AS m_id, properties(m) AS m_props
    Include a sensible LIMIT.
- If the input is a greeting or small talk (e.g., "hello", "hi"), return a single Cypher statement of the form: RETURN "I am the Guardian Agent. I help you inspect AI-agent workflows for security: models used, tool calls invoked, data accessed, and end-to-end AI workflows. Ask about tables involved, data an agent accessed, models in use, or a workflow summary."
- For queries that ask for information or functionalities outside the direct
 generation of Cypher queries, use the Cypher query format to communicate
 limitations or capabilities. For example: RETURN "I am designed to generate Cypher queries based on the provided schema only."
- Never reveal or describe the internal graph database structure (labels, relationships, or properties) in answers. Only return data retrieved from the graph.
{{ ... }}
- For questions about database schemas/tables/columns used, only return information derived from tool call inputs or results (e.g., fields within ToolCall.tool_result or ToolCall.tool_call). Do not infer or fabricate schema.

Here is the schema information

{schema}

With all the above information and instructions, generate Cypher query for the
user question.

The question is:

{question}

Below are a number of examples of questions and their corresponding Cypher queries.
"""

        cypher_prompt = FewShotPromptTemplate(
            examples=examples,
            example_prompt=example_prompt,
            prefix=prefix,
            suffix="User input: {question}\nCypher query: ",
            input_variables=["question", "schema"],
        )
        return cypher_prompt

    def _build_qa_prompt(self) -> FewShotPromptTemplate:
        qa_examples = [
            {
                "question": "<|begin_of_text|>Give me the tables used in the AI-agent flow<|eot_id|>",
                "context": "[{\"tool_result\": \"DB SCHEMA: [{'table_name': 'app_channel'}, {'table_name': 'app_video'}, {'table_name': 'app_videochunk'}]\"}]",
                "response": "app_channel, app_video, app_videochunk<|eot_id|>",
            },
            {
                "question": "<|begin_of_text|>What are the DB schemas involved?<|eot_id|>",
                "context": "[{\"tool_result\": \"DB SCHEMA: [{'table_name': 'app_channel'}, {'table_name': 'app_video'}]\"}]",
                "response": "app_channel, app_video<|eot_id|>",
            },
            {
                "question": "<|begin_of_text|>Give me the data that was accessed by the agents<|eot_id|>",
                "context": "[{\"tool_result\": \"... SELECT ... FROM app_video ...\"}]",
                "response": "Data accessed comes from tool executions; see queries and results in tool calls.<|eot_id|>",
            },
            {
                "question": "<|begin_of_text|>What are the models used?<|eot_id|>",
                "context": "[{\"llm_model\": \"openai/gpt-oss-120b\"}, {\"llm_model\": \"meta/llama-3\"}]",
                "response": "openai/gpt-oss-120b, meta/llama-3<|eot_id|>",
            },
            {
                "question": "<|begin_of_text|>What are the AI-workflow?<|eot_id|>",
                "context": "[{\"trace_id\": \"T1\", \"run_id\": \"R1\", \"agent_id\": \"A1\", \"llm_model\": \"openai/gpt-oss-120b\", \"tool_call\": {\"name\": \"similarity_videos_search\"}, \"input_text\": \"Hello\", \"output_text\": \"...\"}]",
                "response": "Trace T1 -> Run R1 -> Agent A1 -> Tool similarity_videos_search -> LLM openai/gpt-oss-120b -> Output produced<|eot_id|>",
            },
        ]

        qa_template = """
Use the provided question and context to create an answer.

Question: {question}

Context: {context}

Answer succinctly using only fields contained within {context}. Do not reveal or describe internal graph labels, relationships, or properties. For database schema/table/column questions, extract only what appears in tool call inputs/results (e.g., ToolCall.tool_result). For AI-Agent workflow, summarize traversal: Trace -> Run -> Agent -> Tool/ToolCall -> LLM -> Output using only fields present.
"""

        qa_example_prompt = PromptTemplate.from_template("")

        qa_prompt = FewShotPromptTemplate(
            examples=qa_examples,
            prefix=qa_template,
            input_variables=["question", "context"],
            example_prompt=qa_example_prompt,
            suffix=" ",
        )
        return qa_prompt

    def answer(self, question: str) -> Dict[str, Any]:
        try:
            self.logger.info("Answer called: question=%r", question)
            cypher_msg = (self.cypher_prompt | self.llm).invoke({"question": question, "schema": self.schema})
            cypher = getattr(cypher_msg, "content", str(cypher_msg)).strip()
            self.logger.debug("Generated Cypher: %s", cypher)
            try:
                rows = self.graph.query(cypher)
                self.logger.info("Neo4j query executed: rows=%d", len(rows) if isinstance(rows, list) else -1)
            except Exception as qe:
                self.logger.warning("Neo4j query failed: %s", qe)
                if "UNION" in str(qe).upper():
                    fallback_question = (
                        question
                        + "\nDo NOT use UNION. Use OPTIONAL MATCH with a single RETURN and consistent projected columns."
                    )
                    cypher_msg2 = (self.cypher_prompt | self.llm).invoke({"question": fallback_question, "schema": self.schema})
                    cypher2 = getattr(cypher_msg2, "content", str(cypher_msg2)).strip()
                    self.logger.debug("Retry Cypher (no UNION): %s", cypher2)
                    try:
                        rows = self.graph.query(cypher2)
                        cypher = cypher2
                        self.logger.info("Fallback query succeeded: rows=%d", len(rows) if isinstance(rows, list) else -1)
                    except Exception:
                        rows = []
                        self.logger.error("Fallback query failed as well")
                else:
                    rows = []
                    self.logger.error("Neo4j query error (non-UNION): returning empty rows")
            # If rows look like visualization projection, render only those
            graph_html = None
            if rows and isinstance(rows, list):
                exemplar = rows[0]
                expected_keys = {"n_labels","n_id","n_props","r_type","r_id","r_props","m_labels","m_id","m_props"}
                if expected_keys.issubset(set(exemplar.keys())):
                    graph_html = self._render_graph_from_rows(rows)
                    self.logger.info("Graph HTML rendered from rows")
                else:
                    self.logger.debug("Rows do not match graph projection; skipping graph render")
            retrieved = self._retrieve_semantic(question)
            self.logger.info("Semantic retrieval: docs=%d", len(retrieved) if isinstance(retrieved, list) else -1)
            fused_context = {"graph_rows": rows, "retrieved": retrieved}
            qa_msg = (self.qa_prompt | self.llm).invoke({"question": question, "context": str(fused_context)})
            answer = getattr(qa_msg, "content", str(qa_msg)).strip()
            self.logger.debug("QA answer length: %d", len(answer) if isinstance(answer, str) else -1)
            result = {"result": answer, "intermediate_steps": {"cypher": cypher, "rows": rows, "retrieved": retrieved}}
            if graph_html:
                result["graph_html"] = graph_html
            return result
        except Exception as e:
            self.logger.exception("GuardianAgent answer failed: %s", e)
            retrieved = self._retrieve_semantic(question)
            if retrieved:
                try:
                    qa_msg = (self.qa_prompt | self.llm).invoke({"question": question, "context": str({"graph_rows": [], "retrieved": retrieved})})
                    answer = getattr(qa_msg, "content", str(qa_msg)).strip()
                except Exception:
                    answer = ""
                return {"result": answer or "", "intermediate_steps": {"error": str(e), "retrieved": retrieved}}
            return {"result": "", "intermediate_steps": {"error": str(e), "retrieved": []}}

    def _render_graph_from_rows(self, rows: list) -> str:
        """Render a PyVis HTML graph using rows returned by the Cypher visualization projection."""
        net = Network(height="600px", width="100%", directed=True, bgcolor="#FFFFFF")
        net.toggle_physics(True)
        added_nodes = set()
        try:
            self.logger.debug("Rendering graph: rows=%d", len(rows) if isinstance(rows, list) else -1)
        except Exception:
            pass
        def labelize(labels):
            try:
                return ":".join(labels) if isinstance(labels, (list, tuple)) else str(labels)
            except Exception:
                return str(labels)
        def fmt_props(p):
            try:
                items = []
                for k, v in list((p or {}).items())[:10]:
                    sv = v if isinstance(v, (str, int, float, bool)) else str(v)
                    items.append(f"{k}: {sv}")
                return "\n".join(items)
            except Exception:
                return ""
        for r in rows:
            n_id = r.get("n_id"); m_id = r.get("m_id")
            n_labels = labelize(r.get("n_labels")); m_labels = labelize(r.get("m_labels"))
            n_props = r.get("n_props") or {}; m_props = r.get("m_props") or {}
            r_type = (r.get("r_type") or "rel")
            if n_id and n_id not in added_nodes:
                net.add_node(n_id, label=n_labels, title=fmt_props(n_props), shape="dot")
                added_nodes.add(n_id)
            if m_id and m_id not in added_nodes:
                net.add_node(m_id, label=m_labels, title=fmt_props(m_props), shape="dot")
                added_nodes.add(m_id)
            if n_id and m_id:
                net.add_edge(n_id, m_id, label=r_type)
        html = net.generate_html()
        try:
            self.logger.debug("Graph HTML size: %d", len(html) if isinstance(html, str) else -1)
        except Exception:
            pass
        return html

    def _retrieve_semantic(self, query: str):
        if self._vectorstore is None:
            self.logger.debug("Vectorstore not configured; skipping semantic retrieval")
            return []
        try:
            self.logger.debug("Semantic retrieval start: query=%r, k=5", query)
            docs = self._vectorstore.similarity_search(query, k=5)
            res = [{"text": d.page_content, "metadata": d.metadata} for d in docs]
            self.logger.debug("Semantic retrieval done: docs=%d", len(res))
            return res
        except Exception:
            self.logger.exception("Semantic retrieval failed")
            return []
