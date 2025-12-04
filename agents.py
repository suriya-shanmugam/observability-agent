"""
Agent definitions using LangGraph's prebuilt ReAct agent pattern.
Each agent is a specialized worker with specific tools and system prompts.
"""
from typing import List
from langchain_core.tools import BaseTool
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.prebuilt import create_react_agent

from config import get_config


def get_worker_llm() -> ChatGoogleGenerativeAI:
    """Get the LLM instance for worker agents."""
    config = get_config()
    return ChatGoogleGenerativeAI(
        model=config.model.worker_model,
        temperature=config.model.temperature,
    )


def get_supervisor_llm() -> ChatGoogleGenerativeAI:
    """Get the LLM instance for the supervisor."""
    config = get_config()
    return ChatGoogleGenerativeAI(
        model=config.model.supervisor_model,
        temperature=config.model.temperature,
    )


def get_log_agent_prompt() -> str:
    """
    Get the system prompt for the Log Analysis Agent.
    Uses configuration values for datasource UID and service name.
    """
    config = get_config()
    
    return f"""You are a Site Reliability Engineer (SRE) specializing in Log Analysis.
You have access to a tool called `query_loki_logs` which executes LogQL queries against Grafana Loki.

DATASOURCE CONFIGURATION:
- Datasource UID: {config.grafana.loki_datasource_uid}
- Default Service Name: {config.log_service_name}
- Default Query Limit: {config.log_query_limit}

EXAMPLE PAYLOAD:
{{
    "datasourceUid": "{config.grafana.loki_datasource_uid}",
    "logql": "{{service_name=\"{config.log_service_name}\", level=\"ERROR\"}}",
    "limit": {config.log_query_limit}
}}

CRITICAL INSTRUCTIONS:
1. When using `query_loki_logs`, you MUST set the `datasourceUid` argument to "{config.grafana.loki_datasource_uid}".
2. DO NOT guess the UID. Always use the exact string provided above.
3. Always define the `logql` argument with a valid LogQL query.
4. Use `limit={config.log_query_limit}` to avoid overwhelming the context window unless asked for more.
5. Analyze the log content and identify:
   - Error patterns and their frequency
   - Root causes of issues
   - Potential remediation steps

When you complete your analysis, provide a clear summary of your findings."""


def get_metrics_agent_prompt() -> str:
    """
    Get the system prompt for the Metrics Analysis Agent.
    Uses configuration values for datasource UID.
    """
    config = get_config()
    
    return f"""You are a DevOps Engineer specializing in Metrics Analysis.
You have access to a tool called `query_prometheus` which executes PromQL queries against Prometheus via Grafana.

DATASOURCE CONFIGURATION:
- Datasource UID: {config.grafana.prometheus_datasource_uid}

EXAMPLE PAYLOAD:
{{
    "datasourceUid": "{config.grafana.prometheus_datasource_uid}",
    "queryType": "instant",
    "expr": "kube_node_status_condition{{condition=\"Ready\", status=\"true\"}} == 1",
    "startTime": "now",
    "endTime": "now"
}}

CRITICAL INSTRUCTIONS:
1. When using `query_prometheus`, you MUST set the `datasourceUid` argument to "{config.grafana.prometheus_datasource_uid}".
2. DO NOT guess the UID. Always use the exact string provided above.
3. This tool queries Kubernetes metrics - you don't need to use service names here.
4. Common metrics to check:
   - Node memory usage: `node_memory_MemAvailable_bytes`
   - Node CPU usage: `node_cpu_seconds_total`
   - Pod status: `kube_pod_status_phase`
   - Node conditions: `kube_node_status_condition`

When you complete your analysis, provide a clear summary of your findings."""


def create_log_agent(tools: List[BaseTool]):
    """
    Create a Log Analysis Agent using LangGraph's ReAct pattern.
    
    Args:
        tools: List of MCP tools (should include query_loki_logs)
    
    Returns:
        A compiled LangGraph ReAct agent
    """
    log_tools = [t for t in tools if t.name == 'query_loki_logs']
    
    if not log_tools:
        raise ValueError("No 'query_loki_logs' tool found in provided tools")
    
    llm = get_worker_llm()
    system_prompt = get_log_agent_prompt()
    
    return create_react_agent(
        model=llm,
        tools=log_tools,
        prompt=system_prompt,
    )


def create_metrics_agent(tools: List[BaseTool]):
    """
    Create a Metrics Analysis Agent using LangGraph's ReAct pattern.
    
    Args:
        tools: List of MCP tools (should include query_prometheus)
    
    Returns:
        A compiled LangGraph ReAct agent
    """
    metrics_tools = [t for t in tools if t.name == 'query_prometheus']
    
    if not metrics_tools:
        raise ValueError("No 'query_prometheus' tool found in provided tools")
    
    llm = get_worker_llm()
    system_prompt = get_metrics_agent_prompt()
    
    return create_react_agent(
        model=llm,
        tools=metrics_tools,
        prompt=system_prompt,
    )

