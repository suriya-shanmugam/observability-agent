"""
IOSS Backend Agent - Main Entry Point

An intelligent observability system that uses LLM agents to analyze
application issues through Grafana's MCP server.

Usage:
    1. Set required environment variables:
        export GRAFANA_MCP_URL='http://192.168.49.2:30080/sse'
        export LOKI_DATASOURCE_UID='your-loki-datasource-uid'
        export PROMETHEUS_DATASOURCE_UID='your-prometheus-datasource-uid'
        export GOOGLE_API_KEY='your-google-api-key'
    
    2. Run the agent:
        python app.py
    
    Or with a custom query:
        python app.py "What errors occurred in the last hour?"
"""
import asyncio
import sys
from typing import Optional

from langchain_core.messages import HumanMessage, AIMessage, ToolMessage
from langchain_mcp_adapters.client import MultiServerMCPClient

from config import get_config
from graph import build_graph, get_graph_visualization


async def connect_to_mcp() -> list:
    """
    Connect to the Grafana MCP server and retrieve available tools.
    
    Returns:
        List of MCP tools available from the server
    
    Raises:
        ConnectionError: If unable to connect to the MCP server
    """
    config = get_config()
    
    print(f"🔌 Connecting to MCP Server at {config.grafana.mcp_url}...")
    
    client = MultiServerMCPClient({
        "grafana": {
            "transport": "sse",
            "url": config.grafana.mcp_url,
        }
    })
    
    try:
        tools = await client.get_tools()
        print(f"✅ Connected! Found {len(tools)} tools: {[t.name for t in tools]}")
        return tools
    except Exception as e:
        raise ConnectionError(f"Failed to connect to MCP server: {e}")


async def run_agent(query: str) -> None:
    """
    Run the multi-agent system with a user query.
    
    Args:
        query: The user's question or task
    """
    # Connect to MCP and get tools
    try:
        mcp_tools = await connect_to_mcp()
    except ConnectionError as e:
        print(f"❌ {e}")
        return
    
    # Build the workflow graph
    print("\n📊 Building agent workflow graph...")
    graph = build_graph(mcp_tools)
    print(get_graph_visualization(graph))
    
    # Initialize state with user query
    print(f"\n🚀 Starting analysis for: {query}\n")
    print("=" * 60)
    
    inputs = {
        "messages": [HumanMessage(content=query)]
    }
    
    # Stream the execution
    async for output in graph.astream(inputs):
        for node_name, value in output.items():
            _print_node_output(node_name, value)
    
    print("=" * 60)
    print("\n✅ Analysis complete!")


def _print_node_output(node_name: str, value: dict) -> None:
    """Pretty print output from a graph node."""
    if node_name == "Supervisor":
        next_action = value.get("next", "unknown")
        print(f"\n🎯 [Supervisor] Routing to: {next_action}")
        
        if value.get("messages"):
            msg = value["messages"][-1]
            if hasattr(msg, 'content'):
                print(f"   💭 {msg.content}")
            if hasattr(msg, 'additional_kwargs') and msg.additional_kwargs.get('reasoning'):
                print(f"   📝 Reasoning: {msg.additional_kwargs['reasoning']}")
    else:
        if value.get("messages"):
            last_msg = value["messages"][-1]
            
            if isinstance(last_msg, ToolMessage):
                # Tool execution result
                content_preview = str(last_msg.content)[:300]
                print(f"\n🔧 [{node_name}] Tool Result:")
                print(f"   {content_preview}...")
            elif isinstance(last_msg, AIMessage):
                # Agent response
                print(f"\n🤖 [{node_name}] Analysis:")
                print(f"   {last_msg.content[:500]}..." if len(last_msg.content) > 500 else f"   {last_msg.content}")


async def main(query: Optional[str] = None) -> None:
    """
    Main entry point.
    
    Args:
        query: Optional query string. If not provided, uses a default query.
    """
    # Print configuration summary
    try:
        config = get_config()
        print("\n" + "=" * 60)
        print("🔍 IOSS Backend Agent - Intelligent Observability System")
        print("=" * 60)
        print(f"\n📋 Configuration:")
        print(f"   MCP Server: {config.grafana.mcp_url}")
        print(f"   Loki UID: {config.grafana.loki_datasource_uid}")
        print(f"   Prometheus UID: {config.grafana.prometheus_datasource_uid}")
        print(f"   Supervisor Model: {config.model.supervisor_model}")
        print(f"   Worker Model: {config.model.worker_model}")
        print(f"   Log Service: {config.log_service_name}")
    except EnvironmentError as e:
        print(f"\n❌ Configuration Error:\n{e}")
        return
    
    # Use default query if none provided
    if query is None:
        query = (
            f"What is the reason for errors in service '{config.log_service_name}' "
            "using logs and also check the metrics of the kubernetes nodes"
        )
    
    await run_agent(query)


if __name__ == "__main__":
    # Get query from command line argument if provided
    user_query = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else None
    
    try:
        asyncio.run(main(user_query))
    except KeyboardInterrupt:
        print("\n\n⏹️  Agent stopped by user.")
    except Exception as e:
        print(f"\n❌ Error: {e}")
        raise
