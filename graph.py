"""
Graph construction module for the IOSS multi-agent system.
Defines the workflow graph that connects the supervisor to specialized agents.
"""
from typing import Annotated, List, TypedDict

from langchain_core.messages import BaseMessage
from langchain_core.tools import BaseTool
from langgraph.graph import StateGraph, END, START
from langgraph.graph.message import add_messages

from agents import create_log_agent, create_metrics_agent
from nodes import supervisor_node, create_agent_node


# --- State Definition ---
class AgentState(TypedDict):
    """
    State schema for the multi-agent workflow.
    
    Attributes:
        messages: List of conversation messages, with automatic message merging
        next: The next node to route to (set by supervisor)
    """
    messages: Annotated[List[BaseMessage], add_messages]
    next: str


def build_graph(mcp_tools: List[BaseTool]) -> StateGraph:
    """
    Build the multi-agent workflow graph.
    
    Architecture:
        START → Supervisor → LogAgent/MetricsAgent → Supervisor → ... → FINISH → END
    
    The supervisor acts as an orchestrator, routing tasks to specialized agents
    and synthesizing their findings into a coherent response.
    
    Args:
        mcp_tools: List of tools from the MCP server (Grafana)
    
    Returns:
        A compiled LangGraph workflow
    """
    # Create specialized agents
    log_agent = create_log_agent(mcp_tools)
    metrics_agent = create_metrics_agent(mcp_tools)
    
    # Create agent nodes (wrappers for the ReAct agents)
    log_agent_node = create_agent_node(log_agent, "LogAgent")
    metrics_agent_node = create_agent_node(metrics_agent, "MetricsAgent")
    
    # Build the graph
    workflow = StateGraph(AgentState)
    
    # Add nodes
    workflow.add_node("Supervisor", supervisor_node)
    workflow.add_node("LogAgent", log_agent_node)
    workflow.add_node("MetricsAgent", metrics_agent_node)
    
    # Define edges
    # Start → Supervisor
    workflow.add_edge(START, "Supervisor")
    
    # Supervisor → Conditional routing based on decision
    workflow.add_conditional_edges(
        "Supervisor",
        lambda state: state["next"],
        {
            "LogAgent": "LogAgent",
            "MetricsAgent": "MetricsAgent",
            "FINISH": END,
        }
    )
    
    # Agents → Back to Supervisor
    workflow.add_edge("LogAgent", "Supervisor")
    workflow.add_edge("MetricsAgent", "Supervisor")
    
    return workflow.compile()


def get_graph_visualization(graph) -> str:
    """
    Get a text representation of the graph structure.
    Useful for debugging and documentation.
    
    Args:
        graph: A compiled LangGraph workflow
    
    Returns:
        ASCII representation of the graph
    """
    return """
    ┌─────────────────────────────────────────────────┐
    │              IOSS Agent Workflow                │
    └─────────────────────────────────────────────────┘
    
                         START
                           │
                           ▼
                    ┌──────────────┐
                    │  Supervisor  │◄────────────────┐
                    └──────────────┘                 │
                           │                         │
              ┌────────────┼────────────┐           │
              │            │            │           │
              ▼            ▼            ▼           │
        ┌──────────┐ ┌──────────┐  ┌────────┐      │
        │ LogAgent │ │MetricsAg │  │ FINISH │      │
        └──────────┘ └──────────┘  └────────┘      │
              │            │            │           │
              │            │            ▼           │
              │            │           END          │
              │            │                        │
              └────────────┴────────────────────────┘
    """

