"""
Node definitions for the LangGraph workflow.
Nodes are the building blocks of the graph, each representing a processing step.
"""
from typing import Literal
from langchain_core.messages import AIMessage, HumanMessage
from pydantic import BaseModel, Field

from agents import get_supervisor_llm


# --- Supervisor Routing Schema ---
class SupervisorDecision(BaseModel):
    """Schema for supervisor routing decisions."""
    next: Literal["LogAgent", "MetricsAgent", "FINISH"] = Field(
        description="The next agent to route to, or FINISH if the task is complete"
    )
    reasoning: str = Field(
        description="Brief explanation of why this routing decision was made"
    )
    response: str = Field(
        description="Response or summary to add to the conversation"
    )


SUPERVISOR_SYSTEM_PROMPT = """You are a Supervisor agent managing a team of specialized agents for observability and debugging.

YOUR TEAM:
1. **LogAgent**: Specializes in querying and analyzing application logs from Loki. Use this agent to:
   - Find error logs and exceptions
   - Identify patterns in log messages
   - Trace issues through log entries

2. **MetricsAgent**: Specializes in querying and analyzing metrics from Prometheus. Use this agent to:
   - Check system resource usage (CPU, memory, disk)
   - Monitor Kubernetes node and pod health
   - Analyze performance metrics

YOUR RESPONSIBILITIES:
1. Analyze the user's request and determine which agent(s) should handle it
2. Delegate tasks to the appropriate agent(s) one at a time
3. Synthesize findings from your agents into a coherent analysis
4. When all necessary information has been gathered, provide a final summary

ROUTING RULES:
- Route to "LogAgent" for log-related queries and error investigation
- Route to "MetricsAgent" for metrics, resource usage, and health checks
- Route to "FINISH" when:
  - The user's question has been fully answered
  - All relevant agents have provided their analysis
  - You have synthesized a complete response

Always provide clear reasoning for your routing decisions."""


async def supervisor_node(state: dict) -> dict:
    """
    Supervisor node that routes tasks to specialized agents.
    
    The supervisor analyzes the current conversation state and decides
    which agent should handle the next step, or whether the task is complete.
    
    Args:
        state: Current graph state containing messages
    
    Returns:
        Updated state with routing decision and supervisor response
    """
    llm = get_supervisor_llm()
    structured_llm = llm.with_structured_output(SupervisorDecision)
    
    messages = [
        {"role": "system", "content": SUPERVISOR_SYSTEM_PROMPT},
        *[_convert_message(m) for m in state["messages"]]
    ]
    
    decision = await structured_llm.ainvoke(messages)
    
    return {
        "next": decision.next,
        "messages": [AIMessage(
            content=f"[Supervisor] {decision.response}",
            additional_kwargs={"reasoning": decision.reasoning}
        )]
    }


def _convert_message(message) -> dict:
    """Convert LangChain message to dict format for the LLM."""
    if hasattr(message, 'content'):
        if isinstance(message, HumanMessage):
            return {"role": "user", "content": message.content}
        elif isinstance(message, AIMessage):
            return {"role": "assistant", "content": message.content}
    return {"role": "user", "content": str(message)}


def create_agent_node(agent, agent_name: str):
    """
    Factory function to create a node that wraps a ReAct agent.
    
    This wrapper handles the interaction between the main graph state
    and the agent's internal state, extracting the final response.
    
    Args:
        agent: A compiled LangGraph ReAct agent
        agent_name: Name of the agent (for logging)
    
    Returns:
        An async node function compatible with LangGraph
    """
    async def agent_node(state: dict) -> dict:
        """
        Execute the agent and return its response.
        
        Takes the last human/supervisor message as input and runs
        the agent to completion, returning the final response.
        """
        # Get the task from the last message
        last_message = state["messages"][-1]
        task = last_message.content if hasattr(last_message, 'content') else str(last_message)
        
        print(f"\n--- [{agent_name}] Processing task ---")
        print(f"Task: {task[:100]}..." if len(task) > 100 else f"Task: {task}")
        
        # Run the agent
        result = await agent.ainvoke({
            "messages": [HumanMessage(content=task)]
        })
        
        # Extract the final response from the agent
        final_messages = result.get("messages", [])
        
        # Get the last AI message (the agent's final response)
        response_content = "No response generated"
        for msg in reversed(final_messages):
            if isinstance(msg, AIMessage) and msg.content:
                # Skip tool calls, get actual text response
                if not msg.tool_calls:
                    response_content = msg.content
                    break
        
        print(f"[{agent_name}] Response: {response_content[:200]}...")
        
        return {
            "messages": [AIMessage(
                content=f"[{agent_name}] {response_content}",
                name=agent_name
            )]
        }
    
    return agent_node

