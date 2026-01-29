# graph/state.py
from typing import TypedDict, Annotated, Sequence
from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages

class AgentState(TypedDict):
    """
    State object that flows through the graph.
    LangGraph automatically manages state updates.
    """
    # Messages are automatically accumulated using add_messages
    messages: Annotated[Sequence[BaseMessage], add_messages]
    
    # Current agent handling the task
    next_agent: str
    
    # Task/query from user
    task: str
    
    # Results from agents
    calculator_result: str
    websearch_result: str
    rag_result: str
    
    # Final response
    final_response: str
    
    # LLM Configuration
    llm_provider: str
    llm_model: str
    
    # Metadata
    routing_decisions: list
    execution_count: int