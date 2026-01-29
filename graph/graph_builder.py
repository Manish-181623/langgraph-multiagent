# graph/graph_builder.py
from langgraph.graph import StateGraph, END
from graph.state import AgentState
from agents.calculator_agent import calculator_node
from agents.websearch_agent import websearch_node
from agents.rag_agent import rag_node
from agents.supervisor import supervisor_node, should_continue

def create_graph():
    """
    Creates the LangGraph workflow.
    This is the core of the multi-agent system.
    """
    
    # Initialize the graph with our state schema
    workflow = StateGraph(AgentState)
    
    # Add nodes (agents)
    workflow.add_node("supervisor", supervisor_node)
    workflow.add_node("calculator", calculator_node)
    workflow.add_node("websearch", websearch_node)
    workflow.add_node("rag", rag_node)
    
    # Add edges
    # Start with supervisor
    workflow.set_entry_point("supervisor")
    
    # Conditional routing from supervisor to agents
    workflow.add_conditional_edges(
        "supervisor",
        should_continue,
        {
            "calculator": "calculator",
            "websearch": "websearch",
            "rag": "rag",
            "end": END
        }
    )
    
    # After each agent, go back to supervisor for next decision
    workflow.add_edge("calculator", "supervisor")
    workflow.add_edge("websearch", "supervisor")
    workflow.add_edge("rag", "supervisor")
    
    # Compile the graph
    app = workflow.compile()
    
    return app

def visualize_graph(app):
    """
    Visualize the graph structure.
    LangGraph provides built-in visualization.
    """
    try:
        from IPython.display import Image, display
        display(Image(app.get_graph().draw_mermaid_png()))
    except Exception:
        print("Graph visualization requires graphviz and IPython")
        print(app.get_graph().draw_mermaid())