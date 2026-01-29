# agents/websearch_agent.py
import logging
from langchain_core.messages import AIMessage
from langchain.agents import create_agent
from langchain_core.tools import Tool
from config.llm_config import get_llm
from langchain_core.prompts import ChatPromptTemplate
from tools.search_tools import search_tools

logger = logging.getLogger(__name__)

def create_websearch_agent(llm):
    """
    Creates a web search agent with LangGraph integration.
    This agent specializes in finding current information online.
    """
    
    system_prompt = """You are a web search specialist.
    Use search tools to find accurate, current information from the internet.
    Always cite your sources and provide URLs.
    Prioritize recent and authoritative sources.
    
    Capabilities:
    - General web search
    - News search
    - Fact verification
    - Real-time information retrieval"""
    
    agent = create_agent(llm, search_tools, system_prompt=system_prompt)
    return agent

def websearch_node(state):
    """
    LangGraph node for web search agent.
    Performs search and synthesizes information using LLM.
    """
    task = state["task"]
    logger.info(f"Web Search agent processing task: {task}")
    
    try:
        provider = state.get("llm_provider")
        model = state.get("llm_model")
        llm = get_llm(provider=provider, model=model)
        
        # Use a more reliable tool-calling pattern
        llm_with_tools = llm.bind_tools(search_tools)
        
        system_prompt = """You are a web search specialist.
        Use search tools to find accurate, current information from the internet.
        Always cite your sources and provide URLs if available.
        Synthesize the information into a clear, helpful response.

        Capabilities:
        - General web search
        - News search
        - Fact verification
        - Real-time information retrieval"""
        
        prompt = ChatPromptTemplate.from_messages([
            ("system", system_prompt),
            ("human", "{input}")
        ])
        
        chain = prompt | llm_with_tools
        
        # Invoke the LLM with tool calling capabilities
        ai_msg = chain.invoke({"input": task})
        
        response_content = ai_msg.content
        
        # If the LLM wants to use tools
        if ai_msg.tool_calls:
            results = []
            raw_data = []
            for tool_call in ai_msg.tool_calls:
                selected_tool = next(t for t in search_tools if t.name == tool_call["name"])
                tool_output = selected_tool.invoke(tool_call["args"])
                
                # If output is a list, it's structured data
                if isinstance(tool_output, list):
                    raw_data.extend(tool_output)
                    # Create a string version for the LLM
                    tool_output_str = "\n".join([f"Title: {r.get('title')}\nSnippet: {r.get('snippet')}\nURL: {r.get('url')}" for r in tool_output if isinstance(r, dict)])
                else:
                    tool_output_str = str(tool_output)
                    
                results.append(f"Tool: {tool_call['name']}\nOutput: {tool_output_str}")
            
            # Use LLM to synthesize tool results
            synthesis_prompt = f"""Based on these web search results, answer the user's question clearly.
Always include relevant links and cite sources.

Search Results:
{chr(10).join(results)}

Original Question: {task}
"""
            response_content = llm.invoke(synthesis_prompt).content
            
            return {
                "websearch_result": response_content,
                "raw_websearch_results": raw_data,
                "messages": [AIMessage(content=f"WebSearch: {response_content}")],
                "routing_decisions": state.get("routing_decisions", []) + ["websearch"]
            }
        
        return {
            "websearch_result": response_content,
            "raw_websearch_results": [],
            "messages": [AIMessage(content=f"WebSearch: {response_content}")],
            "routing_decisions": state.get("routing_decisions", []) + ["websearch"]
        }
        
    except Exception as e:
        logger.error(f"Web search agent error: {e}")
        return {
            "websearch_result": f"I encountered an error while searching the web: {str(e)}",
            "raw_websearch_results": [],
            "messages": [AIMessage(content=f"WebSearch: Error - {str(e)}")],
            "routing_decisions": state.get("routing_decisions", []) + ["websearch"]
        }