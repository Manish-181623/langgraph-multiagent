# agents/rag_agent.py
import logging
from langchain_core.messages import AIMessage
from langchain.agents import create_agent
from langchain_core.tools import Tool
from config.llm_config import get_llm
from langchain_core.prompts import ChatPromptTemplate
from tools.rag_tools import rag_tools

logger = logging.getLogger(__name__)

def create_rag_agent(llm):
    """
    Creates a RAG agent specialized in knowledge base retrieval.
    """
    # Simply returns the llm with tools bound
    return llm.bind_tools(rag_tools)

def rag_node(state):
    """LangGraph node for RAG agent"""
    task = state["task"]
    logger.info(f"RAG agent processing task: {task}")
    
    try:
        provider = state.get("llm_provider")
        model = state.get("llm_model")
        llm = get_llm(provider=provider, model=model)
        
        # System prompt for RAG
        system_prompt = """You are a knowledge base specialist.
        Use RAG tools to retrieve and synthesize information from the knowledge base.
        Always provide context and cite document sources.
        If information is not in the knowledge base, say so clearly.
        
        STRICT TOOL USE RULES:
        1. When you need to search, use the 'search_knowledge_base' tool.
        2. Provide your search query clearly.
        3. Do not assume or make up technical information; rely only on the retrieved context.
        
        Capabilities:
        - Document search and retrieval
        - Question answering from knowledge base
        - Multi-document synthesis
        - Context-aware responses"""
        
        # If using Groq, add more specific instructions about tool formatting
        if provider == "groq":
            system_prompt += "\n\nCRITICAL: When using tools, ensure you provide the arguments in valid JSON format as defined in the tool schema. Do not include any text outside the tool call if you are making a tool call."
        
        prompt = ChatPromptTemplate.from_messages([
            ("system", system_prompt),
            ("human", "{input}")
        ])
        
        llm_with_tools = llm.bind_tools(rag_tools)
        chain = prompt | llm_with_tools
        
        # Invoke the LLM
        try:
            ai_msg = chain.invoke({"input": task})
        except Exception as invoke_err:
            # Handle Groq/Llama3 specific tool calling errors (Error 400)
            # The model sometimes outputs: <function=tool_name{args}> instead of JSON
            err_str = str(invoke_err)
            if "failed_generation" in err_str:
                import re
                import json
                
                logger.warning(f"Caught Groq tool error, attempting fallback parse: {err_str[:200]}...")
                
                # Regex to extract <function=name{args}>
                # Pattern: <function=(\w+)(.*?)> or similar variants
                match = re.search(r"failed_generation':\s*['\"]<function=(\w+)(.*?)>['\"]", err_str, re.DOTALL)
                if not match:
                    # Try simpler pattern just in case
                    match = re.search(r"<function=(\w+)(.*?)>", err_str, re.DOTALL)
                
                if match:
                    tool_name = match.group(1)
                    raw_args = match.group(2)
                    
                    logger.info(f"Fallback raw args: {raw_args}, tool: {tool_name}")
                    
                    try:
                        # Improved extraction: Look for the first valid JSON object in the args
                        # This handles cases like: {"arg": "val"} </function> or other suffix garbage
                        json_match = re.search(r'(\{.*?\})', raw_args, re.DOTALL)
                        
                        if json_match:
                            args_str = json_match.group(1)
                        else:
                            # Fallback: simple cleanup
                            args_str = raw_args.replace("</function>", "").strip()
                            if not args_str.startswith("{"):
                                args_str = "{" + args_str.split("{", 1)[-1] if "{" in args_str else "{}"
                            
                        logger.info(f"Target JSON string: {args_str}")
                        tool_args = json.loads(args_str)
                        
                        # Find and execute tool
                        selected_tool = next((t for t in rag_tools if t.name == tool_name), None)
                        if selected_tool:
                            tool_output = selected_tool.invoke(tool_args)
                            
                            # Synthesize
                            synthesis_prompt = f"""Based on these knowledge base search results, answer the user's question clearly. 
Search Results: Tool: {tool_name}\nOutput: {str(tool_output)}\n\nOriginal Question: {task}"""
                            
                            response_content = llm.invoke(synthesis_prompt).content
                            
                            return {
                                "rag_result": response_content,
                                "messages": [AIMessage(content=f"RAG: {response_content}")],
                                "routing_decisions": state.get("routing_decisions", []) + ["rag_fallback"]
                            }
                    except Exception as parse_err:
                        logger.error(f"Fallback parsing failed: {parse_err}")
            
            # If fallback failed, re-raise
            raise invoke_err

        response_content = ai_msg.content
        
        # If the LLM wants to use tools
        if ai_msg.tool_calls:
            results = []
            for tool_call in ai_msg.tool_calls:
                selected_tool = next(t for t in rag_tools if t.name == tool_call["name"])
                tool_output = selected_tool.invoke(tool_call["args"])
                results.append(f"Tool: {tool_call['name']}\nOutput: {str(tool_output)}")
            
            # Use LLM to synthesize tool results
            synthesis_prompt = f"""Based on these knowledge base search results, answer the user's question clearly.
Always cite the source/document if available.

Search Results:
{chr(10).join(results)}

Original Question: {task}
"""
            response_content = llm.invoke(synthesis_prompt).content
            
        logger.info(f"RAG agent response: {response_content[:100]}...")

        return {
            "rag_result": response_content,
            "messages": [AIMessage(content=f"RAG: {response_content}")],
            "routing_decisions": state.get("routing_decisions", []) + ["rag"]
        }
    except Exception as e:
        logger.error(f"RAG agent error: {e}")
        return {
            "rag_result": f"I encountered an error while searching the knowledge base: {str(e)}",
            "messages": [AIMessage(content=f"RAG: Error - {str(e)}")],
            "routing_decisions": state.get("routing_decisions", []) + ["rag"]
        }