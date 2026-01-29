import logging
from config.llm_config import get_llm
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from typing import Literal

logger = logging.getLogger(__name__)

def create_supervisor_chain(provider: str = None, model: str = None):
    """
    Creates supervisor chain that routes to appropriate agent.
    This is the core routing logic in LangGraph.
    """
    
    system_prompt = """You are a supervisor managing a team of specialized agents:

1. **Calculator Agent**: Handles mathematical calculations, equations, arithmetic.
   - Use this for any explicit math problems or requests for calculation.

2. **WebSearch Agent**: Searches the internet for general, popular culture, or very recent non-technical information.
   - Use this for: Real-time news, celebrity info, recent events, or general public knowledge.
   
# 3. **RAG Agent**: Retrieves information from INTERNAL/PRIVATE documents.
#    - Use this for: ANY technical question, technical definitions, AWS services, architectures (EC2, S3, RDS, VPC, etc.), or anything that looks like technical documentation.
#    - **EXAMPLES**: "What are the core components of AWS?", "How does S3 work?", "Explain the architecture".
#    - **PRIORITY**: For any query involving technology, cloud providers, , specific platforms or technical terms, ALWAYS try RAG first. Avoid WebSearch for these topics unless specifically asked for "news" or "current prices".

3. **RAG Agent**: Retrieves information from the uploaded knowledge base and internal documents.
   - Use this for: Any questions regarding the specific content, data, or domain-specific context provided in the uploaded files.
   - **EXAMPLES**: "What does the document say about X?", "Summarize the uploaded report", "Explain the concepts mentioned in the files".
   - **PRIORITY**: For any query that appears to target specific provided context, internal policies, or niche domain knowledge, ALWAYS try RAG first. Avoid WebSearch for these topics unless specifically asked for "news" or "current prices".

DECISION LOGIC:
- If a query is technical, route to "rag".
- If a query is general public news/celebrity/vague, route to "websearch".
- **CRITICAL**: If the answer to the task is CLEARLY visible in the "Chat History" provided below, respond with "FINISH". Do not repeat tasks.

OUTPUT FORMAT (STRICT):
- You MUST respond with ONLY a valid JSON object.
- DO NOT provide any preamble, explanation, or conversational text.
- Format: {{"next_agent": "calculator" | "websearch" | "rag" | "FINISH"}}
"""
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "Task: {task}\n\nChat History (Previous agent outputs):\n{messages}\n\nPrevious routing decisions: {routing_decisions}\n\nWhich agent should handle this?")
    ])
    
    llm = get_llm(provider=provider, model=model)
    parser = JsonOutputParser()
    
    chain = prompt | llm | parser
    return chain

def supervisor_node(state):
    """
    Supervisor node that determines routing.
    This is called after each agent execution to decide next step.
    """
    provider = state.get("llm_provider")
    model = state.get("llm_model")
    
    supervisor_chain = create_supervisor_chain(provider=provider, model=model)
    
    # Format messages for the prompt
    messages_str = ""
    for msg in state.get("messages", []):
        role = "Assistant" if hasattr(msg, "content") else "System"
        content = msg.content if hasattr(msg, "content") else str(msg)
        messages_str += f"{role}: {content}\n\n"

    if not messages_str:
        messages_str = "No messages yet."

    logger.info(f"Supervisor evaluating task: {state['task']}")
    
    try:
        raw_llm_chain = create_supervisor_chain(provider=provider, model=model).first | get_llm(provider=provider, model=model)
        
        response = raw_llm_chain.invoke({
            "task": state["task"],
            "messages": messages_str,
            "routing_decisions": state.get("routing_decisions", [])
        })
        
        content = response.content
        logger.info(f"Supervisor raw output: {content}")
        
        # Try to find JSON in the content
        import re
        import json
        
        json_match = re.search(r'\{.*\}', content, re.DOTALL)
        if json_match:
            try:
                result = json.loads(json_match.group())
            except:
                # If regex found it but JSON load failed, use basic parser
                result = JsonOutputParser().parse(content)
        else:
            # Fallback to standard parser
            result = JsonOutputParser().parse(content)
            
        next_agent = result.get("next_agent", "FINISH").lower() # Normalize to lowercase
        logger.info(f"Supervisor decision: {next_agent}")
        
        return {
            "next_agent": next_agent,
            "routing_decisions": state.get("routing_decisions", []) + [f"supervisor_chose_{next_agent}"]
        }
    except Exception as e:
        logger.error(f"Supervisor error: {e}")
        return {
            "next_agent": "finish",
            "routing_decisions": state.get("routing_decisions", []) + ["supervisor_error_finish"]
        }

def should_continue(state) -> Literal["calculator", "websearch", "rag", "end"]:
    """
    Conditional edge function that determines graph flow.
    Maps agent names to the correct graph nodes.
    """
    next_agent = state.get("next_agent", "finish").lower()
    
    if next_agent == "finish" or next_agent == "end":
        return "end"
    
    # Ensure the returned value exists in the graph mapping
    valid_agents = ["calculator", "websearch", "rag"]
    if next_agent in valid_agents:
        return next_agent
    
    # Fallback to end if something goes wrong
    return "end"