import logging
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.tools import Tool
from config.llm_config import get_llm
from langchain_core.prompts import ChatPromptTemplate
from tools.calculator_tools import calculator_tools

logger = logging.getLogger(__name__)

def calculator_node(state):
    """
    LangGraph node function for calculator agent.
    Performs direct calculations without LLM for simple expressions.
    """
    task = state["task"]
    logger.info(f"Calculator agent processing task: {task}")
    
    # Try direct calculation first (no LLM needed)
    try:
        from tools.calculator_tools import calculate
        
        # For simple expressions, use calculator tool directly
        is_simple, extracted_expr = is_simple_calculation(task)
        if is_simple and extracted_expr:
            result = calculate.invoke(extracted_expr)
            # If tool returns a success (not an error string)
            if not result.startswith("Error:"):
                return {
                    "calculator_result": result,
                    "messages": [AIMessage(content=f"Calculator: {result}")],
                    "routing_decisions": state.get("routing_decisions", []) + ["calculator"]
                }
            logger.info(f"Direct calculation failed on '{extracted_expr}', falling back to LLM: {result}")
        
        # For complex calculations or when direct fails, use LLM
        provider = state.get("llm_provider")
        model = state.get("llm_model")
        llm = get_llm(provider=provider, model=model)
        
        # Instead of old create_agent, use a more reliable pattern
        # specialize for tool calling
        llm_with_tools = llm.bind_tools(calculator_tools)
        
        system_prompt = """You are a mathematical calculation specialist.
Use the calculator tools to solve mathematical problems accurately.
Always show your work and explain the calculation steps.

Capabilities:
- Basic arithmetic (add, subtract, multiply, divide)
- Advanced math (powers, roots, trigonometry)
- Statistical calculations
- Equation solving"""
        
        prompt = ChatPromptTemplate.from_messages([
            ("system", system_prompt),
            ("human", "{input}")
        ])
        
        chain = prompt | llm_with_tools
        
        # For simple tool calling agent, we can just invoke it
        ai_msg = chain.invoke({"input": task})
        
        # If the LLM didn't use a tool but answered directly
        response_content = ai_msg.content
        
        # If tool calls are present, we should ideally handle them
        # For now, let's keep it simple and handle the response or tool output
        if ai_msg.tool_calls:
            # Handle tool calls manually for simplicity in this node
            results = []
            for tool_call in ai_msg.tool_calls:
                selected_tool = next(t for t in calculator_tools if t.name == tool_call["name"])
                tool_output = selected_tool.invoke(tool_call["args"])
                results.append(tool_output)
            
            # Combine results or let LLM summarize
            final_prompt = f"Based on these calculation results: {results}, answer the user: {task}"
            final_response = llm.invoke(final_prompt).content
            response_content = final_response
        
        return {
            "calculator_result": response_content,
            "messages": [AIMessage(content=f"Calculator: {response_content}")],
            "routing_decisions": state.get("routing_decisions", []) + ["calculator"]
        }
        
    except Exception as e:
        logger.error(f"Calculator agent error: {e}")
        return {
            "calculator_result": f"I had trouble with that calculation: {str(e)}",
            "messages": [AIMessage(content=f"Calculator: Error - {str(e)}")],
            "routing_decisions": state.get("routing_decisions", []) + ["calculator"]
        }

def is_simple_calculation(task):
    """Check if task is a simple calculation that doesn't need LLM"""
    import re
    
    # Remove common prefixes and clean up
    clean_task = task.lower().strip()
    
    # Mathematical character whitelist for "simple" detection
    math_chars = r'[0-9\.\+\-\*\/\(\)\s,sqrtpowlogexpincoapiet]+'
    
    # Extract mathematical expression from natural language
    math_patterns = [
        r'what\s+is\s+([' + math_chars + r']*)',
        r'calculate\s+([' + math_chars + r']*)',
        r'compute\s+([' + math_chars + r']*)',
        r'solve\s+([' + math_chars + r']*)',
        r'^([' + math_chars + r']*)$', # Just the expression itself
    ]
    
    # First try specific function patterns for high confidence
    if 'sqrt(' in clean_task:
        sqrt_match = re.search(r'sqrt\(\s*([0-9\.\+\-\*\/\(\)\s]*)\s*\)', clean_task)
        if sqrt_match:
            return True, f'sqrt({sqrt_match.group(1).strip()})'
    
    # Then try general patterns
    for pattern in math_patterns:
        match = re.search(pattern, clean_task)
        if match:
            expr = match.group(1).strip()
            # Must contain at least one number and one operator/function
            if re.search(r'[0-9]', expr) and re.search(r'[\+\-\*\/\(\)]|sqrt|pow|log|sin|cos', expr):
                # Ensure no non-math words are in the expression
                # This is a bit tricky, but we can check if it contains any common words
                words = re.findall(r'[a-z]+', expr)
                forbidden_words = [w for w in words if w not in ['sqrt', 'pow', 'log', 'exp', 'sin', 'cos', 'tan', 'pi', 'e']]
                if not forbidden_words:
                    return True, expr
    
    return False, None