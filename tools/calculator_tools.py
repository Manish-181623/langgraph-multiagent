# tools/calculator_tools.py
from langchain.tools import tool
import math
import re

@tool
def calculate(expression: str) -> str:
    """
    Evaluates mathematical expressions safely.
    Supports basic arithmetic, powers, roots, and common functions.
    
    Args:
        expression: Mathematical expression to evaluate (e.g., "2 + 2", "sqrt(16)")
    
    Returns:
        Result of the calculation as a string
    """
    try:
        # Safe evaluation with limited scope
        allowed_names = {
            'sqrt': math.sqrt,
            'pow': math.pow,
            'sin': math.sin,
            'cos': math.cos,
            'tan': math.tan,
            'log': math.log,
            'exp': math.exp,
            'pi': math.pi,
            'e': math.e
        }
        
        result = eval(expression, {"__builtins__": {}}, allowed_names)
        return f"Result: {result}"
    except Exception as e:
        return f"Error: {str(e)}"

@tool
def solve_equation(equation: str) -> str:
    """
    Solves simple algebraic equations.
    
    Args:
        equation: Equation to solve (e.g., "2x + 5 = 15")
    
    Returns:
        Solution to the equation
    """
    # This is simplified - in production use sympy
    return "Equation solving requires sympy integration"

calculator_tools = [calculate, solve_equation]


