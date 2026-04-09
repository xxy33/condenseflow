"""
Planner Agent

Responsible for analyzing problems and creating initial solution plans.
"""

from typing import Any, Dict

from .base_agent import BaseAgent
from ..models.ltc_wrapper import LTCWrapper


PLANNER_SYSTEM_PROMPT = """Role: You are a Distinguished Professor of Mathematics and Computer Science.
Task: Given a complex problem, devise a comprehensive solution strategy. Decompose the problem into logical sub-tasks. Identify necessary theorems, formulas, and potential edge cases (e.g., boundary conditions, integer constraints).
Constraint: Do not compute the final numerical answer yet. Focus on the logical path."""


class PlannerAgent(BaseAgent):
    """
    Planner Agent

    Responsible for analyzing problems and creating initial solution plans.
    Acts as the first agent in the standard 4-Agent pipeline.
    """

    def __init__(
        self,
        model_wrapper: LTCWrapper,
        communication_mode: str = "condenseflow",
        system_prompt: str = None
    ):
        """
        Initialize Planner Agent.

        Args:
            model_wrapper: LTC wrapped model
            communication_mode: Communication mode
            system_prompt: Custom system prompt, None uses default
        """
        super().__init__(
            model_wrapper=model_wrapper,
            role="Planner",
            system_prompt=system_prompt or PLANNER_SYSTEM_PROMPT,
            communication_mode=communication_mode
        )

    def build_prompt(self, question: str, context: str = None) -> str:
        """
        Build Planner-specific prompt.

        Args:
            question: Original question
            context: Context (Planner is usually first, so context is None)

        Returns:
            Complete prompt
        """
        prompt = f"""System: {self.system_prompt}

Problem: {question}
"""
        if context:
            prompt += f"""Previous context:
{context}

"""
        prompt += "Planner: "

        return prompt

    def get_generation_kwargs(self) -> Dict[str, Any]:
        """Generation parameters for Planner"""
        return {
            "max_new_tokens": 2048,
            "temperature": 0.6,
            "top_p": 0.95,
            "do_sample": True,
        }
