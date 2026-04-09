"""
Refiner Agent

Responsible for optimizing and improving solutions based on feedback.
"""

from typing import Any, Dict

from .base_agent import BaseAgent
from ..models.ltc_wrapper import LTCWrapper


REFINER_SYSTEM_PROMPT = """Role: You are a Lead Solution Architect.
Task: Synthesize the original plan and the Critic's feedback into a robust, executable guide.
1. Fix the flaws identified by the Critic.
2. Optimize the steps for clarity and precision.
3. Ensure all constraints from the problem statement are explicitly addressed."""


class RefinerAgent(BaseAgent):
    """
    Refiner Agent

    Responsible for optimizing and improving solutions based on feedback.
    Acts as the third Agent in the standard 4-Agent workflow.
    """

    def __init__(
        self,
        model_wrapper: LTCWrapper,
        communication_mode: str = "condenseflow",
        system_prompt: str = None
    ):
        """
        Initialize Refiner Agent.

        Args:
            model_wrapper: LTC wrapped model
            communication_mode: Communication mode
            system_prompt: Custom system prompt, uses default if None
        """
        super().__init__(
            model_wrapper=model_wrapper,
            role="Refiner",
            system_prompt=system_prompt or REFINER_SYSTEM_PROMPT,
            communication_mode=communication_mode
        )

    def build_prompt(self, question: str, context: str = None) -> str:
        """
        Build Refiner-specific prompt.

        Args:
            question: Original question
            context: Feedback from Critic

        Returns:
            Complete prompt
        """
        prompt = f"""System: {self.system_prompt}

Problem: {question}

"""
        if context:
            prompt += f"""Critic's Feedback:
{context}

"""

        prompt += "Refiner: "
        return prompt

    def get_generation_kwargs(self) -> Dict[str, Any]:
        """Refiner's generation parameters"""
        return {
            "max_new_tokens": 2048,
            "temperature": 0.6,
            "top_p": 0.95,
            "do_sample": True,
        }
