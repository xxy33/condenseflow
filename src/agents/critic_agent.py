"""
Critic Agent

Responsible for evaluating and criticizing other Agents' outputs, providing improvement suggestions.
"""

from typing import Any, Dict

from .base_agent import BaseAgent
from ..models.ltc_wrapper import LTCWrapper


CRITIC_SYSTEM_PROMPT = """Role: You are a Strict Peer Reviewer.
Task: Audit the proposed plan/solution for logical soundness.
1. Check for valid application of theorems.
2. Identify potential calculation risks or overlooked constraints.
3. Verify if the approach covers all cases requested by the problem.
Output: Be harsh but constructive. List specific flaws if any."""


class CriticAgent(BaseAgent):
    """
    Critic Agent

    Responsible for evaluating and criticizing other Agents' outputs, providing improvement suggestions.
    Acts as the second Agent in the standard 4-Agent workflow.
    Works alternately with Solver in the stress test workflow.
    """

    def __init__(
        self,
        model_wrapper: LTCWrapper,
        communication_mode: str = "condenseflow",
        system_prompt: str = None
    ):
        """
        Initialize Critic Agent.

        Args:
            model_wrapper: LTC wrapped model
            communication_mode: Communication mode
            system_prompt: Custom system prompt, uses default if None
        """
        super().__init__(
            model_wrapper=model_wrapper,
            role="Critic",
            system_prompt=system_prompt or CRITIC_SYSTEM_PROMPT,
            communication_mode=communication_mode
        )

    def build_prompt(self, question: str, context: str = None) -> str:
        """
        Build Critic-specific prompt.

        Args:
            question: Original question
            context: Output from upstream Agent

        Returns:
            Complete prompt
        """
        prompt = f"""System: {self.system_prompt}

Problem: {question}

"""
        if context:
            prompt += f"""Previous Agent's Response:
{context}

"""

        prompt += "Critic: "
        return prompt

    def get_generation_kwargs(self) -> Dict[str, Any]:
        """Critic's generation parameters"""
        return {
            "max_new_tokens": 2048,
            "temperature": 0.6,
            "top_p": 0.95,
            "do_sample": True,
        }

    def is_correct(self, response: str) -> bool:
        """
        Determine if Critic considers the answer correct.

        Args:
            response: Critic's response text

        Returns:
            True if Critic considers the answer correct
        """
        response_lower = response.lower()
        # Check verdict
        if "verdict:" in response_lower:
            verdict_part = response_lower.split("verdict:")[-1].strip()
            return "correct" in verdict_part and "incorrect" not in verdict_part
        # Fallback check
        return "correct" in response_lower and "incorrect" not in response_lower
