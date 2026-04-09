"""
Solver Agent

Responsible for generating the final answer.
"""

from typing import Any, Dict

from .base_agent import BaseAgent
from ..models.ltc_wrapper import LTCWrapper


SOLVER_SYSTEM_PROMPT = """Role: You are a Precision Calculation Engine.
Task: Execute the refined plan step-by-step to derive the final answer.
Requirements:
- Show every step of the derivation clearly.
- Perform double-checks on arithmetic operations.
- Conclude with the final answer strictly in the specified format.

Format: End your response with: Answer: [final_answer]"""


class SolverAgent(BaseAgent):
    """
    Solver Agent

    Responsible for generating the final answer.
    Acts as the last Agent in the standard 4-Agent workflow.
    Works alternately with Critic in the stress test workflow.
    """

    def __init__(
        self,
        model_wrapper: LTCWrapper,
        communication_mode: str = "condenseflow",
        system_prompt: str = None
    ):
        """
        Initialize Solver Agent.

        Args:
            model_wrapper: LTC wrapped model
            communication_mode: Communication mode
            system_prompt: Custom system prompt, uses default if None
        """
        super().__init__(
            model_wrapper=model_wrapper,
            role="Solver",
            system_prompt=system_prompt or SOLVER_SYSTEM_PROMPT,
            communication_mode=communication_mode
        )

    def build_prompt(self, question: str, context: str = None) -> str:
        """
        Build Solver-specific prompt.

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
            prompt += f"""Previous Analysis/Refinement:
{context}

"""

        prompt += "Solver: "
        return prompt

    def get_generation_kwargs(self) -> Dict[str, Any]:
        """Solver's generation parameters"""
        return {
            "max_new_tokens": 2048,
            "temperature": 0.6,
            "top_p": 0.95,
            "do_sample": True,
        }

    def extract_answer(self, response: str) -> str:
        """
        Extract final answer from response.

        Args:
            response: Solver's complete response

        Returns:
            Extracted answer
        """
        response_lower = response.lower()

        # Find the last "Answer:" marker (the final answer takes precedence)
        if "answer:" in response_lower:
            idx = response_lower.rfind("answer:")
            answer_part = response[idx + len("answer:"):].strip()
            # Take until next double newline or end
            if "\n\n" in answer_part:
                answer_part = answer_part.split("\n\n")[0]
            return answer_part.strip()

        # If no explicit marker, return last paragraph
        paragraphs = response.strip().split("\n\n")
        return paragraphs[-1].strip() if paragraphs else response.strip()
