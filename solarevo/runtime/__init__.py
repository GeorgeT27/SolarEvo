"""SolarEvo runtime: pure-Python environment state machine and trace persistence.

Nothing imported here touches HTTP or the OpenAI SDK, so veRL rollout workers can
`from solarevo.runtime import SolarEvoEnv` directly. The OpenAI driver is opt-in:
`from solarevo.runtime.runner import OpenAIRunner`.
"""

from .env import FoldedSegment, SolarEvoEnv
from .messages import normalize_assistant_message, prompt_sha256, split_reasoning
from .trace_logger import TraceLogger

__all__ = [
    "FoldedSegment",
    "SolarEvoEnv",
    "TraceLogger",
    "normalize_assistant_message",
    "prompt_sha256",
    "split_reasoning",
]
