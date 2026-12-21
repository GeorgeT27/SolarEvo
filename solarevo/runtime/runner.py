"""OpenAI-protocol driver for the environment (Phases 1-3 collection, SGPO, production)."""

from __future__ import annotations

from typing import Any, Dict, Optional

from .env import SolarEvoEnv
from .llm_client import OpenAIChatClient
from .trace_logger import TraceLogger


class OpenAIRunner:
    """Feeds `env.messages` to a chat client until the episode ends. Holds no episode state."""

    def __init__(self, env: SolarEvoEnv, client: OpenAIChatClient, trace_logger: Optional[TraceLogger] = None) -> None:
        self.env = env
        self.client = client
        self.trace_logger = trace_logger

    def run(self) -> Dict[str, Any]:
        """Run one episode and return its trace record; a failed run is still logged, then re-raised."""
        self.env.reset()
        try:
            done = False
            while not done:
                action = self.client.complete(self.env.messages, self.env.tools)
                _, _, done, _ = self.env.step(action)
        except BaseException:
            self.env.abort("runner_error")
            self._log()
            raise
        return self._log()

    def _log(self) -> Dict[str, Any]:
        record = {"model": self.client.model, **self.env.episode_record()}
        if self.trace_logger is not None:
            self.trace_logger.write(record)
        return record
