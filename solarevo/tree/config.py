"""Settings of a tree search: those of an episode plus the shape of the tree."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Literal, Mapping, Optional, Tuple, get_args, get_type_hints

from solarevo.episode import ConfigError, EpisodeConfig, _cast, parse_gpus

Mode = Literal["rollout_tree", "inference_funnel"]


@dataclass(frozen=True)
class TreeSearchConfig:
    """``episode`` supplies the data, model, LLM and L2 settings. Its ``max_trials``, ``hpo_trial_cost`` and
    ``trace_out`` have no effect here: every branch has one trial, of whatever kind.

    ``rollout_tree`` keeps all siblings for training data. ``inference_funnel`` trains only the most promising
    candidates and is for inference; its traces are not on-policy.
    """

    episode: EpisodeConfig = field(default_factory=EpisodeConfig)
    mode: Mode = "rollout_tree"
    max_depth: int = 2
    branch_factor: int = 4  # rollout_tree: branches per parent
    beam_width: int = 1  # rollout_tree: how many nodes of a level are expanded
    max_total_l2_runs: int = 10  # of the whole tree; an HPO counts as one
    branch_workers: int = 4  # threads for the LLM and L1; L2 runs one at a time per GPU
    gpus: Tuple[str, ...] = ()  # empty: episode.cuda_visible_devices
    candidate_patches: int = 3  # inference_funnel: branches per level
    eval_top_k: int = 1  # inference_funnel: how many of them get an L2 run
    branch_temperature: Optional[float] = None  # None: that of episode.request_params
    expand_on_no_gain: bool = False  # go on from the best scored node if none gained
    tree_id: Optional[str] = None  # default: episode.episode_id, else generated
    tree_out: Optional[str] = None  # default: <runs_root>/tree_trace.jsonl

    @classmethod
    def from_mapping(cls, values: Mapping[str, Any]) -> "TreeSearchConfig":
        """From a flat mapping of tree and episode settings, or one with the episode's under ``episode``."""
        if not isinstance(values, Mapping):
            raise ConfigError("The tree settings must be a mapping")
        hints = {name: hint for name, hint in get_type_hints(cls).items() if name != "episode"}
        tree = {name: value for name, value in values.items() if name in hints}
        rest = {name: value for name, value in values.items() if name not in hints}
        if "episode" in rest:
            episode = rest.pop("episode")
            if not isinstance(episode, Mapping):
                raise ConfigError("episode must be a mapping")
            if "api_key" in rest:
                EpisodeConfig.from_mapping(rest)  # raises with advice
            if rest:
                raise ConfigError(f"Unknown settings next to 'episode': {', '.join(sorted(map(str, rest)))}")
            rest = dict(episode)
        checked: Dict[str, Any] = {}
        for name, value in tree.items():
            if value is None:
                continue  # the default
            if name == "gpus":
                checked[name] = _gpus(value)
            elif name == "mode":
                checked[name] = _cast(name, str, value)
            elif name == "tree_out":
                checked[name] = str(Path(_cast(name, str, value)).expanduser().absolute())
            else:
                checked[name] = _cast(name, hints[name], value)
        return cls(episode=EpisodeConfig.from_mapping(rest), **checked)

    def validate(self) -> None:
        """Check limits, paths and the episode's settings before anything starts."""
        if self.mode not in get_args(Mode):
            raise ConfigError(f"mode must be one of {', '.join(get_args(Mode))}, got {self.mode!r}")
        for name in ("max_depth", "max_total_l2_runs", "branch_workers", "candidate_patches", "eval_top_k", "beam_width"):
            if getattr(self, name) < 1:
                raise ConfigError(f"{name} must be at least 1")
        if self.eval_top_k > self.candidate_patches:
            raise ConfigError("eval_top_k must not exceed candidate_patches")
        if self.mode == "rollout_tree":
            if self.branch_factor < 2:
                raise ConfigError("branch_factor must be at least 2: siblings are compared with each other")
            if self.beam_width > self.branch_factor:
                raise ConfigError("beam_width must not exceed branch_factor")
        if self.branch_temperature is not None and not self.branch_temperature >= 0:
            raise ConfigError("branch_temperature must not be negative")
        # Shorter than an episode_id may be, because the workspaces of the branches add their node_id.
        tree_id = self.tree_id or self.episode.episode_id
        if tree_id and not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,99}", tree_id):
            raise ConfigError(f"tree_id may have up to 100 letters, digits, '.', '_' and '-', got {tree_id!r}")
        self.episode.validate()

    @property
    def tree_path(self) -> Path:
        return Path(self.tree_out or Path(self.episode.runs_root, "tree_trace.jsonl"))


def _gpus(value: Any) -> Tuple[str, ...]:
    if isinstance(value, (list, tuple)):
        if not value:
            return ()
        value = ",".join(map(str, value))
    try:
        return tuple(dict.fromkeys(parse_gpus(str(value))))
    except ConfigError as exc:
        raise ConfigError(str(exc).replace("--gpus", "gpus")) from None
