"""Which hyperparameters ``mode='l2_hpo'`` may search, and how a setting gets into the model's YAML.

A setting is written to the YAML of the experiment, not passed beside it: the trial then trains exactly what
the same edit made with ``apply_patch`` would train, and the winner is an ordinary version of the model.
"""

from __future__ import annotations

import ast
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterator, List, Mapping, Optional, Set, Tuple, Union

import yaml

from solarevo.tools.context import HpoSpaceError
from solarevo.tools.schemas import MAX_HPO_DIMENSIONS

from .l2_proxy_runner import DATA_COLUMNS, L2ProxyConfig

MAX_CHOICES = 8

# train.<name> -> key of the YAML section ``optimization`` (OPTIMIZATION_FIELDS of the frozen pipeline) and
# the allowed values. The length of the training is no hyperparameter: every experiment has the same budget.
TRAIN_PARAMETERS: Mapping[str, Tuple[str, float, float]] = {
    "lr": ("learning_rate", 1e-7, 1.0),
    "weight_decay": ("weight_decay", 0.0, 1.0),
    "grad_clip": ("grad_clip", 1e-3, 1e3),
    "pct_start": ("pct_start", 0.01, 0.99),
}
# Names that describe data or evaluation. They belong to other sections, but must not be reachable by any path.
_FROZEN_NAMES = frozenset(DATA_COLUMNS) | {
    "data", "dataset", "evaluation", "eval_shell", "inference", "runtime", "seed", "random_seed", "capacity", "capacity_col", "capacity_mode",
    "entity_col", "ts_col", "label_col", "pred_len", "prediction_length", "future_len", "context_len", "context_length", "past_len",
}

Scalar = Union[bool, int, float, str]
YamlPath = Tuple[str, ...]


@dataclass(frozen=True)
class Choices:
    values: Tuple[Scalar, ...]


@dataclass(frozen=True)
class Range:
    low: float
    high: float
    integer: bool = False
    log: bool = False

    def at(self, position: float) -> float:
        """The value at ``position`` in [0, 1], evenly spread on the range's own scale."""
        if self.log:
            value = math.exp(math.log(self.low) + position * (math.log(self.high) - math.log(self.low)))
        else:
            value = self.low + position * (self.high - self.low)
        return self.clean(value)

    def clean(self, value: float) -> float:
        """Four significant digits, inside the range; what is recorded is then what was trained."""
        value = round(value) if self.integer else float(f"{value:.4g}")
        return min(max(value, self.low), self.high)


Dimension = Union[Choices, Range]


@dataclass(frozen=True)
class HpoPlan:
    """A checked search space and the config file it applies to."""

    dimensions: Mapping[str, Dimension]
    config_rel: str  # relative to the workspace
    current: Mapping[str, Scalar]  # present settings, as far as the YAML names them

    @property
    def changes_model(self) -> bool:
        return any(name.startswith("model.") for name in self.dimensions)

    def render(self, text: str, params: Mapping[str, Scalar]) -> str:
        """The YAML ``text`` with ``params`` in it."""
        for name, value in params.items():
            text = set_yaml_value(text, _yaml_path(name), value)
        return text


def make_plan(workspace: Path, config: L2ProxyConfig, space: Mapping[str, Any]) -> HpoPlan:
    """Check ``space`` against the model in ``workspace``. Raises HpoSpaceError with a message for the model."""
    if not isinstance(space, Mapping) or not space:
        raise HpoSpaceError("hpo_space must map hyperparameter names to a list of choices or a range {low, high}.")
    if len(space) > MAX_HPO_DIMENSIONS:
        raise HpoSpaceError(f"hpo_space has {len(space)} hyperparameters; at most {MAX_HPO_DIMENSIONS} are allowed.")
    model_dir = workspace / "forecast_backbones" / f"exp_{config.base_model}"
    path = (workspace / config.template_path).resolve()
    if not path.is_relative_to(model_dir):
        raise HpoSpaceError(f"The model config {config.template_path} is not inside {model_dir.name}/, so it cannot be tuned.")
    try:
        native = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, yaml.YAMLError) as exc:
        raise HpoSpaceError(f"The model config {config.template_path} cannot be read: {type(exc).__name__}.") from exc
    if not isinstance(native, dict):
        raise HpoSpaceError(f"The model config {config.template_path} is not a mapping.")

    code_names = _names_in_code(model_dir)
    dimensions: Dict[str, Dimension] = {}
    current: Dict[str, Scalar] = {}
    for name, spec in space.items():
        yaml_path = _checked_path(name, native, code_names)
        if _is_pinned(name, config.overrides):
            raise HpoSpaceError(f"{name} is fixed by the settings of this episode, so tuning it would change nothing.")
        dimensions[name] = _dimension(name, spec)
        value = _lookup(native, yaml_path)
        if isinstance(value, (bool, int, float, str)):
            _check_kind(name, dimensions[name], value)
            current[name] = value
        elif value is not None:
            raise HpoSpaceError(f"{name} is a section or list of the config, not a single value.")
    if all(isinstance(d, Choices) and set(d.values) == {current.get(n)} for n, d in dimensions.items()):
        raise HpoSpaceError("hpo_space contains only the present setting.")
    return HpoPlan(dimensions, path.relative_to(workspace).as_posix(), current)


def _yaml_path(name: str) -> YamlPath:
    section, _, rest = name.partition(".")
    return ("optimization", TRAIN_PARAMETERS[rest][0]) if section == "train" else tuple(name.split("."))


def _checked_path(name: Any, native: Mapping[str, Any], code_names: Set[str]) -> YamlPath:
    parts = name.split(".") if isinstance(name, str) else []
    allowed = f"Allowed are {', '.join(f'train.{key}' for key in TRAIN_PARAMETERS)} and model.<name>."
    if frozen := sorted(_FROZEN_NAMES.intersection(parts)):
        raise HpoSpaceError(f"{name} touches data, evaluation or seeds ({', '.join(frozen)}), which are frozen. {allowed}")
    if len(parts) < 2 or not all(parts) or parts[0] not in ("train", "model") or (parts[0] == "train" and name[6:] not in TRAIN_PARAMETERS):
        raise HpoSpaceError(f"{name!r} is not a tunable hyperparameter. {allowed}")
    path = _yaml_path(name)
    section: Any = native
    for part in path[:-1]:
        section = section.get(part, {}) if isinstance(section, dict) else None
    if path[0] not in native or not isinstance(section, dict):
        raise HpoSpaceError(f"The model config has no section '{'.'.join(path[:-1])}' for {name}.")
    if parts[0] == "model" and path[-1] not in code_names:
        raise HpoSpaceError(f"No code of this model reads '{path[-1]}', so tuning {name} would change nothing.")
    return path


def _names_in_code(model_dir: Path) -> Set[str]:
    """Every name the model's Python files mention in any way that could read a config value.

    Generous on purpose: it only has to catch misspelt and forgotten settings.
    """
    names: Set[str] = set()
    for path in model_dir.rglob("*.py"):
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, SyntaxError, ValueError):
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                names.update(node.value.split(".") if len(node.value) < 100 else ())
            elif isinstance(node, ast.Attribute):
                names.add(node.attr)
            elif isinstance(node, ast.arg):
                names.add(node.arg)
    return names


def _is_pinned(name: str, overrides: Mapping[str, Any]) -> bool:
    """Whether the episode's own overrides, which beat the YAML, set the value."""
    if name.startswith("train."):
        return name[6:] in (overrides.get("train") or {}) or _lookup(overrides, ("model", "overrides", *_yaml_path(name))) is not None
    return _lookup(overrides, ("model", "overrides", *_yaml_path(name))) is not None


def _lookup(value: Any, path: YamlPath) -> Any:
    for part in path:
        value = value.get(part) if isinstance(value, Mapping) else None
    return value


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _dimension(name: str, spec: Any) -> Dimension:
    if isinstance(spec, list):
        if not 2 <= len(spec) <= MAX_CHOICES or len({repr(value) for value in spec}) != len(spec):
            raise HpoSpaceError(f"{name}: give 2 to {MAX_CHOICES} different choices.")
        if not all(_is_number(value) or isinstance(value, (bool, str)) for value in spec):
            raise HpoSpaceError(f"{name}: choices must be single finite values.")
        dimension: Dimension = Choices(tuple(spec))
        numbers = [value for value in spec if _is_number(value)]
        if name.startswith("train.") and len(numbers) != len(spec):
            raise HpoSpaceError(f"{name}: choices must be numbers.")
    elif isinstance(spec, Mapping):
        if unknown := sorted(map(str, set(spec) - {"low", "high", "type", "log"})):
            raise HpoSpaceError(f"{name}: unknown range keys {unknown}; use low, high, type, log.")
        low: Any = spec.get("low")
        high: Any = spec.get("high")
        kind, log = spec.get("type", "float"), spec.get("log", False)
        if not _is_number(low) or not _is_number(high) or low >= high:
            raise HpoSpaceError(f"{name}: a range needs numbers low < high.")
        if kind not in ("float", "int") or not isinstance(log, bool):
            raise HpoSpaceError(f"{name}: type must be 'float' or 'int', log must be true or false.")
        if kind == "int" and (low != int(low) or high != int(high)):
            raise HpoSpaceError(f"{name}: an int range needs whole numbers.")
        if log and low <= 0:
            raise HpoSpaceError(f"{name}: a log range needs low > 0.")
        dimension = Range(int(low), int(high), True, log) if kind == "int" else Range(float(low), float(high), False, log)
        numbers = [low, high]
    else:
        raise HpoSpaceError(f"{name}: give a list of choices or a range {{low, high}}.")
    if name.startswith("train."):
        _, least, most = TRAIN_PARAMETERS[name[6:]]
        if min(numbers) < least or max(numbers) > most:
            raise HpoSpaceError(f"{name} must stay within [{least:g}, {most:g}].")
    return dimension


def _check_kind(name: str, dimension: Dimension, current: Scalar) -> None:
    values: Tuple[Scalar, ...] = dimension.values if isinstance(dimension, Choices) else (dimension.low,)
    for kind, matches in (("a number", _is_number), ("true or false", lambda v: isinstance(v, bool)), ("text", lambda v: isinstance(v, str))):
        if matches(current) and not all(map(matches, values)):
            raise HpoSpaceError(f"{name} is {current!r} now; every value must be {kind}.")


# -- editing the YAML ------------------------------------------------------------------------------


def set_yaml_value(text: str, path: YamlPath, value: Scalar) -> str:
    """Set one value and keep the rest of the file, comments included, as it is.

    A file whose layout does not allow a local edit is written anew.
    """
    wanted = yaml.safe_load(text)
    section = wanted
    for part in path[:-1]:
        section = section.setdefault(part, {})
    section[path[-1]] = value
    for candidate in _local_edits(text, path, yaml.safe_dump(value).splitlines()[0]):
        try:
            if yaml.safe_load(candidate) == wanted:
                return candidate
        except yaml.YAMLError:
            continue
    return yaml.safe_dump(wanted, allow_unicode=True, sort_keys=False)


def _local_edits(text: str, path: YamlPath, scalar: str) -> Iterator[str]:
    node: Optional[yaml.Node] = yaml.compose(text)
    for depth, part in enumerate(path):
        if not isinstance(node, yaml.MappingNode) or not node.value:
            return
        found: List[yaml.Node] = [child for key, child in node.value if key.value == part]
        if found:
            node = found[-1]
        elif depth == len(path) - 1:
            first = node.value[0][0].start_mark
            line = first.index - first.column
            yield f"{text[:line]}{' ' * first.column}{part}: {scalar}\n{text[line:]}"
            return
        else:
            return
    if isinstance(node, yaml.ScalarNode):
        yield text[: node.start_mark.index] + scalar + text[node.end_mark.index :]
