"""The library of experience: lessons in files, by layer and domain.

    <experience_kb>/priors/<domain>/      what is generally believed, e.g. from the literature
    <experience_kb>/empiricals/<domain>/  what earlier runs measured

Each file is JSON lines, one lesson per line with ``id``, ``lesson``, ``applicability``, ``limitations`` and ``tags``, or
one lesson as Markdown with the other fields in a front matter. The third layer, the insights of the current branch,
is in ``ToolContext.insights``. Nothing here is written by an episode.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, Iterator, List, Mapping, Optional, Tuple, Union

LAYERS = ("priors", "empiricals")
_FIELDS = {"id", "lesson", "applicability", "limitations", "tags"}
_FRONT_MATTER = re.compile(r"---\s*\n(.*?)\n---\s*\n(.*)", re.DOTALL)

Entry = Dict[str, Any]

# From the knowledge behind autoresearch.regions.SYMPTOM_REGIONS, as lessons to weigh instead of places to edit.
# id, tags (the first is the symptom), lesson, applicability, limitations
_PV_PRIORS: Tuple[Tuple[str, str, str, str, str], ...] = (
    ("pv_mean_bias", "mean_bias bias offset loss normalization",
     "A constant offset over all hours usually comes from the output scaling, the normalization or a loss whose optimum is not the mean.",
     "The bias has the same sign in clear and cloudy hours.",
     "An offset that only one season or station shows is a shift of the data, which a change of the loss does not remove."),
    ("pv_steady_sky_level", "steady_sky_level clear sky irradiance level scale",
     "If clear days have the right shape but the wrong level, the model does not scale the irradiance forecast to the station well.",
     "Clear-sky error that rescaling the day would remove.",
     "The irradiance forecast can itself be biased; then part of the error is not in the model."),
    ("pv_ramp_amplitude", "ramp_amplitude ramp smoothing amplitude quantile",
     "Squared or absolute error reward smooth forecasts under uncertainty, so ramps come out too flat even if their time is right.",
     "Cloudy-ramp error that rescaling would reduce, with a small lag.",
     "Sharper ramps cost score when their time is uncertain, above all a day ahead."),
    ("pv_ramp_late", "ramp_late ramp lag delay persistence late",
     "Ramps that come late are a sign of persistence: the model follows the observed power more than the weather forecast of the target hour.",
     "A positive ramp lag that shifting the forecast would correct.",
     "Within the first hour persistence is hard to beat, so some lag there is no defect."),
    ("pv_peak_bias", "peak_bias peak noon high power underestimate clipping",
     "High power is rare in the training data, so an unweighted loss pulls peaks towards the mean.",
     "Negative bias at high power while the overall bias is small.",
     "Curtailment and inverter clipping limit real peaks; raising them everywhere hurts these stations."),
    ("pv_day_two_decay", "day_two_decay horizon decay long day ahead",
     "Beyond the first day the past power carries little information; what holds up there is known future weather and the daily cycle.",
     "Error on day two clearly above that of day one.",
     "Weather forecasts lose skill with the horizon too, so a part of the decay stays."),
    ("pv_daily_residual", "daily_residual periodicity autocorrelation calendar daily cycle",
     "Residuals that repeat every 24 hours mean that a daily pattern of the station, such as shading or panel orientation, was not learned.",
     "High autocorrelation of the residuals at one day.",
     "A bias at noon shows up in this number as well, so both may be one defect."),
    ("pv_worse_than_hint", "worse_than_hint covariate baseline prompt forecast skill",
     "Where an input that is itself a forecast beats the model, the model loses information on the way; a short path from it to the output keeps it.",
     "Negative skill against the forecast that is part of the input.",
     "Copying the input caps the score at its quality."),
    ("pv_unused_input", "unused_input covariate ignored sensitivity",
     "An input without effect on the output is either read and then suppressed, or was never connected; short training can look the same.",
     "The sensitivity probe marks inputs as unused.",
     "In an undertrained model all inputs look unused."),
    ("pv_overfitting", "overfitting regularization capacity generalization dropout",
     "With few stations or months, validation loss turns up early; less capacity, more regularization or fewer steps then help more than new modules.",
     "The evaluation loss rises while the training loss falls.",
     "The short proxy training often ends before overfitting starts, so its curves can miss it."),
    ("pv_regime_conflict", "regime_conflict regime clear cloudy tradeoff",
     "A change that helps clear hours and hurts ramps, or the reverse, shows that one set of weights is a compromise between two weather regimes.",
     "The gains of a trial have opposite signs by regime.",
     "Splitting the model by regime leaves less data for each part and needs a reliable signal of the regime."),
)


class ExperienceError(ValueError):
    """The library cannot be used; the message lists every problem."""


class ExperienceStore:
    """The priors and empiricals of one domain. For ``pv`` there are built-in priors; a file entry with the same id replaces one."""

    def __init__(self, directory: Union[str, Path, None] = None, domain: str = "pv") -> None:
        if not re.fullmatch(r"\w[\w-]*", domain):
            raise ExperienceError(f"the domain must be one word, got {domain!r}")
        if directory is not None and not Path(directory).is_dir():
            raise ExperienceError(f"no such directory: {directory}")
        self.domain = domain
        self._layers: Dict[str, Dict[str, Entry]] = {layer: {} for layer in LAYERS}
        if domain == "pv":
            for name, tags, lesson, applicability, limitations in _PV_PRIORS:
                self._layers["priors"][name] = {"id": name, "lesson": lesson, "applicability": applicability, "limitations": limitations,
                                                "tags": tags.split(), "source": "priors/pv"}
        problems: List[str] = []
        for layer in LAYERS if directory is not None else ():
            seen = set()
            for where, values in _read_entries(Path(directory or "", layer, domain), problems):
                try:
                    entry = {**_checked(values), "source": f"{layer}/{domain}"}
                    if entry["id"] in seen:
                        raise ValueError(f"the id {entry['id']!r} was used before")
                except ValueError as exc:
                    problems.append(f"{where}: {exc}")
                    continue
                seen.add(entry["id"])
                self._layers[layer][entry["id"]] = entry
        if problems:
            raise ExperienceError("\n".join(problems))

    def entries(self, scope: str = "all") -> List[Entry]:
        return [entry for layer in LAYERS if scope in ("all", layer) for entry in self._layers[layer].values()]


def _read_entries(directory: Path, problems: List[str]) -> Iterator[Tuple[str, Any]]:
    paths = sorted(path for path in directory.glob("*") if path.suffix in (".jsonl", ".md") and path.stem.lower() != "readme")
    for path in paths:
        try:
            text = path.read_text(encoding="utf-8-sig").replace("\r\n", "\n")
            if path.suffix == ".md":
                yield path.name, _markdown_entry(path, text)
                continue
        except (OSError, ValueError) as exc:
            problems.append(f"{path.name}: {exc}")
            continue
        for number, line in enumerate(text.splitlines(), 1):
            if line.strip():
                try:
                    yield f"{path.name}, line {number}", json.loads(line)
                except ValueError as exc:
                    problems.append(f"{path.name}, line {number}: {exc}")


def _markdown_entry(path: Path, text: str) -> Dict[str, Any]:
    import yaml  # only needed with such files

    match = _FRONT_MATTER.fullmatch(text)
    if match is None:
        raise ValueError("needs a front matter between two '---' lines at the top")
    try:
        fields = yaml.safe_load(match[1])
    except yaml.YAMLError as exc:
        raise ValueError(f"the front matter is not valid YAML: {' '.join(str(exc).split())}") from exc
    if not isinstance(fields, dict):
        raise ValueError("the front matter must be a mapping")
    return {"id": path.stem, **fields, "lesson": match[2]}


def _checked(values: Any) -> Entry:
    if not isinstance(values, Mapping):
        raise ValueError("an entry must be an object")
    if unknown := sorted(str(key) for key in set(values) - _FIELDS):
        raise ValueError(f"unknown fields: {', '.join(unknown)}; known: {', '.join(sorted(_FIELDS))}")
    texts = {name: " ".join(str(values.get(name) or "").split()) for name in ("id", "lesson", "applicability", "limitations")}
    if missing := [name for name in ("id", "lesson") if not texts[name]]:
        raise ValueError(f"has no {' and no '.join(missing)}")
    tags: Optional[Any] = values.get("tags") or []
    if not isinstance(tags, list) or not all(isinstance(tag, str) for tag in tags):
        raise ValueError("tags must be a list of words")
    return {**texts, "applicability": texts["applicability"] or "not stated", "limitations": texts["limitations"] or "not stated", "tags": list(tags)}
