"""Tools that look at finished experiments: their diagnosis, training log, architecture and code changes."""

from __future__ import annotations

from typing import Any, Dict

from .common import fail
from .context import ToolContext
from .protocol import DIAGNOSIS_SECTIONS, ToolResponse, diagnosis_sections


def get_diagnosis(ctx: ToolContext, *, exp_id: str, section: str = "summary") -> ToolResponse:
    """Tool 1: Read one section of the compact mechanism diagnosis of an experiment."""
    if not isinstance(exp_id, str) or not exp_id.strip():
        return fail(ctx, "INVALID_ARG", "exp_id must be a non-empty string.")
    exp_id = exp_id.strip()
    if exp_id not in ctx.diagnoses:
        return fail(
            ctx,
            "DIAGNOSIS_NOT_FOUND",
            f"No diagnosis report found for '{exp_id}'. Available: {sorted(ctx.diagnoses.keys())}",
        )
    diagnosis = ctx.diagnoses[exp_id]
    sections = diagnosis_sections(diagnosis)
    available = list(sections)
    if not isinstance(section, str) or section not in sections:
        known = isinstance(section, str) and section in DIAGNOSIS_SECTIONS
        problem = f"Section '{section}' was not generated for '{exp_id}'" if known else f"Unknown section {section!r}"
        return fail(
            ctx,
            "SECTION_NOT_AVAILABLE" if known else "INVALID_SECTION",
            f"{problem}. Available: {available}",
            extra={"available_sections": available},
        )
    result: Dict[str, Any] = {"exp_id": exp_id, "diagnosis": sections[section]}
    if sections is diagnosis:  # a two-layer diagnosis; a flat one keeps its original response
        result = {"exp_id": exp_id, "section": section, "diagnosis": sections[section]}
        if section == "summary":
            result["other_sections"] = [name for name in available if name != "summary"]
    return ToolResponse(ok=True, result=result, trajectory_budget=ctx.budget())
