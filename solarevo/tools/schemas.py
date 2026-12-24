"""OpenAI Chat Completions function-calling schemas for the 5 controlled atomic tools.

Every schema sets `additionalProperties: false` to prevent null-key bloat.
"""

from __future__ import annotations

from typing import Any, Dict, List

from .protocol import DIAGNOSIS_SECTIONS, Region

MAX_HPO_DIMENSIONS = 3

OPENAI_TOOL_SCHEMAS: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "get_diagnosis",
            "description": (
                "Read the compact structured physical/statistical diagnosis JSON produced by "
                "ts-diagnose for a given experiment (e.g., exp_0 baseline or a completed exp_k). "
                "The default section 'summary' covers 4-board scores, clear-sky vs cloudy-ramp errors, time of day, "
                "horizon decay, error tail and residual dynamics. Errors are % of capacity; positive bias means "
                "over-forecast; positive ramp_lag_steps means the forecast is late. Drill down with 'section'."
            ),
            "parameters": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "exp_id": {
                        "type": "string",
                        "description": "Experiment identifier, e.g. 'exp_0' or 'exp_1'.",
                    },
                    "section": {
                        "type": "string",
                        "enum": list(DIAGNOSIS_SECTIONS),
                        "description": (
                            "Optional, default 'summary'. 'hourly': error by hour of day; 'stations': worst and best "
                            "stations; 'worst_cases': truth vs forecast around the worst ramps; 'compare': changes "
                            "against the parent experiment and exp_0."
                        ),
                    },
                },
                "required": ["exp_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_code",
            "description": (
                "Read a bounded line range (at most 120 lines per call) from an allowlisted source "
                "or config file: the model files listed in the user message, or interfaces/ and docs/."
            ),
            "parameters": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Path relative to the workspace, exactly as listed under 'Model directory' in the user message.",
                    },
                    "start_line": {
                        "type": "integer",
                        "minimum": 1,
                        "description": "1-based inclusive start line number.",
                    },
                    "end_line": {
                        "type": "integer",
                        "minimum": 1,
                        "description": "1-based inclusive end line number (end_line - start_line < 120).",
                    },
                },
                "required": ["path", "start_line", "end_line"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "apply_patch",
            "description": (
                "Apply a targeted hyperparameter or model-module edit inside the model directory "
                "given in the user message, the only writable one. Frozen pipelines/ and eval_shell/ are strictly read-only. "
                "Requires an explicit action_type and mechanism-grounded hypothesis."
            ),
            "parameters": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "file_path": {
                        "type": "string",
                        "description": "Full path of a file listed under 'Model directory' in the user message, or of a new file in that directory.",
                    },
                    "mode": {
                        "type": "string",
                        "enum": ["replace_block", "write_file"],
                        "description": "'replace_block' replaces an exact snippet; 'write_file' creates or overwrites a file.",
                    },
                    "action_type": {
                        "type": "string",
                        "enum": ["Follow-up", "Composition"],
                        "description": "'Follow-up' for hyperparameter/local tuning; 'Composition' for module/MoE architecture changes.",
                    },
                    "hypothesis": {
                        "type": "string",
                        "minLength": 10,
                        "description": "Concise mechanism hypothesis linking ts-diagnose evidence to this edit.",
                    },
                    "target_block": {
                        "type": "string",
                        "description": "Exact existing text block to replace (required when mode='replace_block').",
                    },
                    "replacement": {
                        "type": "string",
                        "description": "Replacement text block (or full file contents when mode='write_file').",
                    },
                    "target_region": {
                        "type": "string",
                        "enum": [region.value for region in Region],
                        "description": "Optional: the part of the model this edit targets. Inferred from the edit if omitted.",
                    },
                },
                "required": ["file_path", "mode", "action_type", "hypothesis", "replacement"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "verify_and_run",
            "description": (
                "Verify and execute the current experiment inside the isolated sandbox. "
                "mode='l1' runs fast (1-2s) AST + M6 contract forward/backward shape & NaN checks; "
                "mode='l2' runs short-epoch proxy training (requires L1 pass first) and returns ODS/Nanwang 4-board scores; "
                "mode='l2_hpo' tunes up to 3 hyperparameters of the current, already scored experiment with a few "
                "proxy trainings and adds the best setting as a new experiment; once per version, for one trial; "
                "mode='l3' runs full evaluation (disabled during fast RL rollout)."
            ),
            "parameters": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "mode": {
                        "type": "string",
                        "enum": ["l1", "l2", "l2_hpo", "l3"],
                        "description": "Verification fidelity level.",
                    },
                    "exp_id": {
                        "type": "string",
                        "description": "Optional experiment ID to verify; defaults to current active experiment.",
                    },
                    "hpo_space": {
                        "type": "object",
                        "minProperties": 1,
                        "maxProperties": MAX_HPO_DIMENSIONS,
                        "description": (
                            "Only for mode='l2_hpo': hyperparameter -> list of choices, or range {low, high, type, log}. "
                            "Names: train.lr, train.weight_decay, train.grad_clip, train.pct_start, or model.<name> for "
                            "a value the model code reads from the 'model' section of its config."
                        ),
                        "additionalProperties": {
                            "anyOf": [
                                {"type": "array", "minItems": 2, "maxItems": 8},
                                {
                                    "type": "object",
                                    "additionalProperties": False,
                                    "properties": {
                                        "low": {"type": "number"},
                                        "high": {"type": "number"},
                                        "type": {"type": "string", "enum": ["float", "int"]},
                                        "log": {"type": "boolean"},
                                    },
                                    "required": ["low", "high"],
                                },
                            ]
                        },
                    },
                },
                "required": ["mode"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "rollback_or_finish",
            "description": (
                "Either roll back the mutable workspace to a better historical experiment node "
                "(mode='rollback') to branch anew, or finalize the episode and submit the best "
                "experiment patch with a concise summary (mode='finish')."
            ),
            "parameters": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "mode": {
                        "type": "string",
                        "enum": ["rollback", "finish"],
                        "description": "Whether to rollback to a prior snapshot or finish the episode.",
                    },
                    "target_exp_id": {
                        "type": "string",
                        "description": "Experiment ID to restore (rollback) or submit as best (finish).",
                    },
                    "summary": {
                        "type": "string",
                        "minLength": 5,
                        "description": "Brief reason for rollback or final attribution summary.",
                    },
                },
                "required": ["mode", "target_exp_id", "summary"],
            },
        },
    },
]
