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
                "Read the diagnosis of an experiment. Errors are % of capacity; positive bias: over-forecast, "
                "positive ramp_lag_steps: late."
            ),
            "parameters": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "exp_id": {
                        "type": "string",
                    },
                    "section": {
                        "type": "string",
                        "enum": list(DIAGNOSIS_SECTIONS),
                        "description": "Default 'summary'. 'worst_cases': worst ramps; 'compare': against parent and exp_0.",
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
            "description": "Read up to 120 lines (1-based, inclusive) of a model file, interfaces/ or docs/.",
            "parameters": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "As listed under 'Model directory'.",
                    },
                    "start_line": {
                        "type": "integer",
                        "minimum": 1,
                    },
                    "end_line": {
                        "type": "integer",
                        "minimum": 1,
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
            "description": "Edit a file in the model directory (nothing else is writable) as a new experiment.",
            "parameters": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "file_path": {
                        "type": "string",
                        "description": "As listed under 'Model directory', or a new file there.",
                    },
                    "mode": {
                        "type": "string",
                        "enum": ["replace_block", "write_file"],
                    },
                    "action_type": {
                        "type": "string",
                        "enum": ["Follow-up", "Composition"],
                        "description": "'Follow-up': tuning; 'Composition': module change.",
                    },
                    "hypothesis": {
                        "type": "string",
                        "minLength": 10,
                        "description": "Mechanism linking the diagnosis to this edit.",
                    },
                    "target_block": {
                        "type": "string",
                        "description": "For 'replace_block': exact text, unique in the file.",
                    },
                    "replacement": {
                        "type": "string",
                        "description": "New text; for 'write_file' the full file.",
                    },
                    "target_region": {
                        "type": "string",
                        "enum": [region.value for region in Region],
                        "description": "Inferred if omitted.",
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
                "Verify the current experiment. 'l1': fast syntax, shape and NaN check; 'l2': short training for the 4-board "
                "scores, needs L1; 'l2_hpo': tune up to 3 hyperparameters of a scored version, once, for one trial, and add the "
                "best as a new experiment; 'l3': full evaluation, usually disabled."
            ),
            "parameters": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "mode": {
                        "type": "string",
                        "enum": ["l1", "l2", "l2_hpo", "l3"],
                    },
                    "exp_id": {
                        "type": "string",
                    },
                    "hpo_space": {
                        "type": "object",
                        "minProperties": 1,
                        "maxProperties": MAX_HPO_DIMENSIONS,
                        "description": (
                            "For 'l2_hpo': name -> choices or range, e.g. {\"train.lr\":[1e-4,3e-4,1e-3]}. Names: train.lr, train.weight_decay, "
                            "train.grad_clip, train.pct_start, or model.<name> for a value read from the config's 'model' section."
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
            "description": "'rollback': restore an experiment to branch from it; 'finish': end the episode and submit it.",
            "parameters": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "mode": {
                        "type": "string",
                        "enum": ["rollback", "finish"],
                    },
                    "target_exp_id": {
                        "type": "string",
                    },
                    "summary": {
                        "type": "string",
                        "minLength": 5,
                    },
                },
                "required": ["mode", "target_exp_id", "summary"],
            },
        },
    },
]
