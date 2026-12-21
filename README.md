# SolarEvo

Lightweight, white-box Auto-Research harness (`tsa_lite`) for photovoltaic forecasting model self-iteration on top of `NextGenPVForecast` (frozen data/eval + mutable `forecast_backbones` / MoE), designed for lightweight `Qwen3-8B` migration to CSG (Southern Power Grid) production environments.

## Documentation for Collaborating Agents
- [00_PROJECT_OVERVIEW.md](doc/00_PROJECT_OVERVIEW.md) — Project background, system boundaries (`NextGenPVForecast` / `claude_tsa` / `ts-diagnose`), and 4-phase roadmap.
- [01_PHASE1_DESIGN_SPEC.md](doc/01_PHASE1_DESIGN_SPEC.md) — Detailed Phase 1 engineering spec (completed 5 atomic tools + upcoming L1/L2 verifiers, `pv_diagnose`, State-Folding `runner`, and `trace.jsonl` schema).
- [02_PHASE2_TO_4_ROADMAP.md](doc/02_PHASE2_TO_4_ROADMAP.md) — Phase 2 (`PV-AutoRes-Bench`), Phase 3 (SGPO + Experience Stripping), and Phase 4 (`Qwen3-8B` SFT/DPO + Fold/ReSum-GRPO).

## Quick Verification
```bash
python3 -m unittest discover -s tests -v
```
