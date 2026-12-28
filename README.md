# SolarEvo

Lightweight, white-box Auto-Research harness (`tsa_lite`) for photovoltaic forecasting model self-iteration on top of `NextGenPVForecast` (frozen data/eval + mutable `forecast_backbones` / MoE), designed for lightweight `Qwen3-8B` migration to CSG (Southern Power Grid) production environments.

## Documentation for Collaborating Agents
- [00_PROJECT_OVERVIEW.md](doc/00_PROJECT_OVERVIEW.md) — Project background, system boundaries (`NextGenPVForecast` / `claude_tsa` / `ts-diagnose`), and 4-phase roadmap.
- [01_PHASE1_DESIGN_SPEC.md](doc/01_PHASE1_DESIGN_SPEC.md) — Detailed Phase 1 engineering spec (completed 5 atomic tools + upcoming L1/L2 verifiers, `pv_diagnose`, State-Folding `runner`, and `trace.jsonl` schema).
- [03_AUTORESEARCH_POLICY_SPEC.md](doc/03_AUTORESEARCH_POLICY_SPEC.md) — Error attribution, region ledger, dual-track policy, paper cards and experience stripping.
- [02_PHASE2_TO_4_ROADMAP.md](doc/02_PHASE2_TO_4_ROADMAP.md) — Phase 2 (`PV-AutoRes-Bench`), Phase 3 (SGPO + Experience Stripping), and Phase 4 (`Qwen3-8B` SFT/DPO + Fold/ReSum-GRPO).
- [05_L2_CALIBRATION_L3_FILTER_DESIGN.md](doc/05_L2_CALIBRATION_L3_FILTER_DESIGN.md) — Offline L2 budget calibration per model (`calibrate-l2`) and L3 review of traces before SFT export (`verify-l3`).
- [07_TREE_SEARCH_AND_CONTEXT_COMPRESSION_SPEC.md](doc/07_TREE_SEARCH_AND_CONTEXT_COMPRESSION_SPEC.md) — AST code outline / schema compression, `SolarEvoEnv.fork`, concurrent tree rollout (`run-tree`), same-parent DPO export (`export-dpo`), and Tree-GRPO/GiGPO dual-level advantage kernel.

## Usage
```bash
pip install -e .            # offline: add --no-build-isolation --no-deps
export OPENAI_API_KEY=...   # only ever read from the environment

solarevo check-env --target-repo ../NextGenPVForecast --skip-llm
solarevo run --config episode.yaml --max-trials 3
solarevo batch --manifest tasks.yaml --workers 4 --gpus 0,1
solarevo export-sft runs/trace.jsonl sft.jsonl   # leaves out idle trajectories; --no-drop-idle keeps them

# optional: paper cards for the data-collecting model, and a comparison without the policy
solarevo check-paper-kb cards/
solarevo run --config episode.yaml --paper-kb cards/ --enable-sensitivity-probe
solarevo run --config episode.yaml --policy base

# offline, one model at a time: choose the L2 budget before collecting traces, review the traces with L3 afterwards
solarevo calibrate-l2 --config configs/calibrate_m6_example.yaml --workers 2 --gpus 0,1
solarevo verify-l3 --trace runs/trace.jsonl --base-model m6 --target-repo ../NextGenPVForecast --artifacts-root runs \
  --manifest tasks.yaml --l3-epochs 30 --l3-timeout-s 14400 --out runs/l3_verdicts.jsonl
solarevo export-sft runs/trace.jsonl sft.jsonl --l3-verdicts runs/l3_verdicts.jsonl
```
```yaml
# tasks.yaml; an episode.yaml has the same keys at the top level (all of them: EpisodeConfig in solarevo/episode.py)
defaults:
  target_repo: ../NextGenPVForecast
  model: deepseek-reasoner
  base_url: https://api.deepseek.com/v1
  max_steps: 200
episodes:
  - {station_id: A, train_dir: data/A/train, valid_dir: data/A/valid}
  - {station_id: A, train_dir: data/A/train, valid_dir: data/A/valid, seed: 1}
```

## Quick Verification
```bash
python3 -m unittest discover -s tests -v
```
