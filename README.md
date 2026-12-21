# SolarEvo

Lightweight, white-box Auto-Research harness (`tsa_lite`) for photovoltaic forecasting model self-iteration on top of `NextGenPVForecast` (frozen data/eval + mutable `forecast_backbones` / MoE).

## Current Stage
- **Phase 1 (Step 1)**: Controlled 5 atomic tools (`solarevo/tools/`) with strict whitelist boundary, structured OpenAI function-calling schemas, deterministic error taxonomy, and snapshot/rollback support.
