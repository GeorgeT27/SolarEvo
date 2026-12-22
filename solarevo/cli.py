"""Command line of SolarEvo: ``solarevo run | batch | check-env | build-paper-kb | check-paper-kb | export-sft``.

Only parses arguments and prints; the work is in ``solarevo.episode`` and ``solarevo.check_env``.
Results go to stdout as one JSON object per line, progress and errors to stderr.

Exit codes: 0 success, 1 an episode or check failed, 2 wrong usage, 128 + n stopped by signal n.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import signal
import sys
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence

from solarevo.autoresearch.regions import Symptom
from solarevo.check_env import check_environment
from solarevo.episode import POLICIES, Components, ConfigError, EpisodeConfig, parse_gpus, run_batch, run_episode
from solarevo.paper_rag.cards import CardError, load_cards
from solarevo.paper_rag.hints import estimate_tokens
from solarevo.paper_rag.outcomes import OUTCOME_MODES, OUTCOMES_FILE, OutcomeLedger
from solarevo.paper_rag.queries import rule_queries
from solarevo.paper_rag.store import PaperKB, build_kb, is_paper_kb
from solarevo.runtime.sft_export import REASONING_MODES, add_hint_arguments, convert_trace_file
from solarevo.runtime.trace_logger import mask_secrets


class _Terminated(BaseException):
    """SIGTERM as an exception, so that traces are written and workspaces removed."""


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="solarevo", description="Auto-research episodes on photovoltaic forecasting models.")
    commands = parser.add_subparsers(dest="command", required=True)

    run = commands.add_parser("run", help="run one episode")
    run.add_argument("--config", help="episode settings, YAML or JSON; options below override it")
    _add_episode_options(run)

    batch = commands.add_parser("batch", help="run many episodes in parallel into one trace file")
    batch.add_argument("--manifest", required=True, help="YAML or JSON: a list of episodes, or {defaults: {...}, episodes: [...]}")
    batch.add_argument("--workers", type=int, default=1, help="episodes at the same time")
    batch.add_argument("--gpus", help="spread episodes over these devices, e.g. 0,1")
    _add_episode_options(batch)

    check = commands.add_parser("check-env", help="check this machine without training")
    check.add_argument("--config", help="episode settings to check, YAML or JSON")
    check.add_argument("--skip-llm", action="store_true", help="do not contact the LLM server")
    _add_episode_options(check)

    build = commands.add_parser("build-paper-kb", help="build or update an offline PaSa knowledge base from JSONL or Markdown papers")
    build.add_argument("sources", nargs="+", help=".jsonl files, .md files, or directories of them")
    build.add_argument("--out", required=True, help="the knowledge base directory, e.g. pv_paper_kb")
    build.add_argument("--embeddings", nargs=2, metavar=("MATRIX.npy", "IDS.json"), help="one vector per paper")
    build.add_argument("--symptom-embeddings", nargs=2, metavar=("MATRIX.npy", "IDS.json"),
                       help="one vector per symptom name, from the same embedding model")
    build.add_argument("--prune", action="store_true", help="remove papers that are in none of the sources")

    papers = commands.add_parser("check-paper-kb", help="check a directory of paper cards or a PaSa knowledge base and show what it covers")
    papers.add_argument("directory")

    export = commands.add_parser("export-sft", help="convert trace.jsonl to SFT samples")
    export.add_argument("trace")
    export.add_argument("output")
    export.add_argument("--reasoning-mode", choices=REASONING_MODES, default="think")
    add_hint_arguments(export)
    return parser


def _add_episode_options(parser: argparse.ArgumentParser) -> None:
    """Options named like the fields of EpisodeConfig. One that is not given leaves no trace in the namespace."""
    options = parser.add_argument_group("episode settings", argument_default=argparse.SUPPRESS)
    options.add_argument("--target-repo", help="NextGenPVForecast checkout (read-only)")
    options.add_argument("--base-model", help="directory under forecast_backbones/ (default: m6)")
    options.add_argument("--train-dir")
    options.add_argument("--valid-dir")
    options.add_argument("--station-id")
    options.add_argument("--split-group", help="label in the trace, e.g. held_in, dev, ood")
    options.add_argument("--model", help="model name sent to the LLM server")
    options.add_argument("--base-url", help="OpenAI-compatible server, e.g. http://localhost:8000/v1")
    options.add_argument("--api-key-env", help="variable that holds the API key (default: OPENAI_API_KEY)")
    options.add_argument("--reasoning-field", help="field that returns earlier reasoning: reasoning_content (DeepSeek), reasoning (vLLM), none")
    options.add_argument("--max-trials", type=int)
    options.add_argument("--policy", choices=list(POLICIES), help="dual_track (default), or base for the plain prompt")
    options.add_argument("--paper-kb", help="paper cards or an offline PaSa knowledge base (with papers.sqlite) to show to the model")
    options.add_argument("--paper-outcomes", choices=OUTCOME_MODES,
                         help="use (read) or also record (write) what shown papers gained; held_in episodes only (default: read)")
    options.add_argument("--enable-sensitivity-probe", action=argparse.BooleanOptionalAction, help="measure which inputs exp_0 uses")
    options.add_argument("--noise-seeds", type=int, help="seeds to measure the score noise with, once per baseline (default: 3)")
    options.add_argument("--significance-delta", type=float, help="fixed noise limit of delta_gain instead of a measured one")
    options.add_argument("--confirm-seeds", type=int, help="seeds that a new best result is confirmed with (default: 3; 1: no confirmation)")
    options.add_argument("--allow-hpo", action=argparse.BooleanOptionalAction, help="offer verify_and_run(mode='l2_hpo') (default: yes)")
    options.add_argument("--hpo-n-trials", type=int, help="trainings per hyperparameter search (default: 5)")
    length = options.add_mutually_exclusive_group()
    length.add_argument("--epochs", type=float, help="length of an L2 run")
    length.add_argument("--max-steps", type=int, help="length of an L2 run in optimizer steps")
    options.add_argument("--runs-root", help="workspaces, trace and cache go here (default: runs)")
    options.add_argument("--trace-out", help="default: <runs-root>/trace.jsonl")
    options.add_argument("--cache-dir", help="baseline cache (default: <runs-root>/baseline_cache)")
    options.add_argument("--keep-mutable", action=argparse.BooleanOptionalAction, help="keep the best experiment's model code")
    options.add_argument("--cuda-visible-devices")


def main(argv: Optional[Sequence[str]] = None, *, components: Components = Components()) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)s %(message)s", stream=sys.stderr)
    logging.getLogger("solarevo").setLevel(logging.INFO)
    command = {"run": _run, "batch": _batch, "check-env": _check_env, "build-paper-kb": _build_paper_kb, "check-paper-kb": _check_paper_kb,
               "export-sft": _export_sft}[args.command]
    try:
        with _sigterm_as_exception():
            return command(args, components)
    except ConfigError as exc:
        _error(str(exc))
        return 2
    except KeyboardInterrupt:
        _error("interrupted")
        return 128 + signal.SIGINT
    except _Terminated:
        _error("terminated")
        return 128 + signal.SIGTERM


# -- commands --------------------------------------------------------------------------------------


def _run(args: argparse.Namespace, components: Components) -> int:
    config = EpisodeConfig.from_mapping({**(_read_file(args.config) if args.config else {}), **_overrides(args)})
    config.validate()
    with _api_keys([config.api_key_env]) as keys:
        try:
            summary = run_episode(config, components, api_key=keys[config.api_key_env])
        except Exception as exc:
            _error(f"{type(exc).__name__}: {exc}", keys.values())
            return 1
    _print(summary)
    return 0


def _batch(args: argparse.Namespace, components: Components) -> int:
    configs = _read_manifest(args.manifest, _overrides(args))
    if args.workers < 1:
        raise ConfigError("--workers must be at least 1")
    gpus = parse_gpus(args.gpus) if args.gpus else []
    with _api_keys(config.api_key_env for config in configs) as keys:

        def report(result: Mapping[str, Any]) -> None:
            _print(result, keys.values())
            if "error" in result:
                _error(f"{result.get('episode_id', result['station_id'])}: {result['error']}", keys.values())

        totals = run_batch(configs, components, workers=args.workers, gpus=gpus, api_keys=keys, on_result=report)
    _print(totals)
    return 1 if totals["failed"] else 0


def _check_env(args: argparse.Namespace, components: Components) -> int:
    values = {**(_read_file(args.config) if args.config else {}), **_overrides(args)}
    config = EpisodeConfig.from_mapping(values, required=["target_repo"])
    with _api_keys([config.api_key_env], required=False) as keys:
        checks = check_environment(config, components, api_key=keys.get(config.api_key_env), skip_llm=args.skip_llm)
        for check in checks:
            print(mask_secrets(f"{check.status}  {check.name:<12} {check.detail}", keys.values()))
    failed = sum(check.status == "FAIL" for check in checks)
    print(f"{failed} check(s) failed" if failed else "ready")
    return 1 if failed else 0


def _build_paper_kb(args: argparse.Namespace, components: Components) -> int:
    try:
        report = build_kb(args.sources, args.out, prune=args.prune, embeddings=args.embeddings, symptom_embeddings=args.symptom_embeddings)
    except CardError as exc:
        raise ConfigError(str(exc)) from exc
    print(json.dumps({"out": args.out, **vars(report)}))
    return 0


def _check_paper_kb(args: argparse.Namespace, components: Components) -> int:
    if is_paper_kb(args.directory):
        return _check_pasa_kb(args.directory)
    try:
        cards = load_cards(args.directory)
    except CardError as exc:
        raise ConfigError(str(exc)) from exc
    for card in cards:
        symptoms = ", ".join(symptom.value for symptom in card.symptoms) or "(untagged: found by its words)"
        print(f"{card.card_id:<24} {estimate_tokens(card.body):>4} tokens  {symptoms}")
    missing = [symptom.value for symptom in Symptom if not any(symptom in card.symptoms for card in cards)]
    if missing:
        print(f"no card for: {', '.join(missing)}")
    return 0


def _check_pasa_kb(directory: str) -> int:
    try:
        kb = PaperKB(directory)
    except CardError as exc:
        raise ConfigError(str(exc)) from exc
    try:
        print("  ".join(f"{key} {value}" for key, value in kb.stats().items()))
        missing = []
        for symptom in Symptom:
            hits = kb.search([term for query in rule_queries(symptom) for term in query], 100)
            tagged = len(kb.tagged(symptom))
            print(f"{symptom.value:<18} {len(hits):>4} matching  {tagged:>3} tagged")
            if not hits:
                missing.append(symptom.value)
        if missing:
            print(f"no paper for: {', '.join(missing)}")
        ledger = OutcomeLedger(Path(directory, OUTCOMES_FILE))
        if records := ledger.summary():
            print(f"outcomes of {len(records)} papers; most helpful: " + ", ".join(f"{paper_id} x{weight:.2f}" for paper_id, _, weight in records[:5]))
    finally:
        kb.close()
    return 0


def _export_sft(args: argparse.Namespace, components: Components) -> int:
    trace, output = Path(args.trace), Path(args.output)
    if not trace.is_file():
        raise ConfigError(f"No such trace file: {trace}")
    if output.exists() and output.samefile(trace):
        raise ConfigError("The output would overwrite the trace")
    try:
        count = convert_trace_file(
            trace, output, reasoning_mode=args.reasoning_mode, strip_external_hints=args.strip_external_hints, hint_leaks=args.hint_leaks
        )
    except (OSError, ValueError, KeyError) as exc:
        _error(f"{type(exc).__name__}: {exc}")
        return 1
    print(f"Wrote {count} samples to {output}")
    return 0


# -- input and output ------------------------------------------------------------------------------


def _overrides(args: argparse.Namespace) -> Dict[str, Any]:
    given = {name: value for name, value in vars(args).items() if name in EpisodeConfig.__dataclass_fields__}
    if "epochs" in given:
        given["max_steps"] = None  # a step limit from the file would win over the epochs asked for here
    return given


def _read_file(name: str) -> Any:
    try:
        text = Path(name).read_text(encoding="utf-8")
        if name.endswith(".json"):
            return json.loads(text)
        import yaml

        return yaml.safe_load(text) or {}
    except ImportError:
        raise ConfigError(f"Reading {name} needs PyYAML; install it or use a .json file") from None
    except Exception as exc:  # yaml has its own exception family, and the module may be absent
        raise ConfigError(f"Cannot read {name}: {exc}") from exc


def _read_manifest(name: str, overrides: Mapping[str, Any]) -> List[EpisodeConfig]:
    """All episodes, checked: a typo in the last one must not surface after hours."""
    content = _read_file(name)
    manifest = {"episodes": content} if isinstance(content, list) else content
    if not isinstance(manifest, dict) or set(manifest) - {"defaults", "episodes"}:
        raise ConfigError(f"{name} must be a list of episodes or have the keys 'defaults' and 'episodes' only")
    episodes, defaults = manifest.get("episodes"), manifest.get("defaults") or {}
    if not isinstance(episodes, list) or not episodes:
        raise ConfigError(f"{name} has no episodes")
    configs = []
    for number, episode in enumerate(episodes, 1):
        try:
            config = EpisodeConfig.from_mapping({**defaults, **(episode or {}), **overrides})
            config.validate()
        except (ConfigError, TypeError) as exc:
            raise ConfigError(f"{name}, episode {number}: {exc}") from exc
        configs.append(config)
    ids = [config.episode_id for config in configs if config.episode_id]
    if len(ids) != len(set(ids)):
        raise ConfigError(f"{name} uses an episode_id twice")
    return configs


@contextmanager
def _api_keys(names: Iterable[str], required: bool = True) -> Iterator[Dict[str, str]]:
    """Take the keys out of the environment for the duration of a command.

    L1 and L2 run code written by the model in child processes, which inherit the environment, and the
    output of that code ends up in the trace. OPENAI_API_KEY goes too, even if another variable is used.
    """
    names = set(names)
    missing = sorted(name for name in names if not os.environ.get(name))
    if missing and required:
        raise ConfigError(f"Environment variable {', '.join(missing)} is not set (a local server accepts any value)")
    taken = {name: os.environ.pop(name) for name in names | {"OPENAI_API_KEY"} if name in os.environ}
    try:
        yield {name: value for name, value in taken.items() if name in names}
    finally:
        os.environ.update(taken)


@contextmanager
def _sigterm_as_exception() -> Iterator[None]:
    if threading.current_thread() is not threading.main_thread():
        yield
        return

    def terminate(number: int, frame: Any) -> None:
        raise _Terminated

    previous = signal.signal(signal.SIGTERM, terminate)
    try:
        yield
    finally:
        signal.signal(signal.SIGTERM, previous)


def _print(value: Mapping[str, Any], secrets: Iterable[str] = ()) -> None:
    print(mask_secrets(json.dumps(value, ensure_ascii=False), secrets), flush=True)


def _error(message: str, secrets: Iterable[str] = ()) -> None:
    print(mask_secrets(f"error: {message}", secrets), file=sys.stderr, flush=True)


if __name__ == "__main__":
    sys.exit(main())
