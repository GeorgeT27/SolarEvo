"""The templates in configs/ must stay loadable; only their placeholder paths may need changing."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import yaml

from solarevo.cli import _read_file, _read_manifest
from solarevo.episode import EpisodeConfig

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
EPISODES = ("episode_smoke_weak.yaml", "episode_m6_deepseek.yaml")


class TestConfigTemplates(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        for name in ("pipelines", "interfaces", "docs", "eval_shell", "train_shell", "forecast_backbones/m6"):
            (root / "repo" / name).mkdir(parents=True)
        (root / "data").mkdir()
        self.paths = {"target_repo": str(root / "repo"), "train_dir": str(root / "data"), "valid_dir": str(root / "data")}

    def test_every_template_is_covered(self) -> None:
        self.assertEqual({path.name for path in CONFIGS.glob("*.yaml")}, {*EPISODES, "batch_example.yaml", "calibrate_m6_example.yaml"})  # the last: test_l2_calibration.py

    def test_episode_templates(self) -> None:
        for name in EPISODES:
            with self.subTest(name):
                values = _read_file(str(CONFIGS / name))
                self.assertTrue(EpisodeConfig.from_mapping(values).keep_mutable)
                # With real paths, every remaining check of `solarevo run` passes too.
                EpisodeConfig.from_mapping({**values, **self.paths}).validate()

    def test_smoke_budget(self) -> None:
        config = EpisodeConfig.from_mapping(_read_file(str(CONFIGS / EPISODES[0])))
        self.assertEqual((config.max_trials, config.max_steps, config.noise_seeds), (2, 20, 1))
        self.assertEqual((config.confirm_seeds, config.hpo_n_trials), (1, 2))
        self.assertIsNone(config.reasoning_field)
        self.assertTrue(config.enable_sensitivity_probe)
        # The pipeline rejects a warmup that is not shorter than the training.
        self.assertLess(config.l2_overrides["train"]["warmup_steps"], config.max_steps)

    def test_confirmation_uses_the_seeds_of_the_baseline(self) -> None:
        config = EpisodeConfig.from_mapping(_read_file(str(CONFIGS / EPISODES[1])))
        self.assertEqual(config.confirm_seeds, config.noise_seeds)
        self.assertTrue(config.allow_hpo)

    def test_batch_template(self) -> None:
        name = str(CONFIGS / "batch_example.yaml")
        manifest = _read_file(name)
        for episode in manifest["episodes"]:
            EpisodeConfig.from_mapping({**manifest["defaults"], **episode})
        configs = _read_manifest(name, self.paths)
        self.assertEqual([config.episode_id for config in configs], ["ep_station_01", "ep_station_02"])

    def test_no_api_key(self) -> None:
        def keys(value: object) -> set:
            if isinstance(value, dict):
                return set(value).union(*map(keys, value.values()))
            return set().union(*map(keys, value)) if isinstance(value, list) else set()

        for path in CONFIGS.glob("*.yaml"):
            text = path.read_text(encoding="utf-8")
            self.assertNotIn("api_key", keys(yaml.safe_load(text)), path.name)
            self.assertNotRegex(text, r"\bsk-\w+", path.name)


if __name__ == "__main__":
    unittest.main()
