import importlib.util
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).parents[1]
CONFIGS = sorted((ROOT / "training" / "configs").glob("*.yaml"))


def _train_module():
    spec = importlib.util.spec_from_file_location("grpo_train", ROOT / "training" / "grpo_train.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: p.stem)
def test_config_is_valid(path):
    cfg = yaml.safe_load(path.read_text())
    _train_module().check_config(cfg)
    g = cfg["grpo"]
    assert g["loss_type"] == "dr_grpo" and g["scale_rewards"] == "none"  # docs/06 for every run


def test_check_config_rejects_bad_batch():
    cfg = yaml.safe_load(CONFIGS[0].read_text())
    cfg["grpo"]["num_generations"] = 3
    with pytest.raises(ValueError, match="divisible"):
        _train_module().check_config(cfg)
