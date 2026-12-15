import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_checkpoints_sorted_by_step_and_best_found(tmp_path):
    spec = importlib.util.spec_from_file_location("kaggle_io", ROOT / "training" / "kaggle" / "kaggle_io.py")
    kio = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(kio)
    kio.INPUT = tmp_path / "input"
    for step in (100, 50, 250):  # mount layout varies, so nest it like Kaggle might
        d = kio.INPUT / "notebooks/user/pocket-reasoner-run-a/outputs/run_a" / f"checkpoint-{step}"
        d.mkdir(parents=True)
        (d / "adapter_config.json").write_text("{}")
    code = tmp_path / "code"
    (code / "results/runs/pr-0.6b-runA").mkdir(parents=True)
    (code / "results/runs/pr-0.6b-runA/best_checkpoint.txt").write_text("checkpoint-100\nval accuracy 0.5\n")

    assert [c.name for c in kio.checkpoints("run_a")] == ["checkpoint-50", "checkpoint-100", "checkpoint-250"]
    assert kio.best_checkpoint(str(code), "run_a").name == "checkpoint-100"
