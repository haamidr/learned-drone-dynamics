"""The DVC pipeline (dvc.yaml) stays consistent with the code it runs."""
import json
import shlex
from pathlib import Path

import yaml

from src.experiments import DATASETS
from src.score import score

ROOT = Path(__file__).resolve().parents[1]
STAGES = yaml.safe_load((ROOT / "dvc.yaml").read_text())["stages"]


def test_data_stage_is_the_experiments_dataset():
    """Same arguments as src.experiments' mass_wind_noisy, so both make the same file."""
    path, args = DATASETS["mass_wind_noisy"]
    cmd = shlex.split(STAGES["data"]["cmd"])
    assert cmd[:3] == ["python", "-m", "src.generate_data"]
    assert cmd[3:] == args + ["--out", path]
    assert STAGES["data"]["outs"] == [path] and path in STAGES["train"]["deps"]


def test_stages_chain_and_files_exist():
    train_cmd = " ".join(STAGES["train"]["cmd"])
    model = STAGES["train"]["outs"][0]
    assert f"--out {model}" in train_cmd and model in STAGES["evaluate"]["deps"]
    assert model in STAGES["evaluate"]["cmd"]
    produced = {o for s in STAGES.values() for o in s.get("outs", [])}
    for stage in STAGES.values():
        for dep in stage["deps"]:
            assert dep in produced or (ROOT / dep).exists(), dep
        for p in stage.get("params", []):
            for f in (p if isinstance(p, dict) else {p: None}):
                assert (ROOT / f).exists() and f in train_cmd, f


def test_score_writes_metrics_per_condition_and_horizon(tmp_path):
    """On the physics prior (no training needed): every condition and horizon, in cm."""
    import torch

    from src.model import build_model
    cfg = {"model_type": "physics"}
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    torch.save(build_model(cfg).state_dict(), tmp_path / "model.pt")
    errs = score(tmp_path)["position_error_cm"]
    assert set(errs) >= {"0 N", "1 N", "1.5 N"} and all(set(v) == {"1s", "2.5s"} for v in errs.values())
    assert errs["1 N"]["1s"] > errs["0 N"]["1s"] > 0  # the prior knows no wind
