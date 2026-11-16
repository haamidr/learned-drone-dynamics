"""Model folder swaps (src.model_store) and the API's guard on never-varied wind inputs."""
import json
import shutil

import pytest
import torch
from fastapi.testclient import TestClient

from src import api
from src.model import build_model
from src.model_store import open_model_dir, staging_dir, swap_in
from tests.test_api import CFG, write_model


def read_name(d):
    return json.loads((d / "meta.json").read_text())["run_name"]


def test_swap_in_replaces_and_cleans_up(tmp_path):
    out = tmp_path / "m"
    write_model(out, CFG, run_name="old")
    tmp = staging_dir(out)
    write_model(tmp, CFG, run_name="new")
    swap_in(tmp, out)
    assert read_name(out) == "new"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["m"]


def test_swap_in_into_empty_place(tmp_path):
    tmp = staging_dir(tmp_path / "m")
    write_model(tmp, CFG, run_name="first")
    swap_in(tmp, tmp_path / "m")
    assert read_name(tmp_path / "m") == "first"


def test_crash_between_renames_still_serves_a_model(tmp_path, monkeypatch):
    """Promoter died after moving the old model aside: the API starts on <dir>.old."""
    write_model(tmp_path / "m.old", CFG, run_name="old")
    assert open_model_dir(tmp_path / "m", read_name, attempts=1) == "old"
    monkeypatch.setenv("MODEL_DIR", str(tmp_path / "m"))
    with TestClient(api.app) as c:
        assert c.get("/health").json()["model"]["run_name"] == "old"
    # the next promotion finishes the job
    tmp = staging_dir(tmp_path / "m")
    write_model(tmp, CFG, run_name="new")
    swap_in(tmp, tmp_path / "m")
    assert read_name(tmp_path / "m") == "new" and not (tmp_path / "m.old").exists()


def test_leftover_old_folder_is_replaced(tmp_path):
    write_model(tmp_path / "m", CFG, run_name="current")
    write_model(tmp_path / "m.old", CFG, run_name="stale")
    tmp = staging_dir(tmp_path / "m")
    write_model(tmp, CFG, run_name="new")
    swap_in(tmp, tmp_path / "m")
    assert read_name(tmp_path / "m") == "new" and not (tmp_path / "m.old").exists()


def test_incomplete_folder_is_not_read(tmp_path):
    write_model(tmp_path / "m", CFG)
    (tmp_path / "m" / "model.pt").unlink()
    with pytest.raises(FileNotFoundError):
        open_model_dir(tmp_path / "m", read_name, attempts=2, wait=0.01)


def test_reload_keeps_old_model_when_folder_is_gone(tmp_path, monkeypatch):
    write_model(tmp_path / "m", CFG, run_name="served")
    monkeypatch.setenv("MODEL_DIR", str(tmp_path / "m"))
    with TestClient(api.app) as c:
        shutil.rmtree(tmp_path / "m")
        monkeypatch.setattr(api, "open_model_dir",
                            lambda p, load: open_model_dir(p, load, attempts=2, wait=0.01))
        assert c.post("/reload").status_code == 500
        assert c.get("/health").json()["model"]["run_name"] == "served"


def test_wind_component_never_varied_in_training_is_rejected(tmp_path, monkeypatch):
    """Training data with wz always 0 clamps its normalizer std to 1e-6; wz = 0.01 used to
    change the predicted rotation by ~2 rad/s. Such requests now get HTTP 422."""
    cfg = {**CFG, "use_wind_input": True}
    torch.manual_seed(0)
    model = build_model(cfg)
    n = 200
    X, U = torch.randn(n, 6), 2.4 + 0.1 * torch.randn(n, 2)
    W = torch.stack([torch.rand(n) - 0.5, torch.zeros(n)], 1)  # wx varies, wz never does
    model.fit_normalizers(X, U, X + 0.01 * torch.randn(n, 6), W)
    d = tmp_path / "w"
    d.mkdir()
    torch.save(model.state_dict(), d / "model.pt")
    (d / "config.json").write_text(json.dumps(cfg))
    monkeypatch.setenv("MODEL_DIR", str(d))
    with TestClient(api.app) as c:
        body = {"state": [0.0, 5.0, 0.0, 0.0, 0.0, 0.0], "thrusts": [2.4, 2.4]}
        assert c.post("/predict", json={**body, "wind": [0.3, 0.0]}).status_code == 200
        r = c.post("/predict", json={**body, "wind": [0.3, 0.01]})
        assert r.status_code == 422 and "wind[1]" in r.json()["detail"]
