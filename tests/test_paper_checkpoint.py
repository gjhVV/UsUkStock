"""Run real Git commands against a disposable local remote. No account or network access."""

import importlib.util
import json
import subprocess
from pathlib import Path

import pytest

from usuk_quant.execution.paper_ledger import ledger_lock, write_ledger
from usuk_quant.execution.kis_paper import KISExecutionPolicy, execute_paper_plan
from test_kis_paper import _FakeVTS, _mock_snapshot, OPEN

SPEC = importlib.util.spec_from_file_location("kis_runner", Path(__file__).parents[1] / "scripts/run_kis_paper.py")
runner = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(runner)


def test_checkpoint_survives_runner_loss_and_refuses_stale_push(tmp_path, monkeypatch):
    remote = tmp_path / "remote.git"
    local = tmp_path / "local"
    local.mkdir()
    monkeypatch.setattr(runner, "ROOT", local)
    monkeypatch.setenv("GIT_ALLOW_PROTOCOL", "file")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", "/dev/null")
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")

    def git(*args):
        return subprocess.check_output(["git", *args], cwd=local, text=True)

    git("init", "--bare", "-b", "main", str(remote))
    git("init", "-b", "main")
    git("config", "user.name", "test")
    git("config", "user.email", "test@example.invalid")
    git("remote", "add", "origin", str(remote))
    path = local / "data/kis_paper_ledger.json"
    write_ledger(path, {"cash_usd": 100000, "holdings": {}, "history": [], "executed_keys": []})
    snapshot = local / "snap.json"
    snapshot.write_text(json.dumps(_mock_snapshot()))
    git("add", "data", "snap.json")
    git("commit", "-m", "initial")
    git("push", "origin", "HEAD")
    stale = tmp_path / "stale"
    git("clone", str(remote), str(stale))
    policy = KISExecutionPolicy(dry_run=False)

    class Interrupted(_FakeVTS):
        def place_us_order(self, **order):
            committed = json.loads(git("--git-dir", str(remote), "show", "main:data/kis_paper_ledger.json"))
            assert committed["history"][0]["status"] == "PENDING_KIS_VTS"
            super().place_us_order(**order)
            raise KeyboardInterrupt

    first = Interrupted(100_000, {})
    with pytest.raises(KeyboardInterrupt):
        execute_paper_plan(snapshot, path, policy, first, OPEN, runner.checkpoint_order)
    assert len(first.sent) == 1

    # Two independently started runners. A stale checkout cannot send even one order.
    git("-C", str(stale), "config", "user.name", "test")
    git("-C", str(stale), "config", "user.email", "test@example.invalid")
    monkeypatch.setattr(runner, "ROOT", stale)
    second = _FakeVTS(100_000, {})
    with pytest.raises(subprocess.CalledProcessError):
        execute_paper_plan(stale / "snap.json", stale / "data/kis_paper_ledger.json",
                           policy, second, OPEN, runner.checkpoint_order)
    assert not second.sent
    fresh = tmp_path / "fresh"
    git("clone", str(remote), str(fresh))
    monkeypatch.setattr(runner, "ROOT", fresh)
    result = execute_paper_plan(fresh / "snap.json", fresh / "data/kis_paper_ledger.json",
                                policy, second, OPEN, runner.checkpoint_order)
    assert not second.sent
    assert result["orders"][0]["status"] == "SKIPPED_PENDING_ORDER"


def test_local_writer_lock_and_failed_replacement_preserve_prior_state(tmp_path):
    path = tmp_path / "ledger.json"
    write_ledger(path, {"value": 1000})
    original = path.read_bytes()
    with ledger_lock(path):
        with pytest.raises(OSError):
            with ledger_lock(path):
                pytest.fail("concurrent writer entered")
        with pytest.raises(ValueError):
            write_ledger(path, {"value": float("nan")})
    assert path.read_bytes() == original
    with ledger_lock(path):
        write_ledger(path, {"value": 2000})
    assert json.loads(path.read_text())["value"] == 2000
