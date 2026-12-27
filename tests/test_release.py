"""Release consistency: reproduce.py recipes, receipts scoring, the Nano model."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest

from chronicle import hub
from marathon import report

ROOT = Path(__file__).resolve().parents[1]


def _recipes():
    tree = ast.parse((ROOT / "reproduce.py").read_text())
    for node in tree.body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "RECIPES":
            return ast.literal_eval(node.value)
    raise AssertionError("RECIPES not found")


def test_reproduce_recipes_match_the_test_manifest():
    manifest = json.loads((ROOT / "reports/marathon-v1/test-run-manifest.json").read_text())
    recipes = _recipes()
    for job in manifest["jobs"]:
        args = job["args"]
        stream = args[args.index("--lr") : args.index("--expect-parent")]
        mine = recipes[(job["track"], job["baseline"])]
        assert float(mine[1]) == float(stream[1]) and mine[2:] == stream[2:], job["name"]
        assert manifest["parents"][f"{job['track']}-s{job['seed']}"] == hub.PARENTS[(job["track"], job["seed"])]


def test_report_scores_halves_and_compares(tmp_path, capsys):
    def receipt(shift):
        periods = [dict(id=f"d{i}", half="dev", bpb=1.6) for i in range(5)]
        periods += [dict(id=f"t{i}", half="test", bpb=1.5 + shift + 0.001 * (i % 3)) for i in range(40)]
        return dict(track="weekly", periods=periods)

    a, b = tmp_path / "a.json", tmp_path / "b.json"
    a.write_text(json.dumps(receipt(-0.01)))
    b.write_text(json.dumps(receipt(0.0)))
    report.main([str(a), str(b)])
    out = capsys.readouterr().out
    assert "test 1.4910 (40 periods)" in out and "test delta -0.0100" in out and out.rstrip().endswith("win")


def test_fetch_rejects_a_wrong_checksum(tmp_path, monkeypatch):
    src = tmp_path / "src.bin"
    src.write_bytes(b"chronicle")
    with pytest.raises(RuntimeError):
        hub._fetch(src.as_uri(), tmp_path / "out.bin", "0" * 64)
    assert not (tmp_path / "out.bin").exists()
    good = hub._fetch(src.as_uri(), tmp_path / "out.bin", hub.sha256(src))
    assert good.read_bytes() == b"chronicle"


def test_nano_model_forward_and_one_muon_step():
    torch = pytest.importorskip("torch")
    from marathon.model import GPT, GPTConfig, build_optimizers

    torch.manual_seed(0)
    cfg = GPTConfig.from_preset("tiny", vocab_size=4096, block_size=64, arch_v2=True)
    model = GPT(cfg)
    x = torch.randint(0, 4096, (2, 64))
    out = model(x, x)
    loss = out[1] if isinstance(out, tuple) else out
    assert loss.ndim == 0 and torch.isfinite(loss)
    opts = build_optimizers(model, "muon", 1e-3, muon_wd=0.02)
    assert len(opts) == 2 and opts[0].param_groups[0]["lr"] == pytest.approx(1e-2)
    loss.backward()
    for o in opts:
        o.step()
