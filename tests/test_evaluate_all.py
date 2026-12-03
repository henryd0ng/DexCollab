"""Fresh evaluation publishing must preserve old receipts and interrupted work."""

import json
import runpy
from pathlib import Path


def test_fresh_staging_reuses_progress_and_preserves_previous_bytes(tmp_path, monkeypatch):
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    monkeypatch.syspath_prepend(str(scripts))
    module = runpy.run_path(str(scripts / "evaluate_all.py"))
    select, publish = module["select_output"], module["publish_pass"]
    path = tmp_path / "evaluation.json"
    seed = module["FIRST_SEED"]
    assert select(path, True) == (path, seed)
    doc = {"protocol": {"first_seed": seed, "episodes": 100}, "complete": False}
    path.write_text(json.dumps(doc))
    assert select(path, True) == (path, seed)
    doc["complete"] = True
    path.write_text(json.dumps(doc))
    old = path.read_bytes()
    stage, first = select(path, True)
    assert first == seed + 100
    stage.write_text("partial evaluation")
    assert select(path, True) == (stage, first)
    assert path.read_bytes() == old
    doc["protocol"]["first_seed"] = first
    stage.write_text(json.dumps(doc))
    publish(stage, path)
    assert [p.read_bytes() for p in stage.parent.glob("previous_*.json")] == [old]
    assert not stage.exists()
    assert select(path, False) == (path, first)
    assert select(path, True)[1] == first + 100
