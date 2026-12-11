"""T28 (D074): corpus manifest, rebuild guards, device choice, model upload lists."""
import json

import pytest

from ingest import corpus_manifest as cm
from ingest import rebuild


def _jsonl(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8", newline="\n")


def test_html_version_single_marker():
    assert cm.html_version("2401.00001", b"<a href='/abs/2401.00001v3'>2401.00001v3</a>") == 3
    with pytest.raises(ValueError):
        cm.html_version("2401.00001", b"2401.00001v1 2401.00001v2")
    with pytest.raises(ValueError):
        cm.html_version("2401.00001", b"no marker")


def test_line_hashes_group_by_paper(tmp_path):
    p = tmp_path / "x.jsonl"
    _jsonl(p, [{"paper_id": "a", "t": 1}, {"paper_id": "b", "t": 2}, {"paper_id": "a", "t": 3}])
    h = cm.line_hashes(p)
    assert set(h) == {"a", "b"}
    _jsonl(p, [{"paper_id": "a", "t": 1}, {"paper_id": "b", "t": 2}, {"paper_id": "a", "t": 4}])
    h2 = cm.line_hashes(p)
    assert h2["b"] == h["b"] and h2["a"] != h["a"]
    assert cm.line_hashes(tmp_path / "missing.jsonl") == {}


def test_compare_reports_each_kind_of_mismatch(tmp_path):
    html = tmp_path / "html"
    html.mkdir()
    (html / "a.html").write_bytes(b"A")
    (html / "b.html").write_bytes(b"B-new template")
    parsed, passages = tmp_path / "parsed.jsonl", tmp_path / "passages.jsonl"
    _jsonl(parsed, [{"paper_id": "a", "u": 1}, {"paper_id": "b", "u": 2}, {"paper_id": "z", "u": 0}])
    _jsonl(passages, [{"paper_id": "a", "x": 1}, {"paper_id": "b", "x": 9}])
    ph, pp = cm.line_hashes(parsed), cm.line_hashes(passages)
    manifest = [
        {"paper_id": "a", "html_sha256": cm.sha(b"A"), "parsed_sha256": ph["a"], "passages_sha256": pp["a"]},
        {"paper_id": "b", "html_sha256": cm.sha(b"B"), "parsed_sha256": ph["b"], "passages_sha256": "old"},
        {"paper_id": "c", "html_sha256": cm.sha(b"C"), "parsed_sha256": "", "passages_sha256": ""},
    ]
    res = cm.compare(manifest, html, parsed, passages)
    assert res["html_missing"] == ["c"]
    assert res["html_differs"] == ["b"]          # template change alone: reported, not decisive
    assert res["parsed_differs"] == []
    assert res["passages_differs"] == ["b"]
    assert res["extra_parsed"] == ["z"] and res["extra_passages"] == []


def test_tracked_manifest_and_metadata_agree():
    rows = cm.read_manifest()
    meta = cm.read_metadata()
    assert len(rows) == 3009 and set(meta) == {r["paper_id"] for r in rows}
    assert sum(1 for r in rows if r["passages_sha256"]) == 3008
    assert all(set(m) == set(cm.META_FIELDS) for m in meta.values())


def test_rebuild_refuses_on_a_machine_with_the_corpus(tmp_path, monkeypatch):
    monkeypatch.setattr(rebuild, "STATE", tmp_path / "state.json")
    passages = tmp_path / "passages.jsonl"
    passages.write_text("{}\n", encoding="utf-8")
    monkeypatch.setattr(rebuild, "PASSAGES", passages)
    monkeypatch.setattr(rebuild.sys, "argv", ["rebuild"])
    with pytest.raises(SystemExit) as e:
        rebuild.main()
    assert "Refusing" in str(e.value)


def test_guarded_step_never_replaces_foreign_output(tmp_path, monkeypatch):
    monkeypatch.setattr(rebuild, "STATE", tmp_path / "state.json")
    out = tmp_path / "passages.jsonl"
    out.write_text("real\n", encoding="utf-8")
    calls = []
    monkeypatch.setattr(rebuild, "run", lambda *a: calls.append(a))
    with pytest.raises(SystemExit):
        rebuild.guarded({}, "chunk", out, "ingest.chunk")
    assert out.read_text(encoding="utf-8") == "real\n" and calls == []
    state = {"chunk": "started"}           # interrupted run of this setup: partial output is replaced
    rebuild.guarded(state, "chunk", out, "ingest.chunk")
    assert not out.exists() and calls == [("ingest.chunk",)]


def test_device_override(monkeypatch):
    from retrieval import device
    monkeypatch.setenv("PLAINSIGHT_DEVICE", "cpu")
    assert device.device() == "cpu" and not device.use_fp16()
    monkeypatch.setenv("PLAINSIGHT_DEVICE", "tpu")
    with pytest.raises(ValueError):
        device.device()


def test_upload_lists_exclude_files_with_training_text():
    from release import publish_models as pm
    for m in pm.MODELS.values():
        assert not pm.NEVER & set(m["files"])
        assert "model.safetensors" in m["files"]
    t = pm.card_text("embedder", {"embedder": "u/e", "reranker": "u/r"})
    assert "_REPO_" not in t and "u/e" in t and "https://huggingface.co/u/r" in t
