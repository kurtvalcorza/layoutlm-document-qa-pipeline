"""Every LayoutLM and Pix2Struct load pins eager attention: transformers 5.x defaults both models to sdpa,
and eager reproduces the 4.57.6 training numerics. The pipeline and workshop loaders run against recording
stand-ins (no weights needed); the receipt extractor loads the tiny random LayoutLM test double for real."""

from __future__ import annotations

import hashlib
import json
from types import SimpleNamespace

import pytest

from _receipt_fixtures import tiny_snapshot

pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

import document_qa_workshop  # noqa: E402  -- after the importorskip guards
import receipt_models  # noqa: E402

from layoutlm_document_qa_pipeline.pipeline import (  # noqa: E402
    MANIFEST_NAME,
    MODEL_ID,
    MODEL_REVISION,
    LayoutLMDocumentQAPipeline,
)

_CONFIG = json.dumps({"model_type": "layoutlm"}).encode()


class _Loaded(Exception):
    """Raised by a recording model loader once from_pretrained has been called."""


def _record_model_loads(monkeypatch, model_cls):
    calls = []

    def _model(cls, location, **kwargs):
        calls.append(kwargs)
        raise _Loaded

    monkeypatch.setattr(model_cls, "from_pretrained", classmethod(_model))
    return calls


def _snapshot(root):
    (root / "config.json").write_bytes(_CONFIG)
    digest = hashlib.sha256(_CONFIG).hexdigest()
    manifest = {
        "modelId": MODEL_ID,
        "revision": MODEL_REVISION,
        "files": [{"path": "config.json", "bytes": len(_CONFIG), "sha256": digest}],
    }
    (root / MANIFEST_NAME).write_text(json.dumps(manifest), encoding="utf-8")


def _fast_tokenizer(cls, location, **kwargs):
    return SimpleNamespace(is_fast=True)


def test_pipeline_from_pretrained_requests_eager_attention(tmp_path, monkeypatch):
    _snapshot(tmp_path)
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", classmethod(_fast_tokenizer))
    calls = _record_model_loads(monkeypatch, transformers.LayoutLMForQuestionAnswering)
    with pytest.raises(_Loaded):
        LayoutLMDocumentQAPipeline.from_pretrained(device="cpu", weights_dir=tmp_path, allow_download=False)
    assert len(calls) == 1 and calls[0]["attn_implementation"] == "eager"


def _keep_workshop_globals(monkeypatch, *names):
    """The loaders assign module globals; restore them after the test."""
    for name in ("torch", "DEVICE", *names):
        current = getattr(document_qa_workshop, name, None)
        monkeypatch.setattr(document_qa_workshop, name, current, raising=False)


def test_workshop_layoutlm_load_requests_eager_attention(monkeypatch):
    _keep_workshop_globals(monkeypatch, "layout_tokenizer", "layout_model", "layout_sep_id")
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", classmethod(_fast_tokenizer))
    calls = _record_model_loads(monkeypatch, transformers.LayoutLMForQuestionAnswering)
    with pytest.raises(_Loaded):
        document_qa_workshop.load_layoutlm()
    assert len(calls) == 1 and calls[0]["attn_implementation"] == "eager"


def test_workshop_pix2struct_load_requests_eager_attention(monkeypatch):
    _keep_workshop_globals(monkeypatch, "pix_processor", "pix_model", "FONT_BYTES")

    def _vqa_processor(cls, location, **kwargs):
        return SimpleNamespace(image_processor=SimpleNamespace(is_vqa=True))

    monkeypatch.setattr(transformers.Pix2StructProcessor, "from_pretrained", classmethod(_vqa_processor))
    monkeypatch.setattr(document_qa_workshop, "header_font_bytes", lambda: b"")
    calls = _record_model_loads(monkeypatch, transformers.Pix2StructForConditionalGeneration)
    with pytest.raises(_Loaded):
        document_qa_workshop.load_pix2struct()
    assert len(calls) == 1 and calls[0]["attn_implementation"] == "eager"


def test_receipt_extractor_loads_eager_attention(tmp_path):
    snapshot, manifest = tiny_snapshot(tmp_path)
    extractor = receipt_models.LayoutLMExtractor.load(snapshot, manifest, device="cpu")
    assert extractor.model.config._attn_implementation == "eager"
