from __future__ import annotations

from contextlib import nullcontext
from concurrent.futures import ThreadPoolExecutor
import sys
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from xcortex.core.execution import ExecutionCancelled, cancellation_scope
from xcortex.tools.biovil import BioViLTool, FINDINGS, PROMPTS, REQUIRED_FILES, _Runtime, positive_negative_margins


@pytest.fixture
def tool(settings, tmp_path, monkeypatch):
    directory = tmp_path / "biovil"
    directory.mkdir()
    for name in REQUIRED_FILES:
        (directory / name).write_bytes(b"offline-test-placeholder")
    settings.models.biovil_checkpoint_dir = str(directory)
    settings.models.biovil_margin_threshold = 0.0
    settings.models.device = "auto"
    fake_torch = SimpleNamespace(set_num_threads=lambda count: None, cuda=SimpleNamespace(is_available=lambda: False),
                                 device=lambda device: device, inference_mode=nullcontext)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    return BioViLTool(settings)


def similarities():
    positive = np.array([-.2, .0, .4] + [0.] * (len(FINDINGS) - 3), dtype=np.float32)
    return np.concatenate([positive, np.full(len(FINDINGS), .1, dtype=np.float32)])


def test_fixed_prompt_order_matches_screen_and_signed_margins():
    assert PROMPTS[:13] == tuple(f"There is {label.lower()}." for label in FINDINGS)
    assert PROMPTS[13:] == tuple(f"There is no {label.lower()}." for label in FINDINGS)
    assert np.allclose(positive_negative_margins(similarities())[:3], [-.3, -.1, .3])
    for invalid in (np.zeros(13), np.full(26, np.nan), np.full(26, np.inf)):
        with pytest.raises(RuntimeError, match="invalid"):
            positive_negative_margins(invalid)


def test_actual_loader_uses_native_models_offline_eval_and_correct_prompts(tool, monkeypatch):
    calls = []

    class TextModel:
        @classmethod
        def from_pretrained(cls, path, **kwargs):
            calls.append(("text_load", path, kwargs))
            return cls()

        def eval(self):
            calls.append(("text_eval",))
            return self

    class Tokenizer:
        @classmethod
        def from_pretrained(cls, path, **kwargs):
            calls.append(("tokenizer_load", path, kwargs))
            return cls()

    class ImageModel:
        def __init__(self, **kwargs):
            calls.append(("image_load", kwargs))

    class ImageEngine:
        def __init__(self, model, transform):
            calls.append(("image_engine", transform))

        def to(self, device):
            calls.append(("image_device", device))

    class TextEngine:
        def __init__(self, tokenizer, model):
            pass

        def to(self, device):
            calls.append(("text_device", device))

        def get_embeddings_from_prompt(self, prompts, verbose):
            calls.append(("prompts", prompts, verbose))
            return "cached embeddings"

    modules = {
        "health_multimodal.image.model.model": SimpleNamespace(ImageModel=ImageModel),
        "health_multimodal.image.model.types": SimpleNamespace(ImageEncoderType=SimpleNamespace(RESNET50_MULTI_IMAGE="resnet50_multi_image")),
        "health_multimodal.image.data.transforms": SimpleNamespace(create_chest_xray_transform_for_inference=lambda **kwargs: kwargs),
        "health_multimodal.image.inference_engine": SimpleNamespace(ImageInferenceEngine=ImageEngine),
        "health_multimodal.text.model": SimpleNamespace(CXRBertModel=TextModel, CXRBertTokenizer=Tokenizer),
        "health_multimodal.text.inference_engine": SimpleNamespace(TextInferenceEngine=TextEngine),
    }
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    runtime = tool._create_runtime("cpu")
    assert runtime.text_embeddings == "cached embeddings"
    assert ("text_load", str(tool.checkpoint_dir), {"local_files_only": True}) in calls
    assert ("tokenizer_load", str(tool.checkpoint_dir), {"local_files_only": True}) in calls
    assert ("text_eval",) in calls
    assert ("image_engine", {"resize": 512, "center_crop_size": 448}) in calls
    assert ("prompts", list(PROMPTS), False) in calls
    assert ("image_device", "cpu") in calls and ("text_device", "cpu") in calls


def test_run_preserves_negative_scores_without_probability_or_fabricated_boxes(tool, monkeypatch):
    loads = []
    monkeypatch.setattr(tool, "_create_runtime", lambda device: loads.append(device) or _Runtime(None, None, None))
    monkeypatch.setattr(tool, "_infer_similarities", lambda source: similarities())
    source = np.arange(16, dtype=np.uint8).reshape(4, 4)
    original = source.copy()
    result = tool.run(source, {"region": "chest"}, "")
    assert result.payload["output_type"] == "image_level_finding_scores"
    assert result.payload["score_type"] == "positive_minus_negative_cosine"
    assert result.payload["pathology_scores"]["Atelectasis"] == pytest.approx(-.3)
    assert [row["label"] for row in result.payload["detections"]] == ["Cardiomegaly"]
    assert not result.payload["calibrated"] and result.payload["device"] == "cpu"
    assert "abnormality_probability" not in result.payload and not result.images
    assert all(set(row) == {"label", "score", "threshold"} for row in result.payload["detections"])
    assert np.array_equal(source, original)
    tool.run(source, {"region": "cxr"}, "")
    assert loads == ["cpu"]
    tool.release_models()
    assert tool._runtime is None
    tool.run(source, {"region": "chest"}, "")
    assert loads == ["cpu", "cpu"]


def test_missing_local_assets_fail_before_any_model_loader(tool, monkeypatch):
    (tool.checkpoint_dir / "pytorch_model.bin").unlink()
    monkeypatch.setattr(tool, "_create_runtime", lambda device: pytest.fail("No model/network loader allowed"))
    with pytest.raises(FileNotFoundError, match="pytorch_model.bin"):
        tool.run(np.zeros((4, 4), dtype=np.uint8), {"region": "chest"}, "")


def test_cancellation_during_load_does_not_publish_partial_runtime(tool, monkeypatch):
    event = threading.Event()

    def load(device):
        event.set()
        return _Runtime(None, None, None)

    monkeypatch.setattr(tool, "_create_runtime", load)
    with cancellation_scope(event):
        with pytest.raises(ExecutionCancelled):
            tool.run(np.zeros((4, 4), dtype=np.uint8), {"region": "chest"}, "")
    assert tool._runtime is None


def test_concurrent_requests_load_once_and_respect_explicit_device(tool, monkeypatch):
    loads = []
    tool.settings.models.device = "cuda:0"

    def load(device):
        loads.append(device)
        time.sleep(.01)
        return _Runtime(None, None, None)

    monkeypatch.setattr(tool, "_create_runtime", load)
    monkeypatch.setattr(tool, "_infer_similarities", lambda source: similarities())
    with ThreadPoolExecutor(max_workers=3) as pool:
        results = list(pool.map(lambda _: tool.run(np.zeros((4, 4), dtype=np.uint8), {"region": "chest"}, ""), range(3)))
    assert loads == ["cuda:0"]
    assert all(row.payload["device"] == "cuda:0" for row in results)


@pytest.mark.parametrize("region,image,threshold", [
    ("wrist", np.zeros((4, 4), dtype=np.uint8), 0.),
    ("chest", np.zeros((4, 4, 3), dtype=np.uint8), 0.),
    ("chest", np.zeros((4, 4), dtype=np.float32), 0.),
    ("chest", np.zeros((4, 4), dtype=np.uint8), float("nan")),
])
def test_invalid_input_fails_before_loading(tool, monkeypatch, region, image, threshold):
    tool.settings.models.biovil_margin_threshold = threshold
    monkeypatch.setattr(tool, "_create_runtime", lambda device: pytest.fail("Invalid input must not load models"))
    with pytest.raises(ValueError):
        tool.run(image, {"region": region}, "")
