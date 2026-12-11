from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

from xcortex.tools.vindr_spatial import BoxDetection, MedSAMRefiner, VinDrYOLO


def test_yolo_preserves_native_label_and_returns_original_coordinates():
    torch = pytest.importorskip("torch")
    image = Image.new("L", (100, 50))
    detector = VinDrYOLO.__new__(VinDrYOLO)
    detector._device = "cpu"

    def predict(**kwargs):
        assert kwargs["source"].size == image.size
        assert kwargs["source"].mode == "RGB"
        assert kwargs["conf"] == 0.25
        assert kwargs["iou"] == 0.7
        assert kwargs["imgsz"] == 1024
        assert kwargs["agnostic_nms"] is False
        boxes = SimpleNamespace(
            xyxy=torch.tensor([[10., 5., 80., 40.]]),
            conf=torch.tensor([0.75]),
            cls=torch.tensor([8.]),
        )
        return [SimpleNamespace(orig_shape=(50, 100), boxes=boxes)]

    detector._model = SimpleNamespace(predict=predict)
    result = detector.predict(image)
    assert result == (BoxDetection("B01", "Nodule/Mass", (0.1, 0.1, 0.8, 0.8), 0.75),)


def test_medsam_resizes_masks_and_keeps_their_box_ids_across_chunks(monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from transformers import SamImageProcessor, SamProcessor

    image = Image.new("L", (80, 40))
    boxes = (
        BoxDetection("B03", "Pleural effusion", (0.1, 0.2, 0.5, 0.6), 0.7),
        BoxDetection("B07", "Nodule/Mass", (0.4, 0.4, 0.8, 0.9), 0.6),
    )
    refiner = MedSAMRefiner.__new__(MedSAMRefiner)
    refiner._device = "cpu"
    refiner._processor = SamProcessor(SamImageProcessor(
        size={"longest_edge": 64}, pad_size={"height": 64, "width": 64}
    ))
    monkeypatch.setattr("xcortex.tools.vindr_spatial.MEDSAM_PROMPT_BATCH", 1)
    embeddings_seen = []
    prompts_seen = []

    def encode(pixels):
        assert pixels.shape == (1, 3, 64, 64)
        embeddings_seen.append(True)
        return "shared-image-embeddings"

    class Model:
        get_image_embeddings = staticmethod(encode)

        def __call__(self, *, image_embeddings, input_boxes, multimask_output):
            assert image_embeddings == "shared-image-embeddings"
            assert not multimask_output
            prompts_seen.append(input_boxes.tolist()[0][0])
            # Distinct contours and quality scores let the test catch a lost link.
            logits = torch.full((1, 1, 1, 8, 8), -1.0)
            logits[..., :4, :len(prompts_seen) * 2] = 1.0
            return SimpleNamespace(pred_masks=logits, iou_scores=torch.tensor([[[0.4 + 0.1 * len(prompts_seen)]]]))

    refiner._model = Model()
    result = refiner.predict(image, boxes)
    assert embeddings_seen == [True]
    assert prompts_seen[0] == pytest.approx([6.4, 6.4, 32, 19.2])
    assert prompts_seen[1] == pytest.approx([25.6, 12.8, 51.2, 28.8])
    assert [(mask.detection_id, mask.label) for mask in result] == [(box.detection_id, box.label) for box in boxes]
    assert all(mask.mask.shape == (40, 80) and mask.mask.dtype == np.bool_ for mask in result)
    assert result[1].mask.sum() > result[0].mask.sum() > 0
    assert [mask.score for mask in result] == pytest.approx([0.5, 0.6])
    assert refiner.predict(image, ()) == ()
