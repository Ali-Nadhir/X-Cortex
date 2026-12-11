import numpy as np
from PIL import Image
import pytest


torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")

from xcortex.tools.qfae import IMAGE_SIZE, QFAERuntime, _attention, _perceptual_distance


def test_query_attention_cannot_use_later_values():
    query = torch.ones(1, 1, 2, 1)
    key = torch.ones_like(query)
    value = torch.tensor([[[[2.0], [10.0]]]])
    assert _attention(query, key, value, causal=True).flatten().tolist() == [2.0, 6.0]


def test_perceptual_map_uses_feature_cosine_distance():
    class Encoder:
        def forward_intermediates(self, joined, **kwargs):
            # Three MAE features: identical, orthogonal, and opposite.
            return [
                torch.tensor([[1.0, 0.0], list(reconstruction)]).reshape(2, 2, 1, 1)
                for reconstruction in ((1.0, 0.0), (0.0, 1.0), (-1.0, 0.0))
            ]

    image = torch.zeros(1, 3, IMAGE_SIZE, IMAGE_SIZE)
    result = _perceptual_distance(Encoder(), image, image)
    assert tuple(result.shape) == (3, 1, IMAGE_SIZE, IMAGE_SIZE)
    assert result[:, 0, 0, 0].tolist() == pytest.approx([0.0, 1.0, 2.0])


def test_chest_reduction_and_full_frame_alignment(monkeypatch):
    runtime = QFAERuntime.__new__(QFAERuntime)
    runtime.device = torch.device("cpu")
    runtime.model = lambda batch: batch
    runtime.perceptual = [object(), object(), object()]

    def features(encoder, source, reconstruction):
        assert tuple(source.shape) == (1, 3, IMAGE_SIZE, IMAGE_SIZE)
        assert torch.equal(source, reconstruction)
        assert torch.isclose(source[0, 0, 0, 0], torch.tensor(-0.449 / 0.226))
        result = torch.zeros(3, 1, IMAGE_SIZE, IMAGE_SIZE)
        result[0, :, :IMAGE_SIZE // 2, :IMAGE_SIZE // 2] = 1
        result[1, :, IMAGE_SIZE // 2:, IMAGE_SIZE // 2:] = 2
        return result

    monkeypatch.setattr("xcortex.tools.qfae._perceptual_distance", features)
    source = Image.new("L", (123, 77))
    before = source.tobytes()
    prediction = runtime.infer(source)
    assert prediction.image_score == pytest.approx(2.0)  # spatial mean then maximum feature layer
    assert prediction.native_map.shape == (224, 224)
    assert prediction.aligned_map.shape == (77, 123)
    assert prediction.aligned_map[0, 0] == pytest.approx(1 / 3)
    assert prediction.aligned_map[-1, -1] == pytest.approx(8 / 3)
    assert np.count_nonzero(prediction.aligned_map[:30, 80:]) == 0
    assert source.tobytes() == before
