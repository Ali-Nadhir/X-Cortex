from pathlib import Path

import numpy as np
from PIL import Image
import pytest

from infra.hint_pilot_eval import score_records
from infra.location_pilot_eval import BOX_COLOUR, CONDITIONS, build_messages, render_location_overlay


def test_location_prompt_has_two_images_and_no_detector_name_channel():
    plain = build_messages(Path("Q0.png"))
    marked = build_messages(Path("Q0.png"), Path("Q1.png"))
    assert plain[0] == marked[0]
    plain_content, marked_content = plain[1]["content"], marked[1]["content"]
    assert plain_content[-1] == marked_content[-1]
    assert [part["type"] for part in plain_content].count("image") == 1
    assert [part["type"] for part in marked_content].count("image") == 2
    description = marked_content[2]["text"]
    assert "no diagnosis names" in description
    assert not any(label in description for label in ("Effusion", "Cardiomegaly", "Pneumothorax"))


def test_location_overlay_draws_only_identical_unlabeled_rectangles():
    image = Image.new("RGB", (100, 80), (20, 30, 40))
    marked = render_location_overlay(image, [[.1, .2, .4, .6]])
    pixels = np.asarray(marked)
    assert tuple(pixels[16, 10]) == BOX_COLOUR
    assert tuple(pixels[40, 25]) == (20, 30, 40)
    assert np.array_equal(np.asarray(render_location_overlay(image, [])), np.asarray(image))


@pytest.mark.parametrize("box", [[[.4, .2, .1, .6]], [[-.1, .2, .4, .6]], [[.1, .2, .4]]])
def test_location_overlay_rejects_invalid_coordinates(box):
    with pytest.raises(ValueError):
        render_location_overlay(Image.new("RGB", (100, 80)), box)


def test_score_records_accepts_the_location_condition_names():
    truth = {
        "positive": {"label": "abnormal", "gold": ["Effusion"], "source": "test"},
        "negative": {"label": "normal", "gold": [], "source": "test"},
    }
    answers = {
        "image_only": {"positive": None, "negative": {"status": "normal", "finding": "None"}},
        "location_only": {"positive": {"status": "abnormal", "finding": "Effusion"},
                          "negative": {"status": "abnormal", "finding": "Effusion"}},
    }
    records = [{"case_id": case, "condition": condition, "answer": answer}
               for condition, rows in answers.items() for case, answer in rows.items()]
    result = score_records(records, truth, condition_names=CONDITIONS)
    assert result["conditions"]["image_only"]["invalid"] == 1
    assert result["conditions"]["location_only"]["full"] == 1
    assert result["conditions"]["location_only"]["false_alarm"] == 1
    assert "location_only_vs_image_only" in result["comparisons"]
