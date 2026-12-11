from types import SimpleNamespace

from PIL import Image
import pytest

from xcortex.config import Settings
from xcortex.core.backends.medgemma_batch import MedGemmaBatchBackend


@pytest.fixture
def backend():
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")

    class BatchInputs(dict):
        def to(self, device):
            return self

    class Tokenizer:
        padding_side = "right"
        pad_token_id = 0

        def decode(self, ids, **kwargs):
            vocabulary = {21: '<unused94>private thought<unused95>{"present":[],"uncertain":[]}',
                          22: '<unused94>unfinished thought', 23: '{"present":["Nodule"],"uncertain":[]}',
                          24: '"Nodule"],"uncertain":[]}'}
            return "".join(vocabulary[int(token)] for token in ids)

    class Processor:
        tokenizer = Tokenizer()

        def apply_chat_template(self, messages, **kwargs):
            return messages[0]["content"] + "/" + str(len(messages[1]["content"]))

        def __call__(self, *, images, text, padding, truncation, **kwargs):
            assert self.tokenizer.padding_side == "left"
            assert padding and not truncation
            assert isinstance(images, list) and len(images) == len(text)
            self.rendered_prompts = text
            self.seen = [[image.getpixel((0, 0)) for image in row] for row in images]
            ids = [[12, 13, 14] if index else [0, 8, 9] for index in range(len(text))]
            return BatchInputs(input_ids=torch.tensor(ids), attention_mask=torch.tensor(ids).ne(0))

    class Model:
        generation_config = SimpleNamespace(eos_token_id=[1, 106], pad_token_id=None)
        device = "cpu"
        responses = [[21, 106, 0], [22, 106, 0], [23, 1, 0], [21, 1, 0]]

        def generate(self, *, input_ids, stopping_criteria, do_sample, pad_token_id, **kwargs):
            assert not do_sample and pad_token_id == 0
            assert not stopping_criteria(input_ids, None).any()
            responses = torch.tensor(self.responses[:len(input_ids)], dtype=input_ids.dtype)
            return torch.cat((input_ids, responses), dim=1)

    settings = Settings()
    settings.models.local_files_only = True
    result = MedGemmaBatchBackend(settings)
    result._model = Model()
    result._processor = Processor()
    return result


@pytest.mark.parametrize("size", [1, 2, 4])
def test_batch_keeps_image_rows_and_decodes_after_left_padded_prompt(backend, tmp_path, size):
    conversations = []
    for index in range(size):
        image_path = tmp_path / f"{index}.png"
        Image.new("RGB", (4, 4), (index, 0, 0)).save(image_path)
        conversations.append([{"role": "system", "content": "Task"}, {"role": "user", "content": [
            {"type": "text", "text": "Q0"}, {"type": "image", "path": str(image_path)},
        ]}])

    rows = backend.generate_batch(conversations)
    assert len(rows) == size
    assert backend._processor.seen == [[(index, 0, 0)] for index in range(size)]
    assert backend._processor.rendered_prompts == ["Task/2"] * size
    assert backend._processor.tokenizer.padding_side == "right"
    assert rows[0]["text"] == '{"present":[],"uncertain":[]}'
    assert rows[0]["input_tokens"] == 2 and rows[0]["output_tokens"] == 2
    assert rows[0]["finish_reason"] == "eos"
    if size >= 2:
        assert rows[1]["status"] == "failed" and rows[1]["text"] is None
        assert rows[1]["input_tokens"] == 3 and rows[1]["error_type"] == "RuntimeError"
    if size == 4:
        assert rows[2]["text"] == '{"present":["Nodule"],"uncertain":[]}'
        assert rows[3]["status"] == "completed"
    assert backend.last_run["generation_count"] == 1


def test_timeout_preserves_row_that_already_reached_eos(backend):
    eos = backend._decode_row(backend._processor.tokenizer, [21, 1, 0], {1}, 0, 3, 1, True)
    interrupted = backend._decode_row(backend._processor.tokenizer, [23], {1}, 0, 3, 1, True)
    assert eos["status"] == "completed" and eos["finish_reason"] == "eos"
    assert interrupted["status"] == "failed" and interrupted["finish_reason"] == "timeout"


def test_assistant_prefix_is_in_prompt_and_rejoined_to_the_generated_answer(backend, tmp_path):
    path = tmp_path / "case.png"
    Image.new("L", (2, 2)).save(path)
    conversation = [{"role": "system", "content": "Task"}, {"role": "user", "content": [
        {"type": "image", "path": str(path)},
    ]}]
    backend._model.responses = [[24, 106, 0]]
    prefix = '{"present":['
    result, = backend.generate_batch([conversation], assistant_prefix=prefix)

    assert backend._processor.rendered_prompts == ["Task/1" + prefix]
    assert result["text"] == '{"present":["Nodule"],"uncertain":[]}'
    assert result["output_tokens"] == 2
    assert backend.last_run["assistant_prefix"] == prefix


def test_schema_starts_after_padded_prompt_and_stops_each_row_when_complete(backend, tmp_path, monkeypatch):
    import torch
    from xcortex.report import constraints

    grammars = []

    class Grammar:
        def __init__(self):
            from lmformatenforcer import CharacterLevelParserConfig
            self.token_enforcer = SimpleNamespace(root_parser=SimpleNamespace(config=CharacterLevelParserConfig()))
            self.continuations = []

        def is_complete(self, input_ids):
            ids = input_ids.tolist()
            self.continuations.append(ids)
            return bool(ids)

        def __call__(self, row, input_ids):
            # EOS offered by LMFE before completion must be filtered out.
            return [21 + row * 2, 1]

    def build_constraint(tokenizer, schema):
        grammar = Grammar()
        grammars.append(grammar)
        return grammar

    def generate(*, input_ids, prefix_allowed_tokens_fn, **kwargs):
        for row, ids in enumerate(input_ids):
            token, = prefix_allowed_tokens_fn(row, ids)
            output = torch.cat((ids, torch.tensor([token])))
            assert prefix_allowed_tokens_fn(row, output) == [1, 106]
        return torch.cat((input_ids, torch.tensor([[21, 1], [23, 106]])), dim=1)

    monkeypatch.setattr(constraints, "build_report_constraint", build_constraint)
    monkeypatch.setattr(backend._model, "generate", generate)
    path = tmp_path / "case.png"
    Image.new("L", (2, 2)).save(path)
    conversation = [{"role": "system", "content": "Task"}, {"role": "user", "content": [
        {"type": "image", "path": str(path)},
    ]}]
    rows = backend.generate_batch([conversation, conversation], response_schema={"type": "object"})
    assert [row["status"] for row in rows] == ["completed", "completed"]
    assert [grammar.continuations for grammar in grammars] == [[[], [21]], [[], [23]]]
    assert backend.last_run["structured_output"] is True
