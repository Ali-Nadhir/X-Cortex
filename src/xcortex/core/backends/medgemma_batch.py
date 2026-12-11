"""Offline MedGemma generation with one independent conversation per batch row."""
from __future__ import annotations

from dataclasses import replace
import time
from typing import Any

from PIL import Image

from ..execution import check_cancelled, inference_lock
from .medgemma import MedGemmaBackend, _FinalAnswerFilter


class _BatchResponseConstraint:
    """Keep a separate JSON parser for each greedy batch row."""

    def __init__(self, tokenizer, schema: dict, batch_size: int, prompt_width: int, eos_ids: set[int]):
        from ...report.constraints import build_report_constraint

        if not eos_ids:
            raise ValueError("Structured MedGemma batch generation requires an EOS token")
        self.parsers = [build_report_constraint(tokenizer, schema) for _ in range(batch_size)]
        for constraint in self.parsers:
            parser = constraint.token_enforcer.root_parser
            parser.config = replace(parser.config, max_consecutive_whitespaces=2)
        self.prompt_width = prompt_width
        self.eos_ids = eos_ids
        self.stop_tokens = sorted(eos_ids)
        self.finished: set[int] = set()
        self.failed: set[int] = set()

    def __call__(self, row: int, input_ids) -> list[int]:
        if row in self.finished or row in self.failed:
            return self.stop_tokens
        continuation = input_ids[self.prompt_width:].cpu()
        parser = self.parsers[row]
        if parser.is_complete(continuation):
            self.finished.add(row)
            return self.stop_tokens
        allowed = [token for token in parser(row, continuation) if token not in self.eos_ids]
        if allowed:
            return allowed
        # LMFE permits EOS as a fallback when it loses its parser state. Stop
        # only this row and report the constraint failure, never partial JSON.
        self.failed.add(row)
        return self.stop_tokens


class MedGemmaBatchBackend(MedGemmaBackend):
    def _batch_inputs(self, conversations: list[list[dict]], assistant_prefix: str = "") -> tuple[Any, list[int]]:
        prompts, image_batches = [], []
        for conversation in conversations:
            check_cancelled()
            messages, images = [], []
            for message in conversation:
                content = message["content"]
                if isinstance(content, str):
                    messages.append({"role": message["role"], "content": content})
                    continue
                parts = []
                for chunk in content:
                    if chunk["type"] == "image":
                        with Image.open(chunk["path"]) as image:
                            images.append(image.convert("RGB"))
                        parts.append({"type": "image"})
                    elif chunk["type"] == "text":
                        parts.append({"type": "text", "text": chunk["text"]})
                    else:
                        raise ValueError(f"Unsupported message part: {chunk['type']}")
                messages.append({"role": message["role"], "content": parts})
            prompt = self._processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
            prompts.append(prompt + assistant_prefix)
            image_batches.append(images)

        tokenizer = self._processor.tokenizer
        original_padding_side = tokenizer.padding_side
        tokenizer.padding_side = "left"
        try:
            # Gemma3 expects nested images, including one list per prompt for
            # a batch of one. Its processor validates each row's placeholders.
            inputs = self._processor(
                text=prompts, images=image_batches if any(image_batches) else None,
                padding=True, truncation=False, add_special_tokens=False, return_tensors="pt",
            )
        finally:
            tokenizer.padding_side = original_padding_side
        if inputs["input_ids"].ndim != 2 or inputs["input_ids"].shape[0] != len(conversations):
            raise RuntimeError("MedGemma processor changed the number of batch rows")
        return inputs, [len(images) for images in image_batches]

    def generate_batch(self, conversations: list[list[dict]], *, assistant_prefix: str = "",
                       response_schema: dict | None = None) -> list[dict[str, Any]]:
        """Generate greedily and return each row's visible answer and diagnostics."""
        import torch
        from transformers import StoppingCriteria, StoppingCriteriaList

        if not conversations or any(not conversation for conversation in conversations):
            raise ValueError("MedGemma batch requires at least one nonempty conversation")
        if not isinstance(assistant_prefix, str):
            raise TypeError("MedGemma assistant prefix must be text")
        if assistant_prefix and response_schema is not None:
            raise ValueError("Structured MedGemma batch generation starts from an empty continuation")
        if self.settings.models.local_files_only is not True:
            raise ValueError("The offline MedGemma batch runner requires local model files")

        started = time.perf_counter()
        record: dict[str, Any] = {"batch_size": len(conversations), "status": "preparing", "generation_count": 0,
                                  "assistant_prefix": assistant_prefix, "structured_output": response_schema is not None}
        with inference_lock(self._inference_lock):
            self.last_run = record
            try:
                self._ensure_loaded()
                record["model_load_seconds"] = time.perf_counter() - started
                preparation_started = time.perf_counter()
                inputs, image_counts = self._batch_inputs(conversations, assistant_prefix)
                prompt_width = inputs["input_ids"].shape[1]
                input_lengths = inputs["attention_mask"].sum(dim=1).tolist()
                inputs = inputs.to(self._model.device)
                check_cancelled()

                class StopBatch(StoppingCriteria):
                    timed_out = False

                    def __call__(self, input_ids, scores, **kwargs):
                        check_cancelled()
                        self.timed_out = time.monotonic() >= deadline
                        return torch.full((input_ids.shape[0],), self.timed_out, dtype=torch.bool, device=input_ids.device)

                stopping = StopBatch()
                generation_config = self._model.generation_config
                eos = generation_config.eos_token_id
                eos_ids = {token for token in (eos if isinstance(eos, (list, tuple)) else [eos]) if isinstance(token, int)}
                tokenizer = self._processor.tokenizer
                pad_id = generation_config.pad_token_id
                if pad_id is None:
                    pad_id = tokenizer.pad_token_id
                record["input_preparation_seconds"] = time.perf_counter() - preparation_started
                grammar_started = time.perf_counter()
                constraint = (_BatchResponseConstraint(tokenizer, response_schema, len(conversations), prompt_width, eos_ids)
                              if response_schema is not None else None)
                record["grammar_seconds"] = time.perf_counter() - grammar_started
                check_cancelled()
                deadline = time.monotonic() + self.settings.models.generation_timeout_seconds
                record.update(status="running", generation_count=1, prompt_width=int(prompt_width),
                              image_counts=image_counts, input_token_counts=input_lengths)
                generation_started = time.perf_counter()
                with torch.inference_mode():
                    output = self._model.generate(
                        **inputs, max_new_tokens=self.settings.models.max_new_tokens, do_sample=False,
                        num_beams=1, num_return_sequences=1, return_dict_in_generate=False,
                        pad_token_id=pad_id, stopping_criteria=StoppingCriteriaList([stopping]),
                        prefix_allowed_tokens_fn=constraint,
                    )
                check_cancelled()
                if output.ndim != 2 or output.shape[0] != len(conversations) or output.shape[1] < prompt_width:
                    raise RuntimeError("MedGemma generation returned incompatible batch geometry")
                continuations = output[:, prompt_width:].tolist()
                record["generation_seconds"] = time.perf_counter() - generation_started
                results = [
                    self._decode_row(tokenizer, tokens, eos_ids, pad_id, int(input_count), image_count,
                                     stopping.timed_out, assistant_prefix)
                    for tokens, input_count, image_count in zip(continuations, input_lengths, image_counts)
                ]
                if constraint is not None:
                    for row in constraint.failed:
                        results[row].update(text=None, status="failed", finish_reason="constraint_error",
                                            error_type="ConstraintError", error="JSON constraint has no valid continuation")
                record.update(status="completed", failed_rows=sum(row["status"] == "failed" for row in results))
                return results
            except BaseException as exc:
                record.update(status="failed", error_type=type(exc).__name__)
                raise
            finally:
                record["total_seconds"] = time.perf_counter() - started

    def _decode_row(self, tokenizer, tokens: list[int], eos_ids, pad_id,
                    input_count: int, image_count: int, timed_out: bool, assistant_prefix: str = "") -> dict[str, Any]:
        eos_index = next((index for index, token in enumerate(tokens) if token in eos_ids), None)
        if eos_index is not None:
            tokens = tokens[:eos_index + 1]
            finish_reason = "eos"
        elif timed_out:
            finish_reason = "timeout"
        elif len(tokens) >= self.settings.models.max_new_tokens:
            finish_reason = "max_new_tokens"
        else:
            finish_reason = "stopping_criterion"
        # Other rows can keep generating after this row reached EOS.
        visible_tokens = tokens[:-1] if eos_index is not None else tokens
        while visible_tokens and visible_tokens[-1] == pad_id:
            visible_tokens.pop()
        result = {"text": None, "status": "failed", "finish_reason": finish_reason,
                  "input_tokens": input_count, "output_tokens": len(tokens), "image_count": image_count}
        if finish_reason == "timeout":
            result.update(error_type="TimeoutError", error="MedGemma batch exceeded its configured generation time")
            return result
        try:
            decoded = tokenizer.decode(visible_tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False)
            answer_filter = _FinalAnswerFilter()
            text = answer_filter.feed(decoded)
            answer_filter.finish()
            if not text.strip():
                raise ValueError("MedGemma emitted no visible final answer")
            result.update(text=(assistant_prefix + text).strip(), status="completed")
        except (RuntimeError, ValueError) as exc:
            result.update(error_type=type(exc).__name__, error=str(exc))
        return result
