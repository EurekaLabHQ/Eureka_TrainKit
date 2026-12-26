"""Dataset loading and safe supervised fine-tuning text formatting."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from .config import DatasetFormattingConfig, DatasetSourceConfig
from .errors import LLMDataError


class DatasetFormatter:
    """Convert prompt/completion or chat records into causal-LM examples.

    Prompt tokens receive label ``-100`` so loss is computed only on the
    completion. Truncation preserves completion tokens whenever possible and
    never silently turns an example into an all-masked training row.
    """

    def __init__(self, config: DatasetFormattingConfig) -> None:
        self.config = config

    def format_records(
        self, records: Iterable[dict[str, Any]], tokenizer: Any
    ) -> list[dict[str, list[int]]]:
        examples: list[dict[str, list[int]]] = []
        for index, record in enumerate(records):
            try:
                prompt, completion = self._record_text(record, tokenizer)
                example = self._encode(prompt, completion, tokenizer)
            except (KeyError, TypeError, ValueError, IndexError) as exc:
                raise LLMDataError(
                    f"Invalid SFT record at index {index}: {exc}",
                    code="llm_invalid_record",
                    details={"index": index, "record": _safe_record(record)},
                ) from exc
            if not example["input_ids"] or not any(label != -100 for label in example["labels"]):
                raise LLMDataError(
                    f"SFT record at index {index} has no trainable completion tokens",
                    code="llm_empty_completion",
                    details={"index": index},
                )
            examples.append(example)
        if not examples:
            raise LLMDataError("The SFT dataset contains no records", code="llm_empty_dataset")
        return examples

    def _record_text(self, record: dict[str, Any], tokenizer: Any) -> tuple[str, str]:
        if not isinstance(record, dict):
            raise TypeError("each record must be a mapping")
        messages = record.get(self.config.messages_column)
        if messages is not None:
            if not isinstance(messages, list) or len(messages) < 2:
                raise ValueError(
                    f"{self.config.messages_column!r} must contain at least two messages"
                )
            normalized: list[dict[str, str]] = []
            for message in messages:
                if (
                    not isinstance(message, dict)
                    or not isinstance(message.get("role"), str)
                    or not isinstance(message.get("content"), str)
                ):
                    raise ValueError("chat messages require string role and content fields")
                normalized.append({"role": message["role"], "content": message["content"]})
            if self.config.system_prompt and normalized[0]["role"] != "system":
                normalized.insert(0, {"role": "system", "content": self.config.system_prompt})
            if not normalized[-1]["content"]:
                raise ValueError("the final chat message must not be empty")

            # When a chat template gives an unambiguous prefix, use it so the
            # prompt receives the model's normal chat formatting. Otherwise use
            # a deterministic role/content fallback rather than training on the
            # entire conversation.
            if hasattr(tokenizer, "apply_chat_template"):
                try:
                    full_text = tokenizer.apply_chat_template(
                        normalized, tokenize=False, add_generation_prompt=False
                    )
                    prompt_text = tokenizer.apply_chat_template(
                        normalized[:-1], tokenize=False, add_generation_prompt=True
                    )
                    if (
                        isinstance(full_text, str)
                        and isinstance(prompt_text, str)
                        and full_text.startswith(prompt_text)
                        and len(full_text) > len(prompt_text)
                    ):
                        return prompt_text, full_text[len(prompt_text) :]
                except (AttributeError, TypeError, ValueError):
                    # A tokenizer without a usable template still gets the safe
                    # fallback below; no labels are guessed from a partial render.
                    pass
            prompt = "\n".join(
                f"{message['role']}: {message['content']}" for message in normalized[:-1]
            )
            return prompt, normalized[-1]["content"]

        if self.config.prompt_column not in record or self.config.completion_column not in record:
            raise KeyError(
                f"expected {self.config.prompt_column!r} and {self.config.completion_column!r} "
                f"or {self.config.messages_column!r}"
            )
        prompt = record[self.config.prompt_column]
        completion = record[self.config.completion_column]
        if not isinstance(prompt, str) or not isinstance(completion, str):
            raise TypeError("prompt and completion must be strings")
        if not completion:
            raise ValueError("completion must not be empty")
        if self.config.system_prompt:
            prompt = f"{self.config.system_prompt}\n{prompt}"
        return prompt, completion

    def _encode(self, prompt: str, completion: str, tokenizer: Any) -> dict[str, list[int]]:
        prompt_ids = list(tokenizer(prompt, add_special_tokens=False)["input_ids"])
        completion_ids = list(tokenizer(completion, add_special_tokens=False)["input_ids"])
        eos_id = getattr(tokenizer, "eos_token_id", None)
        if eos_id is not None and (not completion_ids or completion_ids[-1] != eos_id):
            completion_ids.append(int(eos_id))
        max_length = self.config.max_seq_length
        if len(completion_ids) >= max_length:
            completion_ids = completion_ids[-max_length:]
            prompt_ids = []
        else:
            prompt_ids = prompt_ids[-(max_length - len(completion_ids)) :] if prompt_ids else []
        input_ids = prompt_ids + completion_ids
        labels = [-100] * len(prompt_ids) + completion_ids
        return {
            "input_ids": input_ids,
            "attention_mask": [1] * len(input_ids),
            "labels": labels,
        }


class DatasetLoader:
    """Load datasets through the injected Hugging Face runtime adapter."""

    def __init__(self, runtime: Any) -> None:
        self.runtime = runtime

    def load(self, config: DatasetSourceConfig, *, allow_download: bool) -> Any:
        return self.runtime.load_dataset_source(config, allow_download=allow_download)


def _safe_record(record: Any) -> Any:
    if isinstance(record, dict):
        return {
            key: value
            for key, value in record.items()
            if key in {"prompt", "completion", "messages"}
        }
    return str(record)[:500]


__all__ = ["DatasetFormatter", "DatasetLoader"]
