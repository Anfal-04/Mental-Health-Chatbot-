"""
data_utils.py  ─  EmpatheticDialogues Dataset Preparation
==========================================================
Loads, cleans, and tokenises the Facebook EmpatheticDialogues dataset
into a format suitable for causal language-model fine-tuning.

Format fed to the model
-----------------------
  [CONTEXT] <emotion> | <situation> [UTTERANCE] <utterance> [RESPONSE] <response>

The model learns to predict tokens after [RESPONSE], so at inference time
we feed everything up to [RESPONSE] and let it generate the reply.
"""

from __future__ import annotations

import re
from typing import Optional

import datasets
from datasets import DatasetDict
from transformers import PreTrainedTokenizerBase

from config import training_cfg

# ── Special tokens ─────────────────────────────────────────────────────────────
SPECIAL_TOKENS = {
    "additional_special_tokens": [
        "[CONTEXT]", "[UTTERANCE]", "[RESPONSE]", "[PAD]",
    ]
}

PROMPT_TEMPLATE = (
    "[CONTEXT] {emotion} | {situation} "
    "[UTTERANCE] {utterance} "
    "[RESPONSE] {response}"
)

INFERENCE_TEMPLATE = (
    "[CONTEXT] {emotion} | {situation} "
    "[UTTERANCE] {utterance} "
    "[RESPONSE]"
)


# ── Helpers ────────────────────────────────────────────────────────────────────

def _clean(text: str) -> str:
    """Normalise whitespace and strip underscore encoding used in the dataset."""
    text = text.replace("_comma_", ",").replace("_", " ")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def build_prompt(example: dict, include_response: bool = True) -> str:
    emotion   = _clean(example.get("context",   "neutral"))
    situation = _clean(example.get("prompt",    ""))
    utterance = _clean(example.get("utterance", ""))
    response  = _clean(example.get("selfeval",  ""))     # listener turn

    if include_response:
        return PROMPT_TEMPLATE.format(
            emotion=emotion,
            situation=situation,
            utterance=utterance,
            response=response,
        )
    return INFERENCE_TEMPLATE.format(
        emotion=emotion,
        situation=situation,
        utterance=utterance,
    )


# ── Dataset loading ────────────────────────────────────────────────────────────

def load_empathetic_dialogues(
    tokenizer: PreTrainedTokenizerBase,
    max_samples: Optional[int] = None,
) -> DatasetDict:
    """
    Returns a tokenised DatasetDict with 'train' and 'validation' splits.

    Parameters
    ----------
    tokenizer   : HuggingFace tokeniser (already extended with SPECIAL_TOKENS)
    max_samples : cap dataset size for quick experiments (None = full dataset)
    """
    print("📥  Loading EmpatheticDialogues dataset …")
    raw: DatasetDict = datasets.load_dataset(
        training_cfg.dataset_name,
        trust_remote_code=True,
    )

    # EmpatheticDialogues has train / validation / test splits
    train_ds = raw["train"]
    valid_ds = raw["validation"]

    if max_samples:
        train_ds = train_ds.select(range(min(max_samples, len(train_ds))))
        valid_ds = valid_ds.select(range(min(max_samples // 5, len(valid_ds))))

    print(f"   Train rows : {len(train_ds):,}")
    print(f"   Valid rows : {len(valid_ds):,}")

    def tokenise(batch):
        prompts = [build_prompt(ex) for ex in _iter_examples(batch)]
        enc = tokenizer(
            prompts,
            truncation=True,
            max_length=training_cfg.max_input_length + training_cfg.max_target_length,
            padding="max_length",
        )
        enc["labels"] = enc["input_ids"].copy()
        return enc

    def _iter_examples(batch):
        keys = list(batch.keys())
        n = len(batch[keys[0]])
        for i in range(n):
            yield {k: batch[k][i] for k in keys}

    print("🔄  Tokenising …")
    columns_to_remove = train_ds.column_names

    train_tok = train_ds.map(
        tokenise,
        batched=True,
        remove_columns=columns_to_remove,
        desc="Tokenising train",
    )
    valid_tok = valid_ds.map(
        tokenise,
        batched=True,
        remove_columns=columns_to_remove,
        desc="Tokenising valid",
    )

    train_tok.set_format("torch")
    valid_tok.set_format("torch")

    return DatasetDict({"train": train_tok, "validation": valid_tok})


# ── Inference helper ───────────────────────────────────────────────────────────

def build_inference_prompt(
    user_message: str,
    emotion_hint: str = "neutral",
    conversation_history: Optional[list[str]] = None,
) -> str:
    """
    Construct the prompt fed to the model at inference time.
    Optionally prepend recent conversation turns for context.
    """
    history_str = ""
    if conversation_history:
        recent = conversation_history[-4:]          # last 2 pairs
        history_str = " ".join(recent) + " "

    return (
        f"{history_str}"
        f"[CONTEXT] {emotion_hint} | user shared their feelings "
        f"[UTTERANCE] {user_message} "
        f"[RESPONSE]"
    )
