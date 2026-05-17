"""
train.py  ─  Fine-Tune DistilGPT-2 on EmpatheticDialogues
==========================================================

Usage
-----
  # Full training
  python train.py

  # Quick smoke-test (500 samples)
  python train.py --max_samples 500 --epochs 1

  # Use a bigger base model
  python train.py --base_model EleutherAI/gpt-neo-125M

Environment
-----------
  pip install -r requirements.txt
  (GPU strongly recommended but CPU works for small runs)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForLanguageModeling,
    EarlyStoppingCallback,
    Trainer,
    TrainerCallback,
    TrainingArguments,
    set_seed,
)

from config import MODEL_DIR, LOG_DIR, model_cfg, training_cfg, SPECIAL_TOKENS
from data_utils import load_empathetic_dialogues

# ── reproducibility ────────────────────────────────────────────────────────────
set_seed(42)


# ── pretty progress callback ───────────────────────────────────────────────────
class EmpatheticProgressCallback(TrainerCallback):
    """Prints a human-friendly training summary after each logging step."""

    _EMOJI = ["🌱", "🌿", "🌳", "🌲", "🌴"]

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not logs:
            return
        step  = state.global_step
        total = state.max_steps
        pct   = step / max(total, 1)
        bar   = "█" * int(pct * 20) + "░" * (20 - int(pct * 20))
        emoji = self._EMOJI[min(int(pct * len(self._EMOJI)), len(self._EMOJI) - 1)]

        loss_str = f"  loss={logs.get('loss', 'n/a'):.4f}" if "loss" in logs else ""
        lr_str   = f"  lr={logs.get('learning_rate', 0):.2e}" if "learning_rate" in logs else ""
        print(f"\r{emoji} [{bar}] {step}/{total}{loss_str}{lr_str}", flush=True)

    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        if metrics:
            print(f"\n   📊  eval_loss = {metrics.get('eval_loss', 'n/a'):.4f}\n")


# ── tokeniser setup ────────────────────────────────────────────────────────────
def setup_tokenizer(base_model: str):
    print(f"🔤  Loading tokeniser: {base_model}")
    tok = AutoTokenizer.from_pretrained(base_model)

    # GPT-2 family has no pad token by default
    if tok.pad_token is None:
        tok.add_special_tokens({"pad_token": "[PAD]"})

    tok.add_special_tokens(SPECIAL_TOKENS)
    tok.padding_side = "right"
    return tok


# ── model setup ───────────────────────────────────────────────────────────────
def setup_model(base_model: str, tokenizer):
    print(f"🤖  Loading model: {base_model}")
    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
    )
    model.resize_token_embeddings(len(tokenizer))
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"   Trainable parameters: {n_params / 1e6:.1f}M")
    return model


# ── training arguments ─────────────────────────────────────────────────────────
def build_training_args(epochs: int, output_dir: Path) -> TrainingArguments:
    return TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=epochs,
        per_device_train_batch_size=training_cfg.per_device_train_batch_size,
        per_device_eval_batch_size=training_cfg.per_device_eval_batch_size,
        gradient_accumulation_steps=training_cfg.gradient_accumulation_steps,
        learning_rate=training_cfg.learning_rate,
        warmup_steps=training_cfg.warmup_steps,
        weight_decay=training_cfg.weight_decay,
        logging_dir=str(LOG_DIR),
        logging_steps=training_cfg.logging_steps,
        evaluation_strategy="steps",
        eval_steps=training_cfg.eval_steps,
        save_strategy="steps",
        save_steps=training_cfg.save_steps,
        load_best_model_at_end=training_cfg.load_best_model_at_end,
        metric_for_best_model=training_cfg.metric_for_best_model,
        greater_is_better=training_cfg.greater_is_better,
        fp16=torch.cuda.is_available() and training_cfg.fp16,
        dataloader_num_workers=2,
        report_to="none",           # disable W&B / MLflow; enable as needed
        save_total_limit=2,
        push_to_hub=False,
    )


# ── main ───────────────────────────────────────────────────────────────────────
def train(
    base_model: str,
    epochs: int,
    max_samples: int | None,
    output_dir: Path,
):
    print("\n" + "=" * 60)
    print("  🧠  Mental Health Chatbot — Fine-Tuning Pipeline")
    print("=" * 60 + "\n")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"🖥️   Device : {device.upper()}")
    if device == "cuda":
        print(f"   GPU     : {torch.cuda.get_device_name(0)}")
        print(f"   VRAM    : {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

    tokenizer = setup_tokenizer(base_model)
    model     = setup_model(base_model, tokenizer)
    dataset   = load_empathetic_dialogues(tokenizer, max_samples=max_samples)

    collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False,          # causal LM, not masked
    )

    training_args = build_training_args(epochs, output_dir)

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset["train"],
        eval_dataset=dataset["validation"],
        data_collator=collator,
        callbacks=[
            EmpatheticProgressCallback(),
            EarlyStoppingCallback(early_stopping_patience=3),
        ],
    )

    print("\n🚀  Starting training …\n")
    t0 = time.time()
    train_result = trainer.train()
    elapsed = time.time() - t0

    print(f"\n✅  Training complete in {elapsed/60:.1f} min")
    print(f"   Final train loss : {train_result.training_loss:.4f}")

    # ── Save model + tokeniser ────────────────────────────────────────────────
    print(f"\n💾  Saving to {output_dir} …")
    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))

    # Save training metadata
    meta = {
        "base_model":      base_model,
        "epochs":          epochs,
        "training_loss":   train_result.training_loss,
        "train_samples":   len(dataset["train"]),
        "valid_samples":   len(dataset["validation"]),
        "elapsed_minutes": round(elapsed / 60, 2),
        "device":          device,
    }
    with open(output_dir / "training_meta.json", "w") as f:
        json.dump(meta, f, indent=2)

    print("\n🎉  Model ready!  Run  python app.py  to launch the chat interface.\n")
    return trainer


# ── CLI ────────────────────────────────────────────────────────────────────────
def parse_args():
    p = argparse.ArgumentParser(
        description="Fine-tune a causal LM on EmpatheticDialogues"
    )
    p.add_argument(
        "--base_model",
        default=model_cfg.base_model,
        help="HuggingFace model ID (default: distilgpt2)",
    )
    p.add_argument(
        "--epochs",
        type=int,
        default=training_cfg.num_train_epochs,
        help="Number of training epochs",
    )
    p.add_argument(
        "--max_samples",
        type=int,
        default=None,
        help="Cap dataset size (useful for quick tests)",
    )
    p.add_argument(
        "--output_dir",
        type=Path,
        default=MODEL_DIR,
        help="Directory to save fine-tuned model",
    )
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train(
        base_model=args.base_model,
        epochs=args.epochs,
        max_samples=args.max_samples,
        output_dir=args.output_dir,
    )
