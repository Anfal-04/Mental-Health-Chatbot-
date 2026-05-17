"""
chatbot.py  ─  Inference Engine & Safety Layer
===============================================
Provides the MentalHealthChatbot class used by both the CLI and
the Streamlit app.  Handles:

  • Model loading (fine-tuned checkpoint or base model fallback)
  • Empathetic response generation
  • Lightweight emotion detection (keyword heuristic)
  • Crisis keyword detection → helpline banner
  • Conversation history management
"""

from __future__ import annotations

import re
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline

from config import (
    CRISIS_KEYWORDS,
    CRISIS_RESOURCES,
    EMOTION_LABELS,
    MODEL_DIR,
    SPECIAL_TOKENS,
    SYSTEM_CONTEXT,
    model_cfg,
)
from data_utils import build_inference_prompt

warnings.filterwarnings("ignore", category=UserWarning)


# ── Data structures ────────────────────────────────────────────────────────────
@dataclass
class ChatMessage:
    role: str                   # "user" | "assistant"
    content: str
    emotion: Optional[str] = None
    is_crisis: bool = False


@dataclass
class ChatResponse:
    text: str
    emotion_detected: Optional[str]
    is_crisis: bool
    raw_prompt: str
    history: list[ChatMessage] = field(default_factory=list)


# ── Emotion keyword map (lightweight heuristic) ────────────────────────────────
_EMOTION_KEYWORDS: dict[str, list[str]] = {
    "anxious":     ["anxious", "anxiety", "nervous", "worried", "worry", "panic", "stress"],
    "sad":         ["sad", "unhappy", "depressed", "depression", "down", "hopeless", "empty"],
    "angry":       ["angry", "anger", "furious", "frustrated", "rage", "mad"],
    "lonely":      ["lonely", "alone", "isolated", "no one", "nobody"],
    "afraid":      ["afraid", "scared", "fear", "terrified", "frightened"],
    "guilty":      ["guilty", "guilt", "blame", "fault", "regret"],
    "grateful":    ["grateful", "thankful", "appreciate", "blessed"],
    "hopeful":     ["hope", "hopeful", "better", "optimistic"],
    "excited":     ["excited", "happy", "joy", "great", "wonderful", "amazing"],
    "devastated":  ["devastated", "broken", "shattered", "overwhelmed", "can't cope"],
    "ashamed":     ["ashamed", "shame", "embarrassed", "humiliated"],
    "content":     ["content", "calm", "peaceful", "okay", "fine", "alright"],
}


def detect_emotion(text: str) -> Optional[str]:
    """Return the most likely emotion label from simple keyword matching."""
    text_lower = text.lower()
    for emotion, keywords in _EMOTION_KEYWORDS.items():
        if any(kw in text_lower for kw in keywords):
            return emotion
    return "neutral"


def is_crisis_message(text: str) -> bool:
    text_lower = text.lower()
    return any(kw in text_lower for kw in CRISIS_KEYWORDS)


# ── Empathetic prefix bank ─────────────────────────────────────────────────────
# These are prepended to the raw model output to ensure a warm opening.
# Chosen based on detected emotion.
_EMPATHY_PREFIXES: dict[str, list[str]] = {
    "anxious":    [
        "It sounds like you're carrying a lot right now. ",
        "I hear how overwhelming this feels. ",
        "Anxiety can be so exhausting — your feelings make complete sense. ",
    ],
    "sad":        [
        "I'm truly sorry you're feeling this way. ",
        "That sounds really painful, and it's okay to feel sad. ",
        "Thank you for sharing something so personal with me. ",
    ],
    "angry":      [
        "Your frustration is completely valid. ",
        "It makes sense that you'd feel this way. ",
        "I can hear how upset you are, and that's okay. ",
    ],
    "lonely":     [
        "Loneliness can feel so heavy. I'm here with you right now. ",
        "You're not alone in this moment — I'm listening. ",
    ],
    "afraid":     [
        "Fear can be really hard to sit with. You're safe here. ",
        "It's okay to be scared. Let's talk through this together. ",
    ],
    "guilty":     [
        "Being hard on yourself is painful. Let's be gentle with yourself. ",
        "Guilt can weigh so much. Thank you for trusting me with this. ",
    ],
    "devastated": [
        "I can only imagine how much pain you're in right now. ",
        "What you're going through sounds incredibly hard. I'm here. ",
    ],
    "neutral":    [
        "Thank you for sharing that with me. ",
        "I'm here and I'm listening. ",
        "I appreciate you opening up. ",
    ],
}

import random

def _get_prefix(emotion: Optional[str]) -> str:
    emotion = emotion or "neutral"
    options = _EMPATHY_PREFIXES.get(emotion, _EMPATHY_PREFIXES["neutral"])
    return random.choice(options)


# ── Main chatbot class ─────────────────────────────────────────────────────────
class MentalHealthChatbot:
    """
    Encapsulates model loading, generation, safety checks, and history.

    Parameters
    ----------
    model_path : directory with fine-tuned weights (falls back to base model)
    device     : 'cuda' | 'cpu' | 'auto'
    """

    def __init__(
        self,
        model_path: Path = MODEL_DIR,
        device: str = "auto",
    ):
        self.model_path = model_path
        self.history: list[ChatMessage] = []
        self._device = self._resolve_device(device)
        self._pipe   = self._load_pipeline()

    # ── setup ──────────────────────────────────────────────────────────────────

    @staticmethod
    def _resolve_device(device: str) -> str:
        if device == "auto":
            return "cuda" if torch.cuda.is_available() else "cpu"
        return device

    def _load_pipeline(self):
        """Load fine-tuned model if available, otherwise fall back to base."""
        checkpoint = self.model_path
        if not (checkpoint / "config.json").exists():
            print(
                f"⚠️  No fine-tuned model found at {checkpoint}.\n"
                f"   Falling back to base model: {model_cfg.base_model}\n"
                "   Run  python train.py  to fine-tune first.\n"
            )
            checkpoint = model_cfg.base_model

        print(f"📦  Loading model from: {checkpoint} …")
        tokenizer = AutoTokenizer.from_pretrained(str(checkpoint))

        if tokenizer.pad_token is None:
            tokenizer.add_special_tokens({"pad_token": "[PAD]"})
        tokenizer.add_special_tokens(SPECIAL_TOKENS)

        model = AutoModelForCausalLM.from_pretrained(
            str(checkpoint),
            torch_dtype=torch.float16 if self._device == "cuda" else torch.float32,
        )
        model.resize_token_embeddings(len(tokenizer))
        model.eval()

        pipe = pipeline(
            "text-generation",
            model=model,
            tokenizer=tokenizer,
            device=0 if self._device == "cuda" else -1,
        )
        print("✅  Model ready.\n")
        return pipe

    # ── public API ─────────────────────────────────────────────────────────────

    def chat(self, user_message: str) -> ChatResponse:
        """
        Process a user message and return a ChatResponse.
        Updates internal conversation history.
        """
        user_message = user_message.strip()
        emotion  = detect_emotion(user_message)
        crisis   = is_crisis_message(user_message)

        # Build context string from last 4 turns
        history_ctx = [
            f"[UTTERANCE] {m.content} [RESPONSE] {m.content}"
            for m in self.history[-4:]
            if m.role == "assistant"
        ]

        prompt = build_inference_prompt(
            user_message=user_message,
            emotion_hint=emotion or "neutral",
            conversation_history=history_ctx if history_ctx else None,
        )

        raw_output = self._generate(prompt)
        clean_resp = self._post_process(raw_output, prompt)

        # Prepend empathetic prefix
        prefix   = _get_prefix(emotion)
        response = prefix + clean_resp

        # Store in history
        self.history.append(ChatMessage(role="user",      content=user_message, emotion=emotion, is_crisis=crisis))
        self.history.append(ChatMessage(role="assistant", content=response))

        return ChatResponse(
            text=response,
            emotion_detected=emotion,
            is_crisis=crisis,
            raw_prompt=prompt,
            history=list(self.history),
        )

    def reset(self):
        """Clear conversation history."""
        self.history.clear()

    # ── generation ─────────────────────────────────────────────────────────────

    def _generate(self, prompt: str) -> str:
        outputs = self._pipe(
            prompt,
            max_new_tokens=model_cfg.max_length,
            temperature=model_cfg.temperature,
            top_p=model_cfg.top_p,
            top_k=model_cfg.top_k,
            repetition_penalty=model_cfg.repetition_penalty,
            no_repeat_ngram_size=model_cfg.no_repeat_ngram_size,
            do_sample=model_cfg.do_sample,
            pad_token_id=self._pipe.tokenizer.pad_token_id,
            eos_token_id=self._pipe.tokenizer.eos_token_id,
        )
        return outputs[0]["generated_text"]

    @staticmethod
    def _post_process(full_text: str, prompt: str) -> str:
        """Extract the generated response part after the prompt."""
        # Remove prompt prefix
        response = full_text[len(prompt):].strip()

        # Remove any trailing special tokens / artefacts
        for token in ["[CONTEXT]", "[UTTERANCE]", "[RESPONSE]", "[PAD]"]:
            response = response.replace(token, "").strip()

        # Truncate at first sentence boundary if the model rambles
        sentences = re.split(r"(?<=[.!?])\s+", response)
        if len(sentences) > 5:
            response = " ".join(sentences[:5])

        # Fallback if generation is empty
        if not response or len(response) < 5:
            response = (
                "I hear you. What you're feeling matters, and I'm glad you're "
                "sharing it with me. Would you like to tell me more about what's "
                "been going on?"
            )

        return response.strip()

    # ── static helpers ─────────────────────────────────────────────────────────

    @staticmethod
    def format_crisis_banner() -> str:
        lines = ["🆘  Please reach out — you don't have to face this alone:\n"]
        for name, contact in CRISIS_RESOURCES.items():
            lines.append(f"   • {name}: {contact}")
        lines.append("\nA trained counsellor can offer real support right now.")
        return "\n".join(lines)

    @staticmethod
    def emotion_display(emotion: Optional[str]) -> str:
        return EMOTION_LABELS.get(emotion or "", f"💬 {emotion or 'neutral'}")
