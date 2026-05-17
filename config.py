"""
Configuration for Mental Health Support Chatbot
================================================
Central config for model, training, and inference settings.
"""

from dataclasses import dataclass, field
from pathlib import Path

# ── Project Paths ──────────────────────────────────────────────────────────────
BASE_DIR   = Path(__file__).parent
MODEL_DIR  = BASE_DIR / "models" / "finetuned_chatbot"
LOG_DIR    = BASE_DIR / "logs"
DATA_DIR   = BASE_DIR / "data"

for _d in (MODEL_DIR, LOG_DIR, DATA_DIR):
    _d.mkdir(parents=True, exist_ok=True)


# ── Model ──────────────────────────────────────────────────────────────────────
@dataclass
class ModelConfig:
    base_model: str     = "distilgpt2"          # lightweight; swap "EleutherAI/gpt-neo-125M" for richer output
    max_length: int     = 256
    temperature: float  = 0.85
    top_p: float        = 0.92
    top_k: int          = 60
    repetition_penalty: float = 1.3
    no_repeat_ngram_size: int = 3
    num_beams: int      = 1                     # greedy by default; set >1 for beam search
    do_sample: bool     = True


# ── Training ───────────────────────────────────────────────────────────────────
@dataclass
class TrainingConfig:
    dataset_name: str         = "empathetic_dialogues"
    dataset_split_test: float = 0.1
    num_train_epochs: int     = 3
    per_device_train_batch_size: int = 4
    per_device_eval_batch_size: int  = 4
    gradient_accumulation_steps: int = 4        # effective batch = 16
    learning_rate: float      = 5e-5
    warmup_steps: int         = 100
    weight_decay: float       = 0.01
    save_steps: int           = 500
    eval_steps: int           = 500
    logging_steps: int        = 100
    fp16: bool                = False           # set True if CUDA available
    max_input_length: int     = 128
    max_target_length: int    = 128
    output_dir: Path          = MODEL_DIR
    logging_dir: Path         = LOG_DIR
    load_best_model_at_end: bool = True
    metric_for_best_model: str   = "eval_loss"
    greater_is_better: bool      = False


# ── Empathy Tone System Prompt ─────────────────────────────────────────────────
SYSTEM_CONTEXT = (
    "You are a compassionate mental health support companion. "
    "Your responses are warm, non-judgmental, and emotionally validating. "
    "You listen deeply, reflect feelings accurately, and gently encourage "
    "professional help when appropriate. Never dismiss emotions."
)

# Emotion labels from EmpatheticDialogues → friendly display names
EMOTION_LABELS: dict[str, str] = {
    "sentimental":   "💛 Nostalgic",
    "afraid":        "😨 Fearful",
    "proud":         "🌟 Proud",
    "faithful":      "🙏 Hopeful",
    "terrified":     "😱 Terrified",
    "joyful":        "😊 Joyful",
    "angry":         "😠 Angry",
    "sad":           "😢 Sad",
    "jealous":       "💚 Jealous",
    "grateful":      "🤗 Grateful",
    "prepared":      "✅ Prepared",
    "embarrassed":   "😳 Embarrassed",
    "excited":       "🎉 Excited",
    "annoyed":       "😤 Annoyed",
    "lonely":        "🫂 Lonely",
    "ashamed":       "😞 Ashamed",
    "guilty":        "😔 Guilty",
    "surprised":     "😲 Surprised",
    "nostalgic":     "🌅 Nostalgic",
    "confident":     "💪 Confident",
    "furious":       "🔥 Furious",
    "disappointed":  "😕 Disappointed",
    "caring":        "❤️ Caring",
    "trusting":      "🤝 Trusting",
    "disgusted":     "🤢 Disgusted",
    "anticipating":  "⏳ Anticipating",
    "anxious":       "😰 Anxious",
    "hopeful":       "🌱 Hopeful",
    "content":       "😌 Content",
    "impressed":     "👏 Impressed",
    "apprehensive":  "😟 Apprehensive",
    "devastated":    "💔 Devastated",
}

# Crisis keywords → always show helpline banner
CRISIS_KEYWORDS = [
    "suicide", "suicidal", "kill myself", "end my life", "self-harm",
    "hurt myself", "don't want to live", "want to die", "no reason to live",
]

# Helpline resources
CRISIS_RESOURCES = {
    "Global (iCall)":       "https://icallhelpline.org/",
    "Pakistan (Umang)":     "0317-4288665",
    "India (iCall)":        "9152987821",
    "USA (988 Lifeline)":   "988",
    "UK (Samaritans)":      "116 123",
    "International":        "https://www.findahelpline.com/",
}

# Singleton instances
model_cfg    = ModelConfig()
training_cfg = TrainingConfig()
