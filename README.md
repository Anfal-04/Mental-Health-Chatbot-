# 🌿 Tranquil — Mental Health Support Chatbot

> A fine-tuned empathetic conversational AI trained on Facebook's EmpatheticDialogues dataset.  
> Gentle. Non-judgmental. Safe. Built on DistilGPT-2 with HuggingFace Transformers.

---

## 📁 Project Structure

```
mental_health_chatbot/
├── config.py          # Central configuration (model, training, safety)
├── data_utils.py      # EmpatheticDialogues loading & tokenisation
├── train.py           # Fine-tuning pipeline (HuggingFace Trainer API)
├── chatbot.py         # Inference engine + emotion detection + safety layer
├── app.py             # Streamlit web interface
├── cli.py             # Rich terminal interface
├── requirements.txt   # Python dependencies
├── models/
│   └── finetuned_chatbot/   # Saved after training
└── logs/                    # Training logs
```

---

## ⚡ Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

> **GPU recommended** for training. CPU is fine for inference.

---

### 2. Fine-tune the model

```bash
# Full training on EmpatheticDialogues (~19k samples, ~3 epochs)
python train.py

# Quick smoke-test (500 samples, 1 epoch — ~5 min on CPU)
python train.py --max_samples 500 --epochs 1

# Use a larger base model (richer language)
python train.py --base_model EleutherAI/gpt-neo-125M
```

Training automatically:
- Downloads and preprocesses EmpatheticDialogues
- Fine-tunes DistilGPT-2 with the HuggingFace Trainer API
- Saves the best checkpoint to `models/finetuned_chatbot/`
- Logs training progress with loss and evaluation metrics

---

### 3. Launch the interface

#### 🌐 Web interface (Streamlit)
```bash
streamlit run app.py
```
Opens at `http://localhost:8501` — a beautiful, calming chat UI with:
- Bubble-style chat messages
- Real-time emotion detection display
- Crisis resource sidebar
- Session emotion tracking
- Breathing exercise panel
- Mood chip shortcuts

#### 💻 Terminal interface (CLI)
```bash
python cli.py
```
Rich, colour-coded terminal experience with commands:

| Command       | Description                        |
|---------------|------------------------------------|
| `/help`       | Show all commands                  |
| `/clear`      | Clear conversation history         |
| `/emotions`   | Show emotion summary for session   |
| `/resources`  | Crisis helpline numbers            |
| `/breathe`    | Guided 4-7-8 breathing exercise    |
| `/quit`       | Exit                               |

---

## 🧠 How It Works

### Dataset: EmpatheticDialogues (Facebook AI)

- **25,000** conversations grounded in 32 emotion categories
- Each sample: an emotion label, a situation description, and a listener response
- Teaches the model to respond to feelings with validation and care

### Prompt Format

```
[CONTEXT] anxious | user shared their feelings
[UTTERANCE] I can't stop worrying about everything
[RESPONSE] <model generates here>
```

### Architecture

```
DistilGPT-2 (82M params)
    ↓
Extended with special tokens: [CONTEXT], [UTTERANCE], [RESPONSE]
    ↓
Fine-tuned with causal LM objective on empathetic response pairs
    ↓
Inference: empathetic prefix prepended based on detected emotion
    ↓
Safety layer: crisis keyword detection → immediate helpline display
```

### Emotion Detection

Uses lightweight keyword heuristics over 32 emotion categories:

| Detected Emotion | Example Trigger Words               |
|------------------|-------------------------------------|
| 😰 Anxious        | anxious, nervous, panic, worried    |
| 😢 Sad            | sad, depressed, hopeless, empty     |
| 😠 Angry          | angry, furious, frustrated          |
| 🫂 Lonely         | lonely, alone, isolated             |
| 💔 Devastated     | overwhelmed, broken, shattered      |

---

## 🛡️ Safety Features

| Feature                  | Implementation                                    |
|--------------------------|---------------------------------------------------|
| **Crisis detection**     | 10 keyword triggers → immediate banner + helplines |
| **Empathy prefixes**     | Emotion-matched warm opening before model output  |
| **Repetition control**   | `repetition_penalty=1.3`, `no_repeat_ngram=3`     |
| **Fallback response**    | Graceful default if generation fails/empty        |
| **Disclaimer**           | Clearly not a replacement for professional care   |

### Crisis Resources (hardcoded)

| Region          | Contact                    |
|-----------------|----------------------------|
| Pakistan (Umang)| 0317-4288665               |
| India (iCall)   | 9152987821                 |
| USA (988)       | 988                        |
| UK (Samaritans) | 116 123                    |
| International   | findahelpline.com          |

---

## ⚙️ Configuration (`config.py`)

| Parameter              | Default      | Notes                                |
|------------------------|--------------|--------------------------------------|
| `base_model`           | distilgpt2   | Swap for gpt-neo-125M for better output |
| `max_length`           | 256          | Max generated tokens                 |
| `temperature`          | 0.85         | Response diversity                   |
| `num_train_epochs`     | 3            | Full training epochs                 |
| `learning_rate`        | 5e-5         | AdamW learning rate                  |
| `gradient_accumulation`| 4            | Effective batch size = 16            |

---

## 🔧 Upgrade Paths

### Use LoRA for efficient fine-tuning of larger models
```bash
pip install peft
# Edit config.py: base_model = "mistralai/Mistral-7B-v0.1"
# Add PEFT LoRA config in train.py
```

### Export for deployment
```bash
# Convert to ONNX for faster inference
optimum-cli export onnx --model models/finetuned_chatbot/ models/onnx/
```

---

## ⚠️ Disclaimer

This chatbot is an **educational project** demonstrating fine-tuning techniques.  
It is **not** a substitute for professional mental health care.  
If you or someone you know is in crisis, please contact a qualified professional or crisis helpline immediately.

---

*Built with ❤️ using HuggingFace Transformers, EmpatheticDialogues, and Streamlit.*
