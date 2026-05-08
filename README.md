# 🌿 PlantMD — AI Plant Disease Detector

An AI-powered plant disease detection web app built with **AirLLM** for memory-efficient LLM inference and **OpenAI CLIP** for zero-shot visual plant recognition.

## Features

- 🔬 Detects **15+ plant diseases**: fungal, bacterial, viral, nutritional deficiencies, pest damage
- 🧠 **AirLLM** powers expert-level diagnosis text with 4-bit compression (runs on low RAM)
- 🎯 **CLIP Vision** identifies plant conditions with confidence scores
- 📊 Real-time **health score** (0–100) with visual ring indicator
- 💊 Actionable treatment and prevention recommendations
- ⚡ Fast analysis with detailed pathology reports

## Setup

```bash
pip install -r requirements.txt
pip install airllm  # Key dependency
python app.py
```

Then open: http://127.0.0.1:5000

## How It Works

1. **CLIP Vision** analyzes the uploaded plant image against 15 disease category labels
2. The highest-confidence match is passed to **AirLLM** (Qwen-7B-Chat with 4-bit quantization)
3. AirLLM generates an expert plant pathologist's diagnosis with treatment recommendations
4. Results display a health score, status, detailed diagnosis, and care tips

## AirLLM Models Used

- Primary: `Qwen/Qwen-7B-Chat` (4-bit, ~4GB VRAM)
- Fallback: `TinyLlama/TinyLlama-1.1B-Chat-v1.0` (4-bit, ~1GB VRAM)
- Vision: `openai/clip-vit-base-patch32`

## Supported Disease Categories

- Healthy plant leaf
- Fungal disease (powdery mildew, rust, anthracnose, downy mildew)
- Bacterial infection (leaf spot, canker, blight)
- Viral disease (mosaic virus)
- Nutrient deficiency
- Pest damage
- Root rot

## Project Structure

```
plant_disease_detector/
├── app.py              # Flask backend with AirLLM + CLIP integration
├── requirements.txt    # Python dependencies
├── templates/
│   └── index.html      # Organic dark-theme UI
└── static/
    └── uploads/        # Saved plant images
```
