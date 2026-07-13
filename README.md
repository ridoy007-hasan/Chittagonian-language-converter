<<<<<<< HEAD
# Chittagonian to Standard Bangla Translator

A desktop translation application that converts Chittagonian dialect (চাটগাঁইয়া) text and speech into Standard Bangla, built as a university NLP project.

## Features

- **Text Translation**: Dictionary + sentence-matching based translation with mT5 neural model fallback for out-of-dataset sentences
- **Bidirectional Translation**: Chittagonian → Bangla and Bangla → Chittagonian
- **Voice Input**: Speak in Chittagonian and get real-time transcription + translation
- **Text-to-Speech**: Listen to the translated Bangla output (via Google TTS)
- **Dialect Detection**: Identifies regional Bangladeshi dialects (Chittagonian, Sylheti, Noakhali, Barisal, Mymensingh, Rajshahi, Khulna) with confidence scoring
- **Translation History**: Reusable history of past translations

## Tech Stack

- **GUI**: Python Tkinter
- **NLP Model**: Fine-tuned `google/mt5-base` (Hugging Face Transformers)
- **Speech Recognition**: `speech_recognition` (Google Speech API)
- **Text-to-Speech**: `gTTS` (Google Text-to-Speech)
- **Dictionary Matching**: Custom rule-based + fuzzy matching (`difflib`)

## Model Performance

- **Validation BLEU Score**: 91.93 (on held-out validation split)
- Trained on ~27,000 Chittagonian-Bangla sentence pairs

> Note: The neural model performs very well on patterns similar to training data but has limited generalization to entirely novel sentence structures — a known limitation of small-dataset fine-tuning, discussed further below.

## Setup

1. Clone the repository
```bash
   git clone https://github.com/ridoy007-hasan/Chittagonian-language-converter.git
   cd Chittagonian-language-converter
```

2. Install dependencies
```bash
   pip install -r requirements.txt
```

3. **Model files are not included in this repository** (too large for GitHub). To use the neural translation feature:
   - Train your own model using `train.py`, or
   - Download the pretrained model separately and place it in a `chittagong_model/` folder in the project root

4. Run the app
```bash
   python main.py
```

## Project Structure

