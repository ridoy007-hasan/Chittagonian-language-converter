import torch
from transformers import AutoTokenizer, MT5ForConditionalGeneration

MODEL_NAME = "google/mt5-base"
SAVE_DIR   = "fresh_model_final"


def build_model():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading MT5 model on {device}...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model     = MT5ForConditionalGeneration.from_pretrained(MODEL_NAME)
    model.to(device)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {total_params:,}")
    return model, tokenizer, device


def load_finetuned(model_dir=SAVE_DIR, device=None):
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading fine-tuned MT5 from {model_dir}...")
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model     = MT5ForConditionalGeneration.from_pretrained(model_dir)
    model.to(device)
    model.eval()
    return model, tokenizer, device