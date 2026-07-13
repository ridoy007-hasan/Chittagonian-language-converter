import torch
import pandas as pd
from datasets import Dataset as HFDataset
from transformers import (
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    DataCollatorForSeq2Seq,
    EarlyStoppingCallback,
)
import evaluate
from model import build_model, SAVE_DIR
from preprocessor import ChittagongPreprocessor

# ── CONFIG ──────────────────────────────────────
DATA_PATH      = "Dataset_Chittagong_augmented.csv"
DICT_PATH      = "dictionary.csv"
MAX_INPUT_LEN  = 32
MAX_TARGET_LEN = 32
BATCH_SIZE     = 1
GRAD_ACCUM     = 16
EPOCHS         = 6
LR             = 1e-4
WARMUP_STEPS   = 200
VAL_RATIO      = 0.1
# ────────────────────────────────────────────────


def load_and_preprocess_data(preprocessor):
    df = pd.read_csv(DATA_PATH, header=None)
    df.columns = ["target", "source"]
    df = df.dropna().reset_index(drop=True)
    print("Applying dictionary pre-processing...")
    df["source"] = df["source"].astype(str).tolist()
    df["source"] = preprocessor.preprocess_batch(df["source"].tolist())
    print(f"Dataset ready: {len(df)} rows")
    return df


def tokenize(df, tokenizer):
    def preprocess_fn(examples):
        model_inputs = tokenizer(
            ["translate Chittagong to Bangla: " + s for s in examples["source"]],
            max_length=MAX_INPUT_LEN,
            truncation=True,
            padding=False,
        )
        labels = tokenizer(
            text_target=examples["target"],
            max_length=MAX_TARGET_LEN,
            truncation=True,
            padding=False,
        )
        model_inputs["labels"] = labels["input_ids"]
        return model_inputs

    hf_ds     = HFDataset.from_pandas(df)
    tokenized = hf_ds.map(preprocess_fn, batched=True,
                          remove_columns=["source", "target"])
    split     = tokenized.train_test_split(test_size=VAL_RATIO, seed=42)
    return split["train"], split["test"]


def make_compute_metrics(tokenizer):
    bleu = evaluate.load("sacrebleu")

    def compute_metrics(eval_preds):
        preds, labels = eval_preds
        if isinstance(preds, tuple):
            preds = preds[0]

        preds = [
            [max(0, token) for token in pred]
            for pred in preds
        ]

        decoded_preds  = tokenizer.batch_decode(preds, skip_special_tokens=True)
        labels = [
            [(l if l != -100 else tokenizer.pad_token_id) for l in label]
            for label in labels
        ]
        decoded_labels = tokenizer.batch_decode(labels, skip_special_tokens=True)
        result = bleu.compute(
            predictions=decoded_preds,
            references=[[ref] for ref in decoded_labels],
        )
        return {"bleu": round(result["score"], 2)}

    return compute_metrics


def main():
    torch.cuda.empty_cache()  
    preprocessor             = ChittagongPreprocessor(DICT_PATH)
    model, tokenizer, device = build_model()
    df                       = load_and_preprocess_data(preprocessor)
    train_ds, val_ds         = tokenize(df, tokenizer)

    data_collator = DataCollatorForSeq2Seq(
        tokenizer, model=model, padding=True, label_pad_token_id=-100
    )

    args = Seq2SeqTrainingArguments(
    output_dir=SAVE_DIR,
    eval_strategy="epoch",
    save_strategy="epoch",
    learning_rate=LR,
    per_device_train_batch_size=BATCH_SIZE,
    per_device_eval_batch_size=1,
    gradient_accumulation_steps=GRAD_ACCUM,
    gradient_checkpointing=True,
    eval_accumulation_steps=1,
    num_train_epochs=EPOCHS,
    warmup_steps=WARMUP_STEPS,
    predict_with_generate=True,
    generation_max_length=MAX_TARGET_LEN,
    fp16=True,
    load_best_model_at_end=True,
    metric_for_best_model="bleu",
    greater_is_better=True,
    logging_steps=50,
    save_total_limit=2,
    report_to="none",
)
    

    trainer = Seq2SeqTrainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        processing_class=tokenizer,
        data_collator=data_collator,
        compute_metrics=make_compute_metrics(tokenizer),
        callbacks=[EarlyStoppingCallback(early_stopping_patience=3)],
    )

    print("Starting fine-tuning...")
    trainer.train(resume_from_checkpoint=False)
    trainer.save_model(SAVE_DIR)
    tokenizer.save_pretrained(SAVE_DIR)
    print(f"Model saved to {SAVE_DIR}/")


if __name__ == "__main__":
    main()