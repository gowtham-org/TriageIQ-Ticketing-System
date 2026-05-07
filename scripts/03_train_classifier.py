"""
STEP 3 — BERT ISSUE TYPE CLASSIFIER
=====================================
What this does:
- Trains a DistilBERT model to classify tickets into:
  Bug / Feature / Task / Incident
- Input: ticket description (text)
- Output: one of the 4 issue types

Why DistilBERT?
- It's a smaller, faster version of BERT (40% smaller, 60% faster)
- Still very accurate for text classification
- Trains on CPU in reasonable time (30-60 min for 10k rows)
- The labels come from our keyword-derived issue_type column (Step 1)

The model is saved to models/saved/classifier/
FastAPI loads it once at startup and runs inference on every new ticket.

Run this AFTER step 1.
"""

import pandas as pd
import numpy as np
import os
import json
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from sklearn.preprocessing import LabelEncoder
import torch
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from transformers import (
    DistilBertTokenizer,
    DistilBertForSequenceClassification,
    get_linear_schedule_with_warmup,
)

DATA_PATH = os.path.join(os.path.dirname(__file__), "../data/train_data.csv")
MODEL_DIR = os.path.join(os.path.dirname(__file__), "../models/saved/classifier")
os.makedirs(MODEL_DIR, exist_ok=True)

LABELS = ["Bug", "Feature", "Task", "Incident"]
MAX_LEN = 256      # max tokens per description — 256 is enough for most tickets
BATCH_SIZE = 16    # smaller batch = less RAM needed, works fine on CPU
EPOCHS = 3         # 3 epochs is enough for fine-tuning on this data
LR = 2e-5          # standard learning rate for BERT fine-tuning


# ── Dataset class ─────────────────────────────────────────────────────────────
class TicketDataset(Dataset):
    """
    PyTorch Dataset wrapping our ticket texts + labels.
    Tokenizes on the fly during training.
    """
    def __init__(self, texts, labels, tokenizer):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        enc = self.tokenizer(
            self.texts[idx],
            truncation=True,
            padding="max_length",
            max_length=MAX_LEN,
            return_tensors="pt",
        )
        return {
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "labels": torch.tensor(self.labels[idx], dtype=torch.long),
        }


def main():
    print("Loading training data...")
    df = pd.read_csv(DATA_PATH)
    df = df.dropna(subset=["description", "issue_type"])
    df = df[df["issue_type"].isin(LABELS)]
    print(f"  {len(df):,} rows | Label distribution:")
    print(df["issue_type"].value_counts().to_string())

    # ── Encode labels to integers ─────────────────────────────────────────────
    # BERT needs numbers, not strings
    label2id = {label: i for i, label in enumerate(LABELS)}
    id2label = {i: label for i, label in enumerate(LABELS)}
    df["label_id"] = df["issue_type"].map(label2id)

    # Save label mapping so inference knows what 0,1,2,3 means
    with open(os.path.join(MODEL_DIR, "label_map.json"), "w") as f:
        json.dump({"label2id": label2id, "id2label": id2label}, f)

    # ── Train/val split ────────────────────────────────────────────────────────
    texts = df["description"].astype(str).tolist()
    labels = df["label_id"].tolist()
    X_train, X_val, y_train, y_val = train_test_split(
        texts, labels, test_size=0.15, random_state=42, stratify=labels
    )
    print(f"\n  Train: {len(X_train):,} | Val: {len(X_val):,}")

    # ── Load tokenizer + model ────────────────────────────────────────────────
    print("\nLoading DistilBERT tokenizer and model...")
    tokenizer = DistilBertTokenizer.from_pretrained("distilbert-base-uncased")
    model = DistilBertForSequenceClassification.from_pretrained(
        "distilbert-base-uncased",
        num_labels=len(LABELS),
        id2label=id2label,
        label2id=label2id,
    )

    # ── DataLoaders ───────────────────────────────────────────────────────────
    train_dataset = TicketDataset(X_train, y_train, tokenizer)
    val_dataset = TicketDataset(X_val, y_val, tokenizer)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE)

    # ── Optimizer + scheduler ─────────────────────────────────────────────────
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  Training on: {device}")
    model.to(device)

    optimizer = AdamW(model.parameters(), lr=LR)
    total_steps = len(train_loader) * EPOCHS
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=total_steps // 10, num_training_steps=total_steps
    )

    # ── Training loop ─────────────────────────────────────────────────────────
    print("\nTraining...")
    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0
        for step, batch in enumerate(train_loader):
            optimizer.zero_grad()
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels_batch = batch["labels"].to(device)

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels_batch,
            )
            loss = outputs.loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            total_loss += loss.item()

            if (step + 1) % 50 == 0:
                print(f"  Epoch {epoch+1}/{EPOCHS} | Step {step+1}/{len(train_loader)} | Loss: {loss.item():.4f}")

        avg_loss = total_loss / len(train_loader)
        print(f"  Epoch {epoch+1} done | Avg loss: {avg_loss:.4f}")

        # ── Validation ────────────────────────────────────────────────────────
        model.eval()
        preds, true_labels = [], []
        with torch.no_grad():
            for batch in val_loader:
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                outputs = model(input_ids=input_ids, attention_mask=attention_mask)
                predicted = torch.argmax(outputs.logits, dim=1).cpu().numpy()
                preds.extend(predicted)
                true_labels.extend(batch["labels"].numpy())

        print(classification_report(true_labels, preds, target_names=LABELS))

    # ── Save model ────────────────────────────────────────────────────────────
    print(f"\nSaving model to {MODEL_DIR}...")
    model.save_pretrained(MODEL_DIR)
    tokenizer.save_pretrained(MODEL_DIR)
    print("Done! BERT classifier saved.")


if __name__ == "__main__":
    main()
