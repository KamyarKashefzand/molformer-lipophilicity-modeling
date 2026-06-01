#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Masked language-model adaptation for molecular SMILES.

The resulting checkpoint is used by the MLM-based regression and
parameter-efficient fine-tuning experiments.
"""

import os
import random
import logging
from pathlib import Path
import numpy as np
import pandas as pd
import torch

from torch.utils.data import Dataset, DataLoader
from tqdm.auto import tqdm
from datasets import load_dataset

from transformers import (
    AutoModelForMaskedLM,
    AutoTokenizer,
    DataCollatorForLanguageModeling,
)

# -------------------------------------------------------------------------
# Logging + Reproducibility
# -------------------------------------------------------------------------
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

SEED = 42
PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = PROJECT_ROOT / "results" / "task1"
DATASET_PATH = "scikit-fingerprints/MoleculeNet_Lipophilicity"
MODEL_NAME = "ibm/MoLFormer-XL-both-10pct"

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
logger.info(f"Using device: {device}")

# -------------------------------------------------------------------------
# 1) Data Loading
# -------------------------------------------------------------------------
def load_data(source="huggingface", path_or_dataset_id=None, csv_file=None):
    """
    Loads data from Hugging Face or CSV. 
    For MLM, we only need 'SMILES' in each record.
    """
    if source == "huggingface":
        ds = load_dataset(path_or_dataset_id)["train"]
        data = [dict(example) for example in ds]
        logger.info(f"Loaded {len(data)} examples from Hugging Face dataset '{path_or_dataset_id}'.")
    elif source == "csv":
        df = pd.read_csv(csv_file)
        data = df.to_dict(orient="records")
        logger.info(f"Loaded {len(data)} examples from CSV file '{csv_file}'.")
    else:
        raise ValueError("source must be either 'huggingface' or 'csv'.")

    return data

# -------------------------------------------------------------------------
# 2) Dataset for Unsupervised MLM
# -------------------------------------------------------------------------
class SMILESMLMDataset(Dataset):
    """
    For unsupervised MLM training: we only need 'SMILES'.
    """
    def __init__(self, data, tokenizer, max_length=128):
        self.tokenizer = tokenizer
        self.encodings = []
        for item in data:
            if "SMILES" not in item:
                raise KeyError("Each data example must have 'SMILES' for MLM.")
            encoding = tokenizer(
                item["SMILES"],
                truncation=True,
                padding="max_length",
                max_length=max_length,
                return_tensors="pt",
            )
            encoding = {k: v.squeeze(0) for k, v in encoding.items()}
            self.encodings.append(encoding)
        
        logger.info(f"Pre-tokenized {len(self.encodings)} SMILES for MLM.")

    def __len__(self):
        return len(self.encodings)

    def __getitem__(self, idx):
        return self.encodings[idx]

# -------------------------------------------------------------------------
# 3) Main: Train MLM and save best checkpoint
# -------------------------------------------------------------------------
def main_mlm_training(
    model_name=MODEL_NAME,
    max_length=128,
    batch_size=16,
    mlm_probability=0.15,
    learning_rate=1e-5,
    num_epochs=50,
    patience=3,
    best_model_path=RESULTS_DIR / "best_model_checkpoint.pt",
    best_tokenizer_path=RESULTS_DIR / "best_model_tokenizer"
):
    """
    Train a model with masked language modeling on SMILES data, saving the
    best checkpoint and tokenizer to disk.
    """
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    data_as_dicts = load_data(source="huggingface", path_or_dataset_id=DATASET_PATH)

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    model = AutoModelForMaskedLM.from_pretrained(model_name, trust_remote_code=True).to(device)

    # Create dataset & loader
    mlm_dataset = SMILESMLMDataset(data_as_dicts, tokenizer, max_length=max_length)
    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=True,
        mlm_probability=mlm_probability
    )

    loader = DataLoader(mlm_dataset, batch_size=batch_size, shuffle=True, collate_fn=data_collator)

    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    best_loss = float("inf")
    epochs_no_improve = 0

    for epoch in range(num_epochs):
        model.train()
        train_losses = []

        for batch in tqdm(loader, desc=f"[MLM] Epoch {epoch+1}"):
            optimizer.zero_grad()
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            loss = outputs.loss
            loss.backward()
            optimizer.step()
            train_losses.append(loss.item())

        avg_loss = np.mean(train_losses)
        logger.info(f"[MLM] Epoch {epoch+1} average loss: {avg_loss:.4f}")

        # Save if improved
        if avg_loss < best_loss:
            best_loss = avg_loss
            epochs_no_improve = 0
            torch.save(model.state_dict(), best_model_path)
            tokenizer.save_pretrained(best_tokenizer_path)
            logger.info(f"[MLM] Saved new best model at epoch {epoch+1} with avg_loss={best_loss:.4f}")
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                logger.info(f"[MLM] Early stopping triggered at epoch {epoch+1}")
                break

    logger.info(f"[MLM] Best final average loss: {best_loss:.4f}")
    logger.info(f"[MLM] Checkpoint saved to: {best_model_path}")
    logger.info(f"[MLM] Tokenizer saved to: {best_tokenizer_path}")

if __name__ == "__main__":
    main_mlm_training()
