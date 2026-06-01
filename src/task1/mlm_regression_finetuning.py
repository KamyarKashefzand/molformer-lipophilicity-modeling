#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Supervised lipophilicity regression with the MLM-adapted MoLFormer model.

Run `python main.py pretrain-mlm` first. That command writes the checkpoint and
tokenizer used here.
"""

import copy
import logging
import math
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from datasets import load_dataset
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm
from transformers import AutoModelForMaskedLM, AutoTokenizer, DataCollatorWithPadding


SEED = 42
MODEL_NAME = "ibm/MoLFormer-XL-both-10pct"
DATASET_PATH = "scikit-fingerprints/MoleculeNet_Lipophilicity"
MAX_LENGTH = 128
BATCH_SIZE = 16
NUM_EPOCHS = 20
PATIENCE = 3
LEARNING_RATE = 1e-5
N_SPLITS = 5

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = PROJECT_ROOT / "results" / "task1"
MLM_CHECKPOINT_PATH = RESULTS_DIR / "best_model_checkpoint.pt"
MLM_TOKENIZER_PATH = RESULTS_DIR / "best_model_tokenizer"
SUPERVISED_CHECKPOINT_PATH = RESULTS_DIR / "best_supervised_model.pt"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_random_seeds(seed=SEED):
    """Set random seeds for reproducible experiments."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def load_data(source="huggingface", path_or_dataset_id=None, csv_file=None):
    """Load data from Hugging Face or CSV and validate the expected columns."""
    if source == "huggingface":
        ds = load_dataset(path_or_dataset_id)["train"]
        data = [dict(example) for example in ds]
        logger.info("Loaded %d examples from %s", len(data), path_or_dataset_id)
    elif source == "csv":
        df = pd.read_csv(csv_file)
        data = df.to_dict(orient="records")
        logger.info("Loaded %d examples from %s", len(data), csv_file)
    else:
        raise ValueError("source must be either 'huggingface' or 'csv'")

    for example in data:
        if "SMILES" not in example or "label" not in example:
            raise KeyError("Each example must contain 'SMILES' and 'label'")
    return data


class SMILESDataset(Dataset):
    """Tokenized SMILES regression dataset."""

    def __init__(self, data, tokenizer, max_length=MAX_LENGTH):
        self.preprocessed_data = []
        for item in data:
            encoding = tokenizer(
                item["SMILES"],
                truncation=True,
                padding="max_length",
                max_length=max_length,
                return_tensors="pt",
            )
            encoding = {key: value.squeeze(0) for key, value in encoding.items()}
            encoding["labels"] = torch.tensor(item["label"], dtype=torch.float)
            self.preprocessed_data.append(encoding)
        logger.info("Pre-tokenized %d examples", len(self.preprocessed_data))

    def __len__(self):
        return len(self.preprocessed_data)

    def __getitem__(self, index):
        return self.preprocessed_data[index]


class MLMWithRegressionHead(nn.Module):
    """Regression head on the CLS representation of the MLM base encoder."""

    def __init__(self, mlm_model):
        super().__init__()
        self.mlm_model = mlm_model
        hidden_size = getattr(mlm_model.config, "hidden_size", 1024)
        self.regressor = nn.Linear(hidden_size, 1)

    def forward(self, input_ids, attention_mask=None, **kwargs):
        encoder_outputs = self.mlm_model.base_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            **kwargs,
        )
        cls_token = encoder_outputs[0][:, 0, :]
        return self.regressor(cls_token)


def load_mlm_model(model_name, checkpoint_path):
    """Load the base MLM checkpoint and apply the unsupervised state dict."""
    mlm_model = AutoModelForMaskedLM.from_pretrained(model_name, trust_remote_code=True)
    state_dict = torch.load(checkpoint_path, map_location=device)
    mlm_model.load_state_dict(state_dict, strict=False)
    return mlm_model


def run_kfold_regression(
    data_as_dicts,
    mlm_checkpoint_path=MLM_CHECKPOINT_PATH,
    tokenizer_dir=MLM_TOKENIZER_PATH,
    model_name=MODEL_NAME,
    n_splits=N_SPLITS,
    max_length=MAX_LENGTH,
    batch_size=BATCH_SIZE,
    num_epochs=NUM_EPOCHS,
    patience=PATIENCE,
    learning_rate=LEARNING_RATE,
):
    """Fine-tune the MLM encoder for regression with k-fold validation."""
    if not Path(mlm_checkpoint_path).exists():
        raise FileNotFoundError(
            f"MLM checkpoint not found: {mlm_checkpoint_path}. "
            "Run `python main.py pretrain-mlm` first."
        )
    if not Path(tokenizer_dir).is_dir():
        raise FileNotFoundError(
            f"Tokenizer directory not found: {tokenizer_dir}. "
            "Run `python main.py pretrain-mlm` first."
        )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir, trust_remote_code=True)
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=SEED)

    fold_results = []
    global_best_val_loss = float("inf")
    global_best_state = None
    global_best_fold = None

    for fold_idx, (train_idx, val_idx) in enumerate(kf.split(data_as_dicts), start=1):
        logger.info("--- Fold %d/%d ---", fold_idx, n_splits)

        train_data = [data_as_dicts[i] for i in train_idx]
        val_data = [data_as_dicts[i] for i in val_idx]
        train_dataset = SMILESDataset(train_data, tokenizer, max_length=max_length)
        val_dataset = SMILESDataset(val_data, tokenizer, max_length=max_length)
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            collate_fn=data_collator,
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            collate_fn=data_collator,
        )

        mlm_model = load_mlm_model(model_name, mlm_checkpoint_path)
        regression_model = MLMWithRegressionHead(mlm_model).to(device)
        optimizer = torch.optim.Adam(regression_model.parameters(), lr=learning_rate)
        criterion = nn.MSELoss()

        best_val_loss = float("inf")
        best_model_state = None
        epochs_no_improve = 0

        for epoch in range(1, num_epochs + 1):
            regression_model.train()
            train_losses = []
            for batch in tqdm(train_loader, desc=f"[Fold {fold_idx}] Train {epoch}"):
                optimizer.zero_grad()
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                labels = batch["labels"].to(device)

                preds = regression_model(input_ids=input_ids, attention_mask=attention_mask)
                loss = criterion(preds.view(-1), labels)
                loss.backward()
                optimizer.step()
                train_losses.append(loss.item())

            regression_model.eval()
            val_losses = []
            all_preds = []
            all_labels = []
            with torch.no_grad():
                for batch in tqdm(val_loader, desc=f"[Fold {fold_idx}] Val {epoch}"):
                    input_ids = batch["input_ids"].to(device)
                    attention_mask = batch["attention_mask"].to(device)
                    labels = batch["labels"].to(device)

                    preds = regression_model(input_ids=input_ids, attention_mask=attention_mask)
                    loss = criterion(preds.view(-1), labels)
                    val_losses.append(loss.item())
                    all_preds.extend(preds.view(-1).cpu().numpy().tolist())
                    all_labels.extend(labels.cpu().numpy().tolist())

            avg_train_loss = float(np.mean(train_losses))
            avg_val_loss = float(np.mean(val_losses))
            rmse = math.sqrt(mean_squared_error(all_labels, all_preds))
            mae = mean_absolute_error(all_labels, all_preds)
            r2 = r2_score(all_labels, all_preds)

            logger.info(
                "[Fold %d] Epoch %d: train=%.4f val=%.4f rmse=%.4f mae=%.4f r2=%.4f",
                fold_idx,
                epoch,
                avg_train_loss,
                avg_val_loss,
                rmse,
                mae,
                r2,
            )

            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                best_model_state = copy.deepcopy(regression_model.state_dict())
                epochs_no_improve = 0
            else:
                epochs_no_improve += 1
                if epochs_no_improve >= patience:
                    logger.info("[Fold %d] Early stopping at epoch %d", fold_idx, epoch)
                    break

        regression_model.load_state_dict(best_model_state)
        regression_model.eval()
        all_preds = []
        all_labels = []
        with torch.no_grad():
            for batch in val_loader:
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                labels = batch["labels"].to(device)
                preds = regression_model(input_ids=input_ids, attention_mask=attention_mask)
                all_preds.extend(preds.view(-1).cpu().numpy().tolist())
                all_labels.extend(labels.cpu().numpy().tolist())

        fold_mse = mean_squared_error(all_labels, all_preds)
        fold_result = {
            "mse": fold_mse,
            "rmse": math.sqrt(fold_mse),
            "mae": mean_absolute_error(all_labels, all_preds),
            "r2": r2_score(all_labels, all_preds),
        }
        fold_results.append(fold_result)
        logger.info("[Fold %d] Final metrics: %s", fold_idx, fold_result)

        if best_val_loss < global_best_val_loss:
            global_best_val_loss = best_val_loss
            global_best_state = copy.deepcopy(best_model_state)
            global_best_fold = fold_idx

    torch.save(global_best_state, SUPERVISED_CHECKPOINT_PATH)
    logger.info(
        "Best supervised model from fold %s saved to %s",
        global_best_fold,
        SUPERVISED_CHECKPOINT_PATH,
    )

    summary = {
        metric: float(np.mean([result[metric] for result in fold_results]))
        for metric in ["mse", "rmse", "mae", "r2"]
    }
    logger.info("Cross-validation summary: %s", summary)
    return summary


def main():
    set_random_seeds(SEED)
    logger.info("Using device: %s", device)
    data_as_dicts = load_data(source="huggingface", path_or_dataset_id=DATASET_PATH)
    run_kfold_regression(data_as_dicts=data_as_dicts)


if __name__ == "__main__":
    main()
