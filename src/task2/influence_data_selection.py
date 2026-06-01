#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Influence-function-based external data selection.

The script trains a baseline regression model, estimates an inverse
Hessian-vector product with a LiSSA-style recurrence, scores the external
samples, and retrains with the selected helpful samples.
"""

import argparse
import copy
import logging
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from datasets import load_dataset
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm
from transformers import AutoModel, AutoTokenizer


SEED = 42
MODEL_NAME = "ibm/MoLFormer-XL-both-10pct"
DATASET_PATH = "scikit-fingerprints/MoleculeNet_Lipophilicity"
MAX_LENGTH = 128
BATCH_SIZE = 32
LEARNING_RATE = 2e-5
EPOCHS = 10
PATIENCE = 2
LISSA_ITERATIONS = 500
DAMPING = 0.1
REGULARIZATION = 1e-2
TOP_NEGATIVE = 100

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results" / "task2"
EXTERNAL_DATA_PATH = DATA_DIR / "External-Dataset_for_Task2.csv"

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def set_random_seeds(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Using device: %s", device)
    return device


class MoLFormerWithRegressionHead(nn.Module):
    """MoLFormer encoder with a linear regression head on the CLS token."""

    def __init__(self, base_model):
        super().__init__()
        self.base_model = base_model
        hidden_size = getattr(base_model.config, "hidden_size", 1024)
        self.regressor = nn.Linear(hidden_size, 1)

    def forward(self, input_ids, attention_mask=None, **kwargs):
        outputs = self.base_model(input_ids=input_ids, attention_mask=attention_mask, **kwargs)
        cls_token = outputs[0][:, 0, :]
        return self.regressor(cls_token)


class SMILESDataset(Dataset):
    """Fixed-length tokenized SMILES regression dataset."""

    def __init__(self, df, tokenizer, max_length=MAX_LENGTH):
        self.df = df.reset_index(drop=True)
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):
        row = self.df.iloc[index]
        encoding = self.tokenizer(
            row["SMILES"],
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt",
        )
        item = {key: value.squeeze(0) for key, value in encoding.items()}
        item["label"] = torch.tensor(float(row["label"]), dtype=torch.float)
        return item


def load_lipophilicity_data():
    dataset = load_dataset(DATASET_PATH, split="train")
    df = pd.DataFrame(dataset)
    if "SMILES" not in df.columns or "label" not in df.columns:
        raise KeyError("Lipophilicity data must contain SMILES and label columns")
    return df


def load_external_data(path):
    df = pd.read_csv(path)
    df = df.rename(columns={"Label": "label"})
    if "SMILES" not in df.columns or "label" not in df.columns:
        raise KeyError("External data must contain SMILES and Label/label columns")
    df["label"] = df["label"].astype(float)
    return df[["SMILES", "label"]]


def create_model(device):
    base_model = AutoModel.from_pretrained(MODEL_NAME, trust_remote_code=True)
    return MoLFormerWithRegressionHead(base_model).to(device)


def create_loader(df, tokenizer, batch_size=BATCH_SIZE, shuffle=False):
    dataset = SMILESDataset(df, tokenizer)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


def evaluate(model, loader, device):
    criterion = nn.MSELoss()
    model.eval()
    losses = []
    labels = []
    preds = []
    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            batch_labels = batch["label"].to(device)
            outputs = model(input_ids=input_ids, attention_mask=attention_mask).view(-1)
            losses.append(criterion(outputs, batch_labels).item())
            labels.extend(batch_labels.cpu().numpy().tolist())
            preds.extend(outputs.cpu().numpy().tolist())

    mse = mean_squared_error(labels, preds)
    return {
        "loss": float(np.mean(losses)),
        "mse": float(mse),
        "rmse": float(np.sqrt(mse)),
        "mae": float(mean_absolute_error(labels, preds)),
        "r2": float(r2_score(labels, preds)),
    }


def fine_tune_and_evaluate(
    model,
    train_loader,
    test_loader,
    device,
    epochs=EPOCHS,
    lr=LEARNING_RATE,
    patience=PATIENCE,
    save_model_path=None,
):
    criterion = nn.MSELoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    best_loss = float("inf")
    best_state = None
    epochs_no_improve = 0

    for epoch in range(1, epochs + 1):
        model.train()
        train_losses = []
        for batch in tqdm(train_loader, desc=f"Train epoch {epoch}"):
            optimizer.zero_grad()
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["label"].to(device)
            outputs = model(input_ids=input_ids, attention_mask=attention_mask).view(-1)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            train_losses.append(loss.item())

        metrics = evaluate(model, test_loader, device)
        logger.info(
            "Epoch %d: train_loss=%.6f test_loss=%.6f rmse=%.6f mae=%.6f r2=%.6f",
            epoch,
            float(np.mean(train_losses)),
            metrics["loss"],
            metrics["rmse"],
            metrics["mae"],
            metrics["r2"],
        )

        if metrics["loss"] < best_loss:
            best_loss = metrics["loss"]
            best_state = copy.deepcopy(model.state_dict())
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                logger.info("Early stopping at epoch %d", epoch)
                break

    if best_state is not None:
        model.load_state_dict(best_state)
        if save_model_path is not None:
            torch.save(best_state, save_model_path)
            logger.info("Saved best model to %s", save_model_path)

    return evaluate(model, test_loader, device)


def trainable_parameters(model):
    return [param for param in model.parameters() if param.requires_grad]


def flatten_grads(grads, params):
    flat_parts = []
    for grad, param in zip(grads, params):
        if grad is None:
            flat_parts.append(torch.zeros_like(param).reshape(-1))
        else:
            flat_parts.append(grad.reshape(-1))
    return torch.cat(flat_parts)


def batch_loss(model, batch, criterion, device):
    input_ids = batch["input_ids"].to(device)
    attention_mask = batch["attention_mask"].to(device)
    labels = batch["label"].to(device)
    outputs = model(input_ids=input_ids, attention_mask=attention_mask).view(-1)
    return criterion(outputs, labels)


def flat_gradient(model, batch, criterion, device, create_graph=False):
    params = trainable_parameters(model)
    loss = batch_loss(model, batch, criterion, device)
    grads = torch.autograd.grad(
        loss,
        params,
        create_graph=create_graph,
        retain_graph=create_graph,
        allow_unused=True,
    )
    return flatten_grads(grads, params)


def compute_test_gradient(model, test_loader, criterion, device):
    total_grad = None
    batches = 0
    model.eval()
    for batch in tqdm(test_loader, desc="Computing test gradient"):
        model.zero_grad(set_to_none=True)
        grad = flat_gradient(model, batch, criterion, device, create_graph=False).detach()
        total_grad = grad if total_grad is None else total_grad + grad
        batches += 1
    return total_grad / max(batches, 1)


def hessian_vector_product(model, batch, vector, criterion, device):
    params = trainable_parameters(model)
    loss = batch_loss(model, batch, criterion, device)
    first_grads = torch.autograd.grad(
        loss,
        params,
        create_graph=True,
        retain_graph=True,
        allow_unused=True,
    )
    flat_first_grads = flatten_grads(first_grads, params)
    grad_vector_product = torch.dot(flat_first_grads, vector)
    second_grads = torch.autograd.grad(
        grad_vector_product,
        params,
        retain_graph=False,
        allow_unused=True,
    )
    return flatten_grads(second_grads, params).detach()


def compute_lissa_ihvp(
    model,
    train_loader,
    test_loader,
    criterion,
    device,
    iterations=LISSA_ITERATIONS,
    damping=DAMPING,
    regularization=REGULARIZATION,
    scale=10.0,
):
    test_grad = compute_test_gradient(model, test_loader, criterion, device)
    estimate = test_grad.clone()
    train_iter = iter(train_loader)

    for _ in tqdm(range(iterations), desc="LiSSA iterations"):
        try:
            batch = next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader)
            batch = next(train_iter)

        hvp = hessian_vector_product(model, batch, estimate, criterion, device)
        hvp = hvp + regularization * estimate
        estimate = test_grad + (1.0 - damping) * estimate - hvp / scale
        estimate = estimate.detach()

    ihvp = estimate / scale
    norm = torch.norm(ihvp)
    if norm > 0:
        ihvp = ihvp / norm
    logger.info("IHVP norm after normalization: %.6f", torch.norm(ihvp).item())
    return ihvp


def compute_external_influence_scores(model, external_loader, criterion, ihvp, device):
    model.eval()
    scores = []
    for batch in tqdm(external_loader, desc="Scoring external samples"):
        batch_size = batch["input_ids"].shape[0]
        for idx in range(batch_size):
            sample = {
                key: value[idx].unsqueeze(0) if torch.is_tensor(value) else value
                for key, value in batch.items()
            }
            model.zero_grad(set_to_none=True)
            sample_grad = flat_gradient(model, sample, criterion, device, create_graph=False).detach()
            scores.append(float(-torch.dot(sample_grad, ihvp.to(sample_grad.device)).item()))
    return np.array(scores, dtype=np.float64)


def parse_args():
    parser = argparse.ArgumentParser(description="Run influence-based external data selection")
    parser.add_argument("--external-data", type=Path, default=EXTERNAL_DATA_PATH)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--patience", type=int, default=PATIENCE)
    parser.add_argument("--lissa-iterations", type=int, default=LISSA_ITERATIONS)
    parser.add_argument("--top-negative", type=int, default=TOP_NEGATIVE)
    parser.add_argument("--max-external-samples", type=int, default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    set_random_seeds(SEED)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    device = get_device()

    logger.info("Loading tokenizer")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)

    logger.info("Loading datasets")
    full_df = load_lipophilicity_data()
    train_df, test_df = train_test_split(full_df, test_size=0.2, random_state=SEED)
    external_df = load_external_data(args.external_data)
    if args.max_external_samples is not None:
        external_df = external_df.head(args.max_external_samples)

    train_loader = create_loader(train_df, tokenizer, batch_size=args.batch_size, shuffle=True)
    train_loader_no_shuffle = create_loader(train_df, tokenizer, batch_size=args.batch_size, shuffle=False)
    test_loader = create_loader(test_df, tokenizer, batch_size=args.batch_size, shuffle=False)
    external_loader = create_loader(external_df, tokenizer, batch_size=args.batch_size, shuffle=False)

    logger.info("Training baseline model")
    baseline_model = create_model(device)
    baseline_metrics = fine_tune_and_evaluate(
        baseline_model,
        train_loader,
        test_loader,
        device,
        epochs=args.epochs,
        patience=args.patience,
        save_model_path=RESULTS_DIR / "baseline_model.pt",
    )

    criterion = nn.MSELoss()
    ihvp = compute_lissa_ihvp(
        baseline_model,
        train_loader_no_shuffle,
        test_loader,
        criterion,
        device,
        iterations=args.lissa_iterations,
    )
    torch.save(ihvp.cpu(), RESULTS_DIR / "ihvp_lissa.pt")

    influence_scores = compute_external_influence_scores(
        baseline_model,
        external_loader,
        criterion,
        ihvp,
        device,
    )
    torch.save(influence_scores, RESULTS_DIR / "external_influence_scores.pt")

    scored_external_df = external_df.copy()
    scored_external_df["influence_score"] = influence_scores
    scored_external_df.to_csv(RESULTS_DIR / "external_influence_scores.csv", index=False)

    selected_count = min(args.top_negative, len(scored_external_df))
    selected_indices = np.argsort(influence_scores)[:selected_count]
    selected_external_df = external_df.iloc[selected_indices].copy()
    updated_train_df = pd.concat([train_df, selected_external_df], ignore_index=True)
    updated_train_df.to_csv(RESULTS_DIR / "updated_lipophilicity_dataset.csv", index=False)

    logger.info("Selected %d external samples", selected_count)
    logger.info(
        "Influence score stats: min=%.6f max=%.6f mean=%.6f std=%.6f",
        float(influence_scores.min()),
        float(influence_scores.max()),
        float(influence_scores.mean()),
        float(influence_scores.std()),
    )

    updated_loader = create_loader(updated_train_df, tokenizer, batch_size=args.batch_size, shuffle=True)

    logger.info("Fine-tuning the baseline model further with selected external samples")
    continued_metrics = fine_tune_and_evaluate(
        baseline_model,
        updated_loader,
        test_loader,
        device,
        epochs=args.epochs,
        patience=args.patience,
        save_model_path=RESULTS_DIR / "fine_tuned_continued_model.pt",
    )

    logger.info("Training a fresh model with train + selected external samples")
    fresh_model = create_model(device)
    fresh_metrics = fine_tune_and_evaluate(
        fresh_model,
        updated_loader,
        test_loader,
        device,
        epochs=args.epochs,
        patience=args.patience,
        save_model_path=RESULTS_DIR / "fine_tuned_fresh_model.pt",
    )

    summary = pd.DataFrame(
        [
            {"method": "baseline", **baseline_metrics},
            {"method": "continued_with_selected_external", **continued_metrics},
            {"method": "fresh_with_selected_external", **fresh_metrics},
        ]
    )
    summary.to_csv(RESULTS_DIR / "influence_selection_metrics.csv", index=False)
    logger.info("Influence selection metrics:\n%s", summary.to_string(index=False))


if __name__ == "__main__":
    main()
