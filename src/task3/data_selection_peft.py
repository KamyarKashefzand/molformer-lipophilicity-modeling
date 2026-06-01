#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Data selection and parameter-efficient fine-tuning experiments.

The script compares simple data-selection strategies with BitFit, LoRA, and iA3
fine-tuning on top of the MLM-adapted MoLFormer model.
"""

import argparse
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
TASK1_RESULTS_DIR = PROJECT_ROOT / "results" / "task1"
RESULTS_DIR = PROJECT_ROOT / "results" / "task3"
MLM_CHECKPOINT_PATH = TASK1_RESULTS_DIR / "best_model_checkpoint.pt"
MLM_TOKENIZER_PATH = TASK1_RESULTS_DIR / "best_model_tokenizer"

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_random_seeds(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_data(source="huggingface", path_or_dataset_id=DATASET_PATH, csv_file=None):
    if source == "huggingface":
        ds = load_dataset(path_or_dataset_id)["train"]
        data = [dict(example) for example in ds]
        logger.info("Loaded %d examples from %s", len(data), path_or_dataset_id)
    elif source == "csv":
        df = pd.read_csv(csv_file)
        data = df.to_dict(orient="records")
        logger.info("Loaded %d examples from %s", len(data), csv_file)
    else:
        raise ValueError("source must be 'huggingface' or 'csv'")

    for item in data:
        if "SMILES" not in item or "label" not in item:
            raise KeyError("Each data example must contain SMILES and label")
    return data


def subset_size(total, fraction):
    if not 0 < fraction <= 1:
        raise ValueError("fraction must be in the interval (0, 1]")
    return max(1, min(total, int(round(total * fraction))))


def select_random(data, fraction):
    rng = random.Random(SEED)
    data_list = list(data)
    rng.shuffle(data_list)
    return data_list[: subset_size(len(data_list), fraction)]


def select_entropy_proxy(data, fraction, bins=10):
    """Select a label-stratified subset as a practical entropy proxy."""
    target = subset_size(len(data), fraction)
    df = pd.DataFrame(data).copy()
    num_bins = min(bins, len(df))
    df["_bin"] = pd.qcut(df["label"], q=num_bins, duplicates="drop")

    selected = []
    groups = [group for _, group in df.groupby("_bin", observed=True)]
    per_group = max(1, target // max(len(groups), 1))

    for group in groups:
        selected.append(group.sample(n=min(per_group, len(group)), random_state=SEED))

    selected_df = pd.concat(selected) if selected else df.head(0)
    if len(selected_df) < target:
        remaining = df.drop(index=selected_df.index)
        fill = remaining.sample(n=target - len(selected_df), random_state=SEED)
        selected_df = pd.concat([selected_df, fill])

    return selected_df.drop(columns=["_bin"]).head(target).to_dict(orient="records")


def smiles_fingerprint(smiles, ngram=2):
    tokens = set(smiles)
    tokens.update(smiles[i : i + ngram] for i in range(max(0, len(smiles) - ngram + 1)))
    return tokens


def jaccard_distance(a, b):
    union = a | b
    if not union:
        return 0.0
    return 1.0 - (len(a & b) / len(union))


def select_diverse(data, fraction):
    """Greedy farthest-first selection using SMILES character n-gram sets."""
    data_list = list(data)
    target = subset_size(len(data_list), fraction)
    if target >= len(data_list):
        return data_list

    fingerprints = [smiles_fingerprint(item["SMILES"]) for item in data_list]
    selected = [int(np.argmax([len(fp) for fp in fingerprints]))]
    selected_mask = np.zeros(len(data_list), dtype=bool)
    selected_mask[selected[0]] = True
    min_distances = np.full(len(data_list), np.inf)

    while len(selected) < target:
        last_fp = fingerprints[selected[-1]]
        for idx, fp in enumerate(fingerprints):
            if selected_mask[idx]:
                continue
            min_distances[idx] = min(min_distances[idx], jaccard_distance(fp, last_fp))

        candidate_scores = np.where(selected_mask, -1.0, min_distances)
        next_idx = int(np.argmax(candidate_scores))
        selected.append(next_idx)
        selected_mask[next_idx] = True

    return [data_list[idx] for idx in selected]


def select_data(data, strategy="random", fraction=0.5):
    if strategy == "random":
        subset = select_random(data, fraction)
    elif strategy == "entropy":
        subset = select_entropy_proxy(data, fraction)
    elif strategy == "diversity":
        subset = select_diverse(data, fraction)
    else:
        raise ValueError(f"Unknown data selection strategy: {strategy}")

    logger.info("Data selection %s: using %d/%d samples", strategy, len(subset), len(data))
    return subset


class SMILESDataset(Dataset):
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
            encoding["labels"] = torch.tensor(float(item["label"]), dtype=torch.float)
            self.preprocessed_data.append(encoding)
        logger.info("Pre-tokenized %d SMILES", len(self.preprocessed_data))

    def __len__(self):
        return len(self.preprocessed_data)

    def __getitem__(self, idx):
        return self.preprocessed_data[idx]


class MLMWithRegressionHead(nn.Module):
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


def apply_bitfit(model):
    for name, param in model.named_parameters():
        param.requires_grad = ".bias" in name


class LoRALinear(nn.Module):
    def __init__(self, original_linear, rank=4, alpha=1.0):
        super().__init__()
        self.in_features = original_linear.in_features
        self.out_features = original_linear.out_features
        self.rank = rank
        self.alpha = alpha
        self.register_buffer("weight", original_linear.weight.detach().clone())
        if original_linear.bias is None:
            self.bias = None
        else:
            self.register_buffer("bias", original_linear.bias.detach().clone())

        self.A = nn.Parameter(torch.empty(rank, self.in_features))
        self.B = nn.Parameter(torch.empty(self.out_features, rank))
        nn.init.normal_(self.A, std=0.02)
        nn.init.zeros_(self.B)

    def forward(self, x):
        base_out = x @ self.weight.T
        lora_out = ((x @ self.A.T) @ self.B.T) * (self.alpha / self.rank)
        output = base_out + lora_out
        if self.bias is not None:
            output = output + self.bias
        return output


def apply_lora(model, rank=4, alpha=1.0):
    for param in model.parameters():
        param.requires_grad = False

    for name, module in list(model.named_children()):
        if isinstance(module, nn.Linear):
            setattr(model, name, LoRALinear(module, rank=rank, alpha=alpha))
        else:
            apply_lora(module, rank=rank, alpha=alpha)


def patch_linear_for_ia3(linear_module):
    if hasattr(linear_module, "ia3_scale"):
        return
    linear_module.register_parameter("ia3_scale", nn.Parameter(torch.ones(linear_module.out_features)))
    original_forward = linear_module.forward

    def forward_with_ia3(self, input_tensor):
        return original_forward(input_tensor) * self.ia3_scale

    linear_module.forward = forward_with_ia3.__get__(linear_module, type(linear_module))


def apply_ia3(model):
    for param in model.parameters():
        param.requires_grad = False
    for module in model.modules():
        if isinstance(module, nn.Linear):
            patch_linear_for_ia3(module)


def apply_finetuning_strategy(model, strategy):
    if strategy == "bitfit":
        apply_bitfit(model)
    elif strategy == "lora":
        apply_lora(model, rank=4, alpha=1.0)
    elif strategy == "ia3":
        apply_ia3(model)
    elif strategy == "full":
        for param in model.parameters():
            param.requires_grad = True
    else:
        raise ValueError(f"Unknown fine-tuning strategy: {strategy}")


def load_mlm_model(model_name, checkpoint_path):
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
    data_selection_strategy="random",
    finetuning_strategy="bitfit",
    fraction=0.5,
):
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

    selected_data = select_data(data_as_dicts, strategy=data_selection_strategy, fraction=fraction)
    effective_splits = min(n_splits, len(selected_data))
    if effective_splits < 2:
        raise ValueError("Need at least two samples for cross-validation")

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir, trust_remote_code=True)
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)
    kf = KFold(n_splits=effective_splits, shuffle=True, random_state=SEED)

    fold_results = []
    global_best_loss = float("inf")
    global_best_state = None

    for fold_idx, (train_idx, val_idx) in enumerate(kf.split(selected_data), start=1):
        train_data = [selected_data[i] for i in train_idx]
        val_data = [selected_data[i] for i in val_idx]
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
        apply_finetuning_strategy(mlm_model, finetuning_strategy)
        regression_model = MLMWithRegressionHead(mlm_model).to(device)
        trainable_count = sum(param.numel() for param in regression_model.parameters() if param.requires_grad)
        logger.info(
            "[%s/%s fold %d] Trainable parameters: %d",
            data_selection_strategy,
            finetuning_strategy,
            fold_idx,
            trainable_count,
        )

        optimizer = torch.optim.Adam(
            [param for param in regression_model.parameters() if param.requires_grad],
            lr=learning_rate,
        )
        criterion = nn.MSELoss()
        best_val_loss = float("inf")
        best_state = None
        epochs_no_improve = 0

        for epoch in range(1, num_epochs + 1):
            regression_model.train()
            train_losses = []
            for batch in tqdm(train_loader, desc=f"[Fold {fold_idx}] Train {epoch}"):
                optimizer.zero_grad()
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                labels = batch["labels"].to(device)
                preds = regression_model(input_ids=input_ids, attention_mask=attention_mask).view(-1)
                loss = criterion(preds, labels)
                loss.backward()
                optimizer.step()
                train_losses.append(loss.item())

            regression_model.eval()
            val_losses = []
            labels_all = []
            preds_all = []
            with torch.no_grad():
                for batch in tqdm(val_loader, desc=f"[Fold {fold_idx}] Val {epoch}"):
                    input_ids = batch["input_ids"].to(device)
                    attention_mask = batch["attention_mask"].to(device)
                    labels = batch["labels"].to(device)
                    preds = regression_model(input_ids=input_ids, attention_mask=attention_mask).view(-1)
                    val_losses.append(criterion(preds, labels).item())
                    labels_all.extend(labels.cpu().numpy().tolist())
                    preds_all.extend(preds.cpu().numpy().tolist())

            avg_train_loss = float(np.mean(train_losses))
            avg_val_loss = float(np.mean(val_losses))
            rmse = math.sqrt(mean_squared_error(labels_all, preds_all))
            mae = mean_absolute_error(labels_all, preds_all)
            r2 = r2_score(labels_all, preds_all)
            logger.info(
                "[%s/%s fold %d] epoch=%d train=%.4f val=%.4f rmse=%.4f mae=%.4f r2=%.4f",
                data_selection_strategy,
                finetuning_strategy,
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
                best_state = copy.deepcopy(regression_model.state_dict())
                epochs_no_improve = 0
            else:
                epochs_no_improve += 1
                if epochs_no_improve >= patience:
                    logger.info("[Fold %d] Early stopping at epoch %d", fold_idx, epoch)
                    break

        regression_model.load_state_dict(best_state)
        regression_model.eval()
        labels_all = []
        preds_all = []
        with torch.no_grad():
            for batch in val_loader:
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                labels = batch["labels"].to(device)
                preds = regression_model(input_ids=input_ids, attention_mask=attention_mask).view(-1)
                labels_all.extend(labels.cpu().numpy().tolist())
                preds_all.extend(preds.cpu().numpy().tolist())

        fold_mse = mean_squared_error(labels_all, preds_all)
        fold_result = {
            "mse": float(fold_mse),
            "rmse": float(math.sqrt(fold_mse)),
            "mae": float(mean_absolute_error(labels_all, preds_all)),
            "r2": float(r2_score(labels_all, preds_all)),
        }
        fold_results.append(fold_result)

        if best_val_loss < global_best_loss:
            global_best_loss = best_val_loss
            global_best_state = copy.deepcopy(best_state)

    summary = {
        "selection": data_selection_strategy,
        "finetuning": finetuning_strategy,
        "fraction": fraction,
        "num_samples": len(selected_data),
        "mse": float(np.mean([result["mse"] for result in fold_results])),
        "rmse": float(np.mean([result["rmse"] for result in fold_results])),
        "mae": float(np.mean([result["mae"] for result in fold_results])),
        "r2": float(np.mean([result["r2"] for result in fold_results])),
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    checkpoint_name = f"{data_selection_strategy}_{finetuning_strategy}_best_model.pt"
    torch.save(global_best_state, RESULTS_DIR / checkpoint_name)
    logger.info("Experiment summary: %s", summary)
    return summary


def parse_args():
    parser = argparse.ArgumentParser(description="Run data selection and PEFT experiments")
    parser.add_argument(
        "--data-strategies",
        nargs="+",
        default=["random", "entropy", "diversity"],
        choices=["random", "entropy", "diversity"],
    )
    parser.add_argument(
        "--finetune-strategies",
        nargs="+",
        default=["bitfit", "lora", "ia3"],
        choices=["bitfit", "lora", "ia3", "full"],
    )
    parser.add_argument("--fraction", type=float, default=0.5)
    parser.add_argument("--epochs", type=int, default=NUM_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--n-splits", type=int, default=N_SPLITS)
    parser.add_argument("--max-samples", type=int, default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    set_random_seeds(SEED)
    logger.info("Using device: %s", device)
    data_as_dicts = load_data()
    if args.max_samples is not None:
        data_as_dicts = data_as_dicts[: args.max_samples]

    summaries = []
    for data_strategy in args.data_strategies:
        for finetune_strategy in args.finetune_strategies:
            logger.info("Starting experiment: data=%s finetune=%s", data_strategy, finetune_strategy)
            summary = run_kfold_regression(
                data_as_dicts=data_as_dicts,
                n_splits=args.n_splits,
                batch_size=args.batch_size,
                num_epochs=args.epochs,
                data_selection_strategy=data_strategy,
                finetuning_strategy=finetune_strategy,
                fraction=args.fraction,
            )
            summaries.append(summary)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    results_df = pd.DataFrame(summaries)
    results_df.to_csv(RESULTS_DIR / "peft_experiment_results.csv", index=False)
    logger.info("PEFT experiment results:\n%s", results_df.to_string(index=False))


if __name__ == "__main__":
    main()
