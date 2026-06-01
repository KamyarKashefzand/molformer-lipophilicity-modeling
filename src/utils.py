#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Common utilities for the NNTI Project.
Contains shared functions for data loading, model setup, and evaluation.
"""

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, DataCollatorWithPadding
from datasets import load_dataset
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import pandas as pd
import numpy as np
import random
import logging
import os
from typing import List, Dict, Union, Optional

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Constants
SEED = 42
MODEL_NAME = "ibm/MoLFormer-XL-both-10pct"
DATASET_PATH = "scikit-fingerprints/MoleculeNet_Lipophilicity"
MAX_LENGTH = 128
BATCH_SIZE = 16
LEARNING_RATE = 1e-5
NUM_EPOCHS = 20
PATIENCE = 3
N_SPLITS = 5

# Set random seeds for reproducibility
def set_random_seeds(seed: int = SEED):
    """Set random seeds for reproducibility across all libraries."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    logger.info(f"Random seeds set to {seed}")

def get_device() -> torch.device:
    """Get the appropriate device (GPU if available, else CPU)."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")
    return device

def load_data(
    source: str = 'huggingface',
    path_or_dataset_id: Optional[str] = None,
    csv_file: Optional[str] = None
) -> List[Dict]:
    """
    Load data from Hugging Face dataset or CSV file.

    Args:
        source: 'huggingface' or 'csv'
        path_or_dataset_id: Dataset ID for Hugging Face
        csv_file: Path to CSV file

    Returns:
        List of dictionaries with 'SMILES' and 'label' keys
    """
    if source == 'huggingface':
        if path_or_dataset_id is None:
            path_or_dataset_id = DATASET_PATH
        ds = load_dataset(path_or_dataset_id)["train"]
        data = [dict(example) for example in ds]
        logger.info(f"Loaded {len(data)} examples from Hugging Face dataset '{path_or_dataset_id}'")
    elif source == 'csv':
        if csv_file is None:
            raise ValueError("csv_file must be provided when source='csv'")
        df = pd.read_csv(csv_file)
        data = df.to_dict(orient="records")
        logger.info(f"Loaded {len(data)} examples from CSV file '{csv_file}'")
    else:
        raise ValueError("source must be either 'huggingface' or 'csv'")

    # Validate data structure
    for i, example in enumerate(data):
        if "SMILES" not in example or "label" not in example:
            raise KeyError(f"Example {i} missing required keys. Each example must have 'SMILES' and 'label'.")

    return data

class SMILESDataset(Dataset):
    """
    PyTorch Dataset for SMILES strings and regression targets.

    Pre-tokenizes data for efficient training.
    """

    def __init__(
        self,
        data: List[Dict],
        tokenizer: AutoTokenizer,
        max_length: int = MAX_LENGTH
    ):
        """
        Args:
            data: List of dicts with 'SMILES' and 'label' keys
            tokenizer: Hugging Face tokenizer
            max_length: Maximum sequence length
        """
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.preprocessed_data = []

        logger.info(f"Pre-tokenizing {len(data)} examples...")

        for item in data:
            encoding = self.tokenizer(
                item['SMILES'],
                truncation=True,
                padding='max_length',
                max_length=self.max_length,
                return_tensors='pt'
            )
            # Remove batch dimension
            encoding = {key: val.squeeze(0) for key, val in encoding.items()}
            # Add target
            encoding['labels'] = torch.tensor(item['label'], dtype=torch.float)
            self.preprocessed_data.append(encoding)

        logger.info(f"Pre-tokenized {len(self.preprocessed_data)} examples")

    def __len__(self) -> int:
        return len(self.preprocessed_data)

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        return self.preprocessed_data[index]

def create_data_loaders(
    train_data: List[Dict],
    val_data: List[Dict],
    tokenizer: AutoTokenizer,
    batch_size: int = BATCH_SIZE,
    max_length: int = MAX_LENGTH
) -> tuple:
    """
    Create DataLoaders for training and validation.

    Args:
        train_data: Training data
        val_data: Validation data
        tokenizer: Tokenizer
        batch_size: Batch size
        max_length: Maximum sequence length

    Returns:
        Tuple of (train_loader, val_loader)
    """
    train_dataset = SMILESDataset(train_data, tokenizer, max_length)
    val_dataset = SMILESDataset(val_data, tokenizer, max_length)

    data_collator = DataCollatorWithPadding(tokenizer)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=data_collator
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=data_collator
    )

    return train_loader, val_loader

def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray
) -> Dict[str, float]:
    """
    Compute regression metrics.

    Args:
        y_true: True values
        y_pred: Predicted values

    Returns:
        Dictionary with MSE, RMSE, MAE, R2
    """
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)

    return {
        'mse': mse,
        'rmse': rmse,
        'mae': mae,
        'r2': r2
    }

def save_model_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    loss: float,
    filepath: str
):
    """Save model checkpoint."""
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': loss
    }
    torch.save(checkpoint, filepath)
    logger.info(f"Checkpoint saved to {filepath}")

def load_model_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    filepath: str,
    device: torch.device
) -> int:
    """Load model checkpoint and return epoch."""
    checkpoint = torch.load(filepath, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    epoch = checkpoint['epoch']
    loss = checkpoint['loss']
    logger.info(f"Checkpoint loaded from {filepath} (epoch {epoch}, loss {loss:.4f})")
    return epoch