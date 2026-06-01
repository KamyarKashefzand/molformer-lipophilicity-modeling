#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Supervised MoLFormer baseline for lipophilicity regression.

This experiment loads the Lipophilicity dataset, attaches a regression head to
the pretrained MoLFormer encoder, and evaluates the model with k-fold
cross-validation.
"""

# ---------------------------
# Imports, reproducibility, logging, and device setup
# ---------------------------
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer, DataCollatorWithPadding
from datasets import load_dataset
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import pandas as pd
import numpy as np
from tqdm.auto import tqdm
import random
import logging
import os
import copy
from pathlib import Path

# Configure logging to display INFO-level messages
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Set random seeds for reproducibility
random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(42)

# Set device to GPU if available, else CPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
logger.info(f"Using device: {device}")

def load_data(source='huggingface', path_or_dataset_id=None, csv_file=None):
    """
    Load data from a Hugging Face dataset or a CSV file.
    
    Args:
        source (str): 'huggingface' or 'csv'.
        path_or_dataset_id (str): For Hugging Face, the dataset id (e.g., "scikit-fingerprints/MoleculeNet_Lipophilicity").
        csv_file (str): For CSV source, the path to the CSV file.
    
    Returns:
        List[Dict]: A list of dictionaries, each containing "SMILES" and "label" keys.
    """
    if source == 'huggingface':
        ds = load_dataset(path_or_dataset_id)["train"]
        data = [dict(example) for example in ds]
        logger.info(f"Loaded {len(data)} examples from Hugging Face dataset '{path_or_dataset_id}'.")
    elif source == 'csv':
        df = pd.read_csv(csv_file)
        data = df.to_dict(orient="records")
        logger.info(f"Loaded {len(data)} examples from CSV file '{csv_file}'.")
    else:
        raise ValueError("source must be either 'huggingface' or 'csv'.")
    
    # Check that each example has the required keys
    for example in data:
        if "SMILES" not in example or "label" not in example:
            raise KeyError("Each data example must have 'SMILES' and 'label' keys.")
    return data

# Example usage: load data from Hugging Face dataset
DATASET_PATH = "scikit-fingerprints/MoleculeNet_Lipophilicity"
PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = PROJECT_ROOT / "results" / "task1"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
data_as_dicts = load_data(source='huggingface', path_or_dataset_id=DATASET_PATH)
# Alternatively, load data from a CSV file:
# data_as_dicts = load_data(source='csv', csv_file="path/to/your/file.csv")

# ---------------------------
# 3) Define a Pre-tokenized Dataset Class
# ---------------------------
class SMILESDataset(Dataset):
    def __init__(self, data, tokenizer, max_length=128):
        """
        Pre-tokenizes SMILES strings from the data.
        
        Args:
            data (List[Dict]): List of dictionaries with keys "SMILES" and "label".
            tokenizer (AutoTokenizer): Hugging Face tokenizer.
            max_length (int): Maximum sequence length for tokenization.
            
        receives each data example (which includes "SMILES" and sometimes "label") and uses 
        the tokenizer to produce input_ids, attention_mask, etc.
        """
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.preprocessed_data = []
        
        # Pre-tokenize every example once to save processing time later
        for item in data:
            encoding = self.tokenizer(
                item['SMILES'],
                truncation=True,
                padding='max_length',
                max_length=self.max_length,
                return_tensors='pt'
            )
            # Remove extra batch dimension
            encoding = {key: val.squeeze(0) for key, val in encoding.items()}
            # Add the target label as a tensor
            encoding['labels'] = torch.tensor(item['label'], dtype=torch.float)
            self.preprocessed_data.append(encoding)
        logger.info(f"Pre-tokenized {len(self.preprocessed_data)} examples.")
    
    def __len__(self):
        return len(self.preprocessed_data)
    
    def __getitem__(self, index):
        return self.preprocessed_data[index]

# ---------------------------
# 4) Define the Regression Model with CLS Pooling
# ---------------------------
class MoLFormerWithRegressionHead(nn.Module):
    def __init__(self, base_model):
        """
        A regression model that wraps a pre-trained language model and adds a regression head.
        Uses CLS pooling (first token's representation) for prediction.
        """
        super(MoLFormerWithRegressionHead, self).__init__()
        self.base_model = base_model
        hidden_size = (
            self.base_model.config.hidden_size
            if hasattr(self.base_model, "config") and hasattr(self.base_model.config, "hidden_size")
            else 1024
        )
        self.regressor = nn.Linear(hidden_size, 1)
    
    def forward(self, input_ids, attention_mask=None, **kwargs):
        # Pass inputs through the base model
        outputs = self.base_model(input_ids=input_ids, attention_mask=attention_mask, **kwargs)
        last_hidden_state = outputs[0]  # Shape: (batch_size, seq_len, hidden_size)
        # CLS pooling: select the representation of the first token
        pooled = last_hidden_state[:, 0, :]  # Shape: (batch_size, hidden_size)
        out = self.regressor(pooled)         # Shape: (batch_size, 1)
        return out

# ---------------------------
# 5) Set Up Training Parameters
# ---------------------------
MODEL_NAME = "ibm/MoLFormer-XL-both-10pct"  # Pre-trained model identifier
max_length = 128            # Maximum token length for SMILES strings
batch_size = 16             # Batch size for training
num_epochs = 20             # Maximum epochs per fold
patience = 3                # Early stopping patience (epochs with no improvement)
learning_rate = 1e-5        # Learning rate for optimizer
n_splits = 5                # Number of folds for cross-validation

# ---------------------------
# 6) Initialize Tokenizer 
# ---------------------------
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
logger.info("Tokenizer initialized from the pretrained model.")

# ---------------------------
# 7) Create a Data Collator for Dynamic Padding
# ---------------------------
data_collator = DataCollatorWithPadding(tokenizer)
logger.info("Data collator for dynamic padding created.")

# ---------------------------
# 8) K-Fold Cross Validation Training Loop with Fresh Re-Initialization Each Fold
# ---------------------------
from sklearn.model_selection import KFold

kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
fold_results = []  # List to store results for each fold

for fold, (train_index, val_index) in enumerate(kf.split(data_as_dicts)):
    logger.info(f"\n--- Fold {fold+1}/{n_splits} ---")

    # Split data for this fold into training and validation sets
    train_data = [data_as_dicts[i] for i in train_index]
    val_data = [data_as_dicts[i] for i in val_index]
    
    # Create pre-tokenized datasets for training and validation
    train_dataset = SMILESDataset(train_data, tokenizer, max_length=max_length)
    val_dataset = SMILESDataset(val_data, tokenizer, max_length=max_length)
    
    # Create DataLoaders with dynamic padding using the data collator
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, collate_fn=data_collator)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, collate_fn=data_collator)
    
    # -------------------------
    # Re-initialize the base model from the pretrained checkpoint for each fold.
    # -------------------------
    base_model_fold = AutoModel.from_pretrained(MODEL_NAME, trust_remote_code=True)
    logger.info(f"Initialized a fresh base model for Fold {fold+1} from {MODEL_NAME}.")

    # Wrap the fresh base model in a regression head
    model = MoLFormerWithRegressionHead(base_model_fold).to(device)
    
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    criterion = nn.MSELoss()
    
    best_val_loss = float('inf')
    epochs_no_improve = 0
    best_model_state = None
    
    # Training loop for current fold with early stopping
    for epoch in range(num_epochs):
        model.train()
        train_losses = []
        for batch in tqdm(train_loader, desc=f"Training Epoch {epoch+1} (Fold {fold+1})"):
            optimizer.zero_grad()  # Clear gradients
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)
            
            # Forward pass
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            loss = criterion(outputs.squeeze(), labels)
            loss.backward()
            optimizer.step()
            train_losses.append(loss.item())
        
        avg_train_loss = np.mean(train_losses)
        
        # Validation phase
        model.eval()
        val_losses = []
        all_preds = []
        all_labels = []
        with torch.no_grad():
            for batch in tqdm(val_loader, desc=f"Validation Epoch {epoch+1} (Fold {fold+1})"):
                input_ids = batch['input_ids'].to(device)
                attention_mask = batch['attention_mask'].to(device)
                labels = batch['labels'].to(device)
                
                outputs = model(input_ids=input_ids, attention_mask=attention_mask)
                loss = criterion(outputs.squeeze(), labels)
                val_losses.append(loss.item())
                
                # Collect predictions and true labels for metric calculations
                all_preds.extend(outputs.squeeze().cpu().numpy().tolist())
                all_labels.extend(labels.cpu().numpy().tolist())
        
        avg_val_loss = np.mean(val_losses)
        rmse = np.sqrt(mean_squared_error(all_labels, all_preds))
        mae = mean_absolute_error(all_labels, all_preds)
        r2 = r2_score(all_labels, all_preds)
        
        logger.info(f"Epoch {epoch+1}: "
                    f"Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f} | "
                    f"RMSE: {rmse:.4f} | MAE: {mae:.4f} | R2: {r2:.4f}")
        
        # Check for early stopping: if validation loss does not improve, increment counter
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            epochs_no_improve = 0
            best_model_state = copy.deepcopy(model.state_dict())
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                logger.info(f"Early stopping triggered at epoch {epoch+1} (no improvement for {patience} epochs).")
                break
    
    # Load best model state for the fold and perform final evaluation on the validation set
    model.load_state_dict(best_model_state)
    model.eval()
    all_preds = []
    all_labels = []
    with torch.no_grad():
        for batch in tqdm(val_loader, desc=f"Final Evaluation Fold {fold+1}"):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            all_preds.extend(outputs.squeeze().cpu().numpy().tolist())
            all_labels.extend(labels.cpu().numpy().tolist())
    
    # Compute metrics for this fold
    fold_mse = mean_squared_error(all_labels, all_preds)
    fold_rmse = np.sqrt(fold_mse)
    fold_mae = mean_absolute_error(all_labels, all_preds)
    fold_r2 = r2_score(all_labels, all_preds)
    
    logger.info(f"Fold {fold+1} Final Metrics: "
                f"MSE: {fold_mse:.4f}, RMSE: {fold_rmse:.4f}, "
                f"MAE: {fold_mae:.4f}, R2: {fold_r2:.4f}")
    
    fold_results.append({
        "mse": fold_mse,
        "rmse": fold_rmse,
        "mae": fold_mae,
        "r2": fold_r2
    })

# ---------------------------
# 9) Compute Average Metrics Across All Folds and Log Final Results
# ---------------------------
avg_mse = np.mean([res["mse"] for res in fold_results])
avg_rmse = np.mean([res["rmse"] for res in fold_results])
avg_mae = np.mean([res["mae"] for res in fold_results])
avg_r2 = np.mean([res["r2"] for res in fold_results])

torch.save(model.state_dict(), RESULTS_DIR / "version1_last_model.pt")

logger.info("\n--- Cross Validation Results ---")
logger.info(f"Average MSE: {avg_mse:.4f}")
logger.info(f"Average RMSE: {avg_rmse:.4f}")
logger.info(f"Average MAE: {avg_mae:.4f}")
logger.info(f"Average R2: {avg_r2:.4f}")

# End of Script
