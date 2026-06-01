# Lipophilicity Modeling with Chemical Language Models

This project investigates molecular lipophilicity prediction from SMILES strings using IBM's MoLFormer chemical language model. The work explores multiple approaches for improving molecular property prediction, including supervised fine-tuning, masked language model adaptation, influence-based data selection, and parameter-efficient fine-tuning (PEFT).

The project was developed as part of a Natural Language Processing / Neural Networks course project and demonstrates the application of transformer-based language models to cheminformatics tasks.

---

## Project Highlights

* Fine-tuned IBM MoLFormer for molecular lipophilicity regression.
* Implemented a supervised baseline with k-fold cross-validation.
* Adapted MoLFormer through masked language model (MLM) pretraining on molecular SMILES data.
* Investigated influence-function-based external data selection.
* Compared multiple parameter-efficient fine-tuning approaches:

  * BitFit
  * LoRA
  * iA3
* Built a unified experiment runner for reproducible experiments.

---

## Why This Project Matters

Lipophilicity is a fundamental molecular property that influences absorption, distribution, metabolism, excretion, and toxicity (ADMET) in drug discovery.

Traditional machine learning approaches often rely on handcrafted molecular descriptors. Recent advances in chemical language models allow molecular structures to be represented directly from SMILES strings, enabling transfer learning and representation learning approaches similar to those used in natural language processing.

This project investigates how modern transformer-based models can improve molecular property prediction while reducing training costs through efficient fine-tuning and intelligent data selection.

---

## Repository Structure

```text
molformer-lipophilicity-modeling/
│
├── main.py
├── README.md
├── requirements.txt
│
├── data/
│   └── External-Dataset_for_Task2.csv
│
├── scripts/
│   ├── run.bat
│   └── run.sh
│
└── src/
    ├── task1/
    │   ├── supervised_baseline.py
    │   ├── molecular_mlm_pretraining.py
    │   └── mlm_regression_finetuning.py
    │
    ├── task2/
    │   └── influence_data_selection.py
    │
    ├── task3/
    │   └── data_selection_peft.py
    │
    └── utils.py
```

---

## Methods and Technologies

### Foundation Model

* IBM MoLFormer XL
* Pretrained transformer model for molecular representation learning

### Molecular Representation

* SMILES strings
* Tokenized using the MoLFormer tokenizer

### Machine Learning Approaches

* Supervised regression
* Masked language model adaptation
* Transfer learning
* Influence-function-based data selection
* Parameter-efficient fine-tuning

### Fine-Tuning Methods

* Full fine-tuning
* BitFit
* LoRA
* iA3

### Evaluation Metrics

* Mean Squared Error (MSE)
* Root Mean Squared Error (RMSE)
* Mean Absolute Error (MAE)
* Coefficient of Determination (R²)

### Libraries

* PyTorch
* Hugging Face Transformers
* Hugging Face Datasets
* Scikit-Learn
* NumPy
* Pandas
* tqdm

---

## Experiments

### Task 1 — Supervised Baseline

A regression head is attached to the pretrained MoLFormer encoder and trained directly on the Lipophilicity dataset.

File:

```text
src/task1/supervised_baseline.py
```

---

### Task 1 — MLM Adaptation

MoLFormer is first adapted to the target molecular domain through masked language modeling on SMILES strings.

File:

```text
src/task1/molecular_mlm_pretraining.py
```

---

### Task 1 — MLM-Based Regression

The MLM-adapted checkpoint is loaded and fine-tuned for lipophilicity prediction.

File:

```text
src/task1/mlm_regression_finetuning.py
```

---

### Task 2 — Influence-Based Data Selection

External molecules are evaluated using influence-function approximations.

The workflow:

1. Train a baseline model.
2. Estimate inverse Hessian-vector products (LiSSA approximation).
3. Score external molecules.
4. Select the most helpful samples.
5. Retrain using selected data.

File:

```text
src/task2/influence_data_selection.py
```

---

### Task 3 — Data Selection and PEFT

Different data-selection strategies are combined with parameter-efficient fine-tuning methods.

Data selection strategies:

* Random selection
* Entropy-based selection
* Diversity-based selection

PEFT methods:

* BitFit
* LoRA
* iA3

File:

```text
src/task3/data_selection_peft.py
```

---

## Installation

Python 3.10 or newer is recommended.

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## Datasets

Primary dataset:

```text
scikit-fingerprints/MoleculeNet_Lipophilicity
```

External dataset:

```text
data/External-Dataset_for_Task2.csv
```

---

## Running Experiments

Run from the repository root.

### Supervised Baseline

```bash
python main.py baseline
```

### MLM Adaptation

```bash
python main.py pretrain-mlm
```

### MLM Regression Fine-Tuning

```bash
python main.py finetune-mlm
```

### Influence-Based Data Selection

```bash
python main.py influence-selection
```

### PEFT Experiments

```bash
python main.py peft-experiments
```

### Full Pipeline

```bash
python main.py all
```

---

## Reproducibility

All experiments use fixed random seeds where applicable to improve reproducibility.

Generated checkpoints, influence scores, selected datasets, and intermediate outputs are written to a local `results/` directory during execution.

Large generated artifacts are intentionally excluded from GitHub to keep the repository lightweight and reproducible.

---

## Skills Demonstrated

* Deep Learning
* Transformers
* Transfer Learning
* Cheminformatics
* Molecular Representation Learning
* PyTorch Development
* Hugging Face Ecosystem
* Model Fine-Tuning
* Parameter-Efficient Fine-Tuning
* Scientific Programming
* Reproducible Research

---

## Author

**Kamyar Kashefzand**

