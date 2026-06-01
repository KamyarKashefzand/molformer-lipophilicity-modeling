# Lipophilicity Modeling with Chemical Language Models

This repository studies molecular lipophilicity prediction from SMILES strings
using IBM's MoLFormer chemical language model. It includes supervised
regression, masked-language-model adaptation, influence-based data selection,
and parameter-efficient fine-tuning experiments.

## Project Structure

```text
molformer-lipophilicity-modeling/
|-- main.py
|-- data/
|   `-- External-Dataset_for_Task2.csv
|-- scripts/
|   |-- run.bat
|   `-- run.sh
|-- src/
|   |-- task1/
|   |   |-- supervised_baseline.py
|   |   |-- molecular_mlm_pretraining.py
|   |   `-- mlm_regression_finetuning.py
|   |-- task2/
|   |   `-- influence_data_selection.py
|   |-- task3/
|   |   `-- data_selection_peft.py
|   `-- utils.py
|-- requirements.txt
`-- README.md
```

The `task1`, `task2`, and `task3` directories preserve the original assignment
grouping, while the Python files use descriptive names so the repository reads
like a standalone project. Report files and generated results are intentionally
not included in the repository.

## Experiments

`supervised_baseline.py` trains MoLFormer directly for lipophilicity regression
with a regression head on the CLS representation.

`molecular_mlm_pretraining.py` adapts MoLFormer to the Lipophilicity SMILES
distribution using masked language modeling and saves the adapted checkpoint.

`mlm_regression_finetuning.py` loads the MLM-adapted checkpoint and fine-tunes it
for supervised lipophilicity regression.

`influence_data_selection.py` estimates influence scores for external molecules,
selects helpful samples, and compares retraining with the selected data against
the baseline.

`data_selection_peft.py` compares data-selection strategies with BitFit, LoRA,
and iA3 parameter-efficient fine-tuning.

## Setup

Python 3.10 or newer is recommended.

```bash
pip install -r requirements.txt
```

The scripts download the target dataset from Hugging Face:

```text
scikit-fingerprints/MoleculeNet_Lipophilicity
```

The base model is:

```text
ibm/MoLFormer-XL-both-10pct
```

## Running

Run commands from the repository root.

```bash
python main.py baseline
python main.py pretrain-mlm
python main.py finetune-mlm
python main.py influence-selection
python main.py peft-experiments
```

The full pipeline can be launched with:

```bash
python main.py all
```

Convenience shell scripts are also available:

```bash
# Linux/macOS
./scripts/run.sh baseline
./scripts/run.sh pretrain-mlm
./scripts/run.sh finetune-mlm
./scripts/run.sh influence-selection
./scripts/run.sh peft-experiments

# Windows
scripts\run.bat baseline
scripts\run.bat pretrain-mlm
scripts\run.bat finetune-mlm
scripts\run.bat influence-selection
scripts\run.bat peft-experiments
```

Additional arguments are passed through to single experiments. For example:

```bash
python main.py influence-selection --top-negative 50 --lissa-iterations 100
python main.py peft-experiments --data-strategies diversity --finetune-strategies lora
```

Run `pretrain-mlm` before `finetune-mlm` and `peft-experiments`. These
experiments expect the checkpoint and tokenizer created by
`molecular_mlm_pretraining.py`:

```text
results/task1/best_model_checkpoint.pt
results/task1/best_model_tokenizer/
```

## Outputs

Generated model checkpoints, selected datasets, influence scores, and metrics
are written under `results/` when experiments run. This directory is created at
runtime and ignored by git to avoid committing large training artifacts.

Influence-based data selection uses the provided external data file:

```text
data/External-Dataset_for_Task2.csv
```

## Metrics

Regression experiments report MSE, RMSE, MAE, and R2.

## Author

- Kamyar Kashefzand
