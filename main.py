#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Project command runner.

This file provides a small, readable command-line entry point for the training
and data-selection experiments. It delegates to the individual research scripts
without changing their internal training code.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent

COMMANDS = {
    "baseline": [PROJECT_ROOT / "src" / "task1" / "supervised_baseline.py"],
    "pretrain-mlm": [PROJECT_ROOT / "src" / "task1" / "molecular_mlm_pretraining.py"],
    "finetune-mlm": [PROJECT_ROOT / "src" / "task1" / "mlm_regression_finetuning.py"],
    "influence-selection": [PROJECT_ROOT / "src" / "task2" / "influence_data_selection.py"],
    "peft-experiments": [PROJECT_ROOT / "src" / "task3" / "data_selection_peft.py"],
}

PIPELINES = {
    "all": [
        "baseline",
        "pretrain-mlm",
        "finetune-mlm",
        "influence-selection",
        "peft-experiments",
    ]
}


def run_script(script_path: Path, extra_args: list[str] | None = None) -> int:
    """Run one project script with the current Python interpreter."""
    command = [sys.executable, str(script_path)]
    if extra_args:
        command.extend(extra_args)
    completed = subprocess.run(command, cwd=PROJECT_ROOT)
    return completed.returncode


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run lipophilicity modeling experiments.",
        epilog=(
            "Examples: python main.py baseline | "
            "python main.py influence-selection --top-negative 50"
        ),
    )
    parser.add_argument(
        "command",
        choices=sorted([*COMMANDS.keys(), *PIPELINES.keys()]),
        help="Experiment or pipeline to run.",
    )
    parser.add_argument(
        "script_args",
        nargs=argparse.REMAINDER,
        help="Optional arguments passed to the selected experiment script.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    if args.command in PIPELINES:
        if args.script_args:
            raise SystemExit("Extra script arguments are only supported for single experiments.")
        for command_name in PIPELINES[args.command]:
            exit_code = run_script(COMMANDS[command_name][0])
            if exit_code != 0:
                return exit_code
        return 0

    return run_script(COMMANDS[args.command][0], args.script_args)


if __name__ == "__main__":
    raise SystemExit(main())
