#!/bin/bash
set -e

echo "Lipophilicity Modeling Runner"
echo "============================="

if [ ! -f "main.py" ] || [ ! -f "requirements.txt" ]; then
    echo "Error: run this script from the project root directory."
    exit 1
fi

case "$1" in
    "install")
        pip install -r requirements.txt
        ;;
    "baseline"|"pretrain-mlm"|"finetune-mlm"|"influence-selection"|"peft-experiments"|"all")
        python main.py "$@"
        ;;
    *)
        echo "Usage: $0 {install|baseline|pretrain-mlm|finetune-mlm|influence-selection|peft-experiments|all}"
        echo ""
        echo "Examples:"
        echo "  ./scripts/run.sh baseline"
        echo "  ./scripts/run.sh influence-selection --top-negative 50"
        exit 1
        ;;
esac
