#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
PYTHON="${PYTHON:-python3}"
"$PYTHON" -c 'import sys; assert (3, 10) <= sys.version_info[:2] <= (3, 13), "Please use Python 3.10–3.13."'
if [[ ! -d .venv ]]; then
    echo "Creating the project virtual environment..."
    "$PYTHON" -m venv .venv
fi
echo "Installing pinned dependencies..."
.venv/bin/python -m pip install -r requirements.txt
echo "Checking dependency compatibility..."
.venv/bin/python -m pip check
echo "Installation complete. Activate with: source .venv/bin/activate"
echo "Run offline tests with: python -m unittest discover -s tests -v"
echo "Run a short MNIST experiment with: python mnist_benchmark.py --model cnn --quick"
