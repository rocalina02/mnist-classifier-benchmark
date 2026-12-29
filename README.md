# MNIST Classifier Benchmark

**From hand-built AdaBoost to convolutional neural networks:** a Python study of handwritten digit recognition, model accuracy and training cost.

Built as an Intelligent Systems project at the University of Alicante (2023–2024), then prepared as a runnable portfolio repository. The original report records **99.28% test accuracy for the CNN**; this is a historical result, not a claim about a new run.

## What this project demonstrates

- Binary AdaBoost implemented with NumPy: weighted sampling errors, decision stumps and ensemble voting.
- One-vs-rest multiclass classification using signed ensemble margins.
- A sampled-threshold variant, plus scikit-learn AdaBoost with shallow decision trees.
- TensorFlow/Keras MLP and CNN models, preprocessing and hyperparameter experiments.
- A command-line runner with seeded experiments, JSON metrics and headless charts.

**Stack:** Python · NumPy · scikit-learn · TensorFlow/Keras · Matplotlib

## Original experiment

![Original CNN training output from the 2023 report](docs/images/cnn-training.png)

*Extracted from PDF page 22 (printed page 21). The screenshot retains the original Spanish labels. “Precisión” means accuracy. The original “Pérdida: 2.23%” is a formatting error: cross-entropy loss is 0.0223, not a percentage.*

| Model | Task | Reported test accuracy | Reported training time |
| --- | --- | ---: | ---: |
| Custom AdaBoost | 10-class | 88.24% | 20.171 s |
| scikit-learn AdaBoost | 10-class | 77.53% | 18.362 s |
| AdaBoost with decision trees | 10-class | 84.32% | 24.860 s |
| MLP | 10-class | 98.01% | 51 s |
| CNN | 10-class | **99.28%** | 100 s |
| Sampled-threshold AdaBoost | Digit 9 vs rest | 94.62% | 13.306 s |

Values are transcribed from the final comparison in the original report (PDF page 24). **Binary and 10-class accuracies are not directly comparable.** Always predicting “not 9” already gives about 90% accuracy in the binary task. Historical hardware, seeds and complete package versions were not recorded; timings are illustrative. Publication fixes and the current scikit-learn SAMME implementation can change the results.

<details>
<summary>More figures extracted from the original report</summary>

![Historical accuracy and runtime comparison](docs/images/historical-comparison.png)

*Original comparison, PDF page 24. Purple bars show accuracy; the pink line shows training time. This historical figure mixes binary and multiclass tasks; use the task labels in the table above when interpreting it.*

![CNN hyperparameter experiments](docs/images/cnn-parameter-study.png)

*CNN parameter study, PDF page 23: activation, batch size and validation split. All three images are extracted source figures, not recreated results. See [image provenance](docs/images/README.md).*

</details>

## Run locally

Use Python 3.10–3.13. Validation for this edition uses Python 3.13 on macOS Apple Silicon; other platforms are covered only by the configured CI or your own local checks. A GPU is optional. TensorFlow availability depends on your platform; consult its [installation guide](https://www.tensorflow.org/install/pip).

```bash
git clone https://github.com/rocalina02/mnist-classifier-benchmark.git
cd mnist-classifier-benchmark
bash scripts/install.sh
source .venv/bin/activate
python mnist_benchmark.py --model cnn --quick
```

The first experiment downloads MNIST into `.cache/keras/`. Quick mode uses **2,000 training and 500 test samples**, one neural-network epoch and three boosting rounds. It checks execution, not benchmark quality. Each run writes `metrics.json` and `accuracy.png` to `results/latest/`; use `--output` to keep separate runs.

On Windows, create and activate a virtual environment manually:

```powershell
py -3.13 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python mnist_benchmark.py --model cnn --quick
```

```bash
# Exercise all seven model paths on a small subset
python mnist_benchmark.py --model all --quick --output results/smoke

# Train the original CNN architecture on the full MNIST split
python mnist_benchmark.py --model cnn --epochs 10 --output results/cnn

# Explore custom boosting parameters
python mnist_benchmark.py --model multiclass --estimators 10 --candidates 350
python mnist_benchmark.py --model binary-search --digit 9 --estimators 90

# Configure an MLP or inspect all options
python mnist_benchmark.py --model mlp --hidden-layers 2 --units 128
python mnist_benchmark.py --help
```

Models: `binary`, `binary-search`, `multiclass`, `sklearn`, `trees`, `mlp`, `cnn`, `all`. Full custom-boosting sweeps can be expensive. Explicit options override quick-mode defaults. Random seeds improve repeatability but do not guarantee identical TensorFlow results across machines.

## Tests and documentation

```bash
python -m unittest discover -s tests -v
python -m compileall -q mnist_benchmark.py tests
python -m pip check
```

Tests run without downloading MNIST. They cover threshold polarity, small datasets, finite boosting weights, repeat fitting, multiclass parameter wiring, CLI validation, and neural-network forward/backward passes. See the [English technical report](docs/report.md) and [validation record](docs/validation.md).

## License and attribution

Code and project documentation: [MIT](LICENSE), Carolina Fernández. MNIST and third-party libraries retain their own terms. Dataset files, trained models, the original submission and the university assignment are not bundled. The report's references and changes made for this edition are documented in [the technical report](docs/report.md).
