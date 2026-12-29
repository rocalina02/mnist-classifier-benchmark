# Publication validation

Validation date: 29 December 2026. Local environment: Python 3.13.3, macOS Apple Silicon, NumPy 2.2.6, scikit-learn 1.7.2, TensorFlow 2.20.0 and Matplotlib 3.10.7.

| Check | Result |
| --- | --- |
| Python compilation (`compileall`) | Passed |
| Bash installer syntax (`bash -n`) | Passed |
| Dependency compatibility (`pip check`) | Passed |
| Offline unit tests | 11 passed |
| Real-MNIST quick run | All seven model paths completed |
| JSON metrics and PNG chart | Generated successfully |
| Text scan for credentials, personal email addresses and local user paths | No matches in publication files |
| Extracted images | Visually reviewed; no credentials, account names or local paths |
| License | MIT, selected by the author |

The quick run used `--model all --quick --output results/smoke`, seed 42, 2,000 training samples and 500 test samples. It used three boosting rounds and one epoch for each neural network. Recorded test accuracies were:

| Model | Task | Smoke-test accuracy |
| --- | --- | ---: |
| Random-stump AdaBoost | Digit 9 vs rest | 90.00% |
| Sampled-threshold AdaBoost | Digit 9 vs rest | 89.80% |
| Custom multiclass AdaBoost | 10-class | 25.60% |
| scikit-learn AdaBoost | 10-class | 19.00% |
| AdaBoost with decision trees | 10-class | 52.80% |
| MLP | 10-class | 87.80% |
| CNN | 10-class | 87.20% |

These are execution checks with intentionally short training, not replacement benchmark results. Binary accuracy is close to the majority-class baseline. The original 99.28% CNN score has not been re-established with a full run in this edition. The full historical parameter sweep was not rerun.

TensorFlow emitted a CPU cost-estimator warning during an offline test; both neural networks completed their forward and training steps. The first dependency and dataset downloads required network access. Runtime data, generated results and virtual environments are excluded from Git.

Git was initialized from a folder with no repository or remotes. The destination is `rocalina02/mnist-classifier-benchmark`; the repository-specific author uses a GitHub noreply address. The pre-existing SSH key authenticates a different account and was not changed. CI is configured for Ubuntu/Python 3.13; a configured workflow is not evidence that a remote run has passed.

The credential scan uses common token/private-key patterns and checks emails and local paths. It is a review of the files selected for this publication, not a guarantee that every possible secret format can be detected. The original Spanish source, submission PDF and teaching assignment remain local and ignored.
