# Technical report

This English adaptation summarizes the author's 2023–2024 Intelligent Systems submission. It preserves the experimental scope and findings while explicitly correcting interpretation problems. It is not a word-for-word translation of the university hand-in.

## Dataset and preprocessing

MNIST contains 28 × 28 grayscale handwritten digits with a standard split of 60,000 training and 10,000 test images. Pixels are converted to `float32` and divided by 255. Boosting and MLP inputs are flattened to 784 features; CNN inputs retain their spatial dimensions and add one channel. Binary targets assign +1 to the chosen digit and −1 to every other digit. The sampled-threshold experiment additionally binarizes pixels at 0.5.

The current quick mode selects stratified subsets from the existing train and test splits independently. It does not mix test samples into training. Neural networks reserve 1% of their training input for validation, matching the original configuration. This small validation split is retained for continuity; it is not a recommendation for future tuning.

## Custom AdaBoost

A decision stump compares one pixel with a threshold and returns −1 or +1 according to its polarity. The baseline draws `A` candidate stumps at each of `T` boosting rounds, evaluates their weighted errors, selects the best useful candidate and assigns it weight `0.5 * log((1-error)/error)`. Misclassified examples receive greater weight for the next round. Final binary predictions use the sign of the weighted sum.

The sampled-threshold variant samples features and observed thresholds, evaluates both polarities and keeps the best candidate. It can improve search quality but costs more work per round. Historical binary experiments compared T = 10, 20, 30, 50, 90, 100 and 200. At T = 200, the report lists 95.07% for the random baseline and 95.19% for the search variant, with respective training times of 3.667 s and 28.155 s. These single-run timings and accuracies are historical observations, not reproducible guarantees.

The multiclass model trains one binary ensemble for each observed class and selects the class with the highest raw margin. Taking only signed binary labels would lose confidence information. The portfolio version preserves this margin-based decision rule.

## Library baselines

The project compares scikit-learn AdaBoost using its default stump against an ensemble of entropy-based decision trees with at most eight leaves and at least five samples per leaf. Both use a learning rate of 0.42. The original script passed `base_estimator`; this edition uses `estimator`.

The pinned scikit-learn 1.7.2 implementation uses discrete SAMME. Earlier scikit-learn releases defaulted to SAMME.R, and the original environment was not archived. The historical numbers must therefore not be treated as expected outputs from this edition. See the [scikit-learn API documentation](https://scikit-learn.org/1.7/modules/generated/sklearn.ensemble.AdaBoostClassifier.html).

## Neural networks

The default MLP has one hidden layer of 512 sigmoid units and a ten-class softmax output. It trains with Adam, a learning rate of 0.001, a batch size of 16 and ten epochs. The original experiments varied activation, hidden width, batch size and validation fraction. The final comparison reports 98.01%; an individual parameter run in source comments reports 98.26%. The README deliberately uses the final comparison rather than silently selecting a different run.

The CNN uses Conv2D(32, 3×3, ReLU), MaxPooling2D(2×2), Conv2D(64, 3×3, ReLU), MaxPooling2D(2×2), Flatten, Dropout(0.5), and Dense(10, softmax). Default training uses Adam, batch size 32 and ten epochs. The historical report records 99.28% test accuracy and approximately 100 seconds of training. This edition uses sparse categorical cross-entropy with integer labels, equivalent in intent to the original categorical loss and one-hot labels.

## How to interpret the comparison

The CNN produced the highest reported ten-class accuracy. That observation does not establish a universal best model. Training time depends on hardware, package versions and configuration; the report did not preserve all of these. Binary digit-vs-rest accuracy has a large majority-class baseline and must be separated from ten-class accuracy. The runner now reports balanced accuracy and majority-baseline accuracy for binary experiments.

The original study repeatedly inspected test accuracy while trying configurations. Its selected scores should be treated as exploratory and may be optimistic. A stronger evaluation would choose settings on validation data, evaluate the test split only after selection, repeat multiple seeds, and report variation and per-class errors. No new full benchmark is implied by the publication smoke tests.

## Changes for the portfolio edition

The original `.py` and PDFs are preserved locally and ignored by Git. `mnist_benchmark.py` is an English refactor with a CLI; it replaces the original sequence of long-running function calls. Key changes are:

- Explicit multiclass parameters fix a positional argument mix-up that could assign `T` to the number of classes and `A` to the number of rounds.
- Prediction and metric calculation no longer depend on a verbose flag; the old search variant could return an undefined accuracy when verbosity was disabled.
- Training resets previous estimators and uses a local seeded random generator.
- Error clipping, early stopping for perfect stumps and skipping unhelpful candidates keep weights finite. Tied binary margins produce +1 instead of the invalid label 0.
- Feature/threshold sampling is bounded by the available data so small tests work.
- The MLP now honors its hidden-layer count, rather than accepting an unused parameter.
- A consistent TensorFlow/Keras import path replaces mixed `keras` imports; global logging suppression is removed.
- Loss is printed as a scalar, not a percentage. JSON records task, sample counts, model options, versions and training time, excluding dataset download and evaluation.
- Interactive plotting is replaced by saved charts. Binary and multiclass tasks occupy separate chart panels. Parameter sweeps can be run through repeated CLI invocations with separate output paths.

These correctness changes intentionally prevent bit-for-bit reproduction of the original script. Historical images are retained unchanged and labeled accordingly.

## References and provenance

The project originated as individual university coursework by Carolina Fernández. The university assignment is not redistributed or relicensed. The original bibliography includes scikit-learn, TensorFlow/Keras and Matplotlib documentation; tutorials on AdaBoost and MNIST from DataCamp, Machine Learning Mastery and LearnOpenCV; *Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow*; and ChatGPT. These informed the learning project; this repository does not claim that AdaBoost or the network architectures are novel.

- [scikit-learn user guide](https://scikit-learn.org/stable/user_guide.html)
- [TensorFlow CNN tutorial](https://www.tensorflow.org/tutorials/images/cnn)
- [Keras MNIST dataset API](https://keras.io/api/datasets/mnist/)
- [Matplotlib documentation](https://matplotlib.org/stable/)
