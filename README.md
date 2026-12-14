# Metaheuristic Feature Selection for Text Classification

A Python wrapper feature-selection framework combining TF-IDF text features, support vector machines (SVMs), and three population-based optimizers:

- Particle Swarm Optimization (PSO)
- Genetic Algorithm (GA)
- Gravitational Search Algorithm (GSA)

The repository implements the PSO, GA and GSA portions of the framework described in the 2025 ICEE publication cited below. It uses NiaPy for the optimizers and scikit-learn for classification. The GSA wrapper handles flat-fitness populations with a seeded restart, avoiding division by zero in mass normalization.

## Method

1. Read the original Reuters-21578 SGML archive with the ModLewis train/test split.
2. Select the text categories and fit the TF-IDF vocabulary and IDF using training documents only.
3. Represent feature subsets using continuous scores in [0, 1]. Decode a specified percentage of the highest scores into a binary feature mask.
4. Use grouped, stratified cross-validation to evaluate the SVM wrapper objective.
5. Fit the final SVM on the selected subset, evaluate on the untouched test split, and compare with an all-feature SVM.

The objective is minimized:

```text
fitness = alpha * (1 - cross_validation_accuracy)
          + (1 - alpha) * (selected_features / total_features)
```

Default alpha = 0.99. The feature count is determined exactly by the requested percentage (rounded up), with deterministic tie handling. Each document may have several categories; the experiment expands these into separate labeled rows but retains the document ID to prevent duplicate documents within different cross-validation folds. TF-IDF is fitted once on the training partition (including its validation folds); test data never participates in feature scoring.

## Installation

Python 3.10 recommended.

```bash
python -m venv .venv
python -m pip install -r requirements.txt
```

Activate the virtual environment before installing dependencies (Windows: `.venv\Scripts\activate`; macOS/Linux: `source .venv/bin/activate`).

## Dataset

Download Reuters-21578, Distribution 1.0 from the original collection or UCI repository. Complete links, checksum, and setup instructions are in [data/README.md](data/README.md). The archive is intentionally not distributed in this repository.

## Experiments

### Synthetic smoke test (no external data needed)

```bash
python -m feature_selection --synthetic --algorithms pso ga gsa --percentages 50 --population 5 --iterations 2
```

### Reduced Reuters experiment

```bash
python -m feature_selection --algorithms pso ga gsa --percentages 20 --population 5 --iterations 3 --limit-per-topic 30 --max-features 200
```

### Full experiment

```bash
python -m nltk.downloader stopwords wordnet
python -m feature_selection --algorithms pso ga gsa --percentages 10 12 14 18 20 --population 30 --iterations 100 --lemmatize
```

Full experiments can be computationally intensive because each distinct feature subset requires SVM cross-validation. Use `--topic-set short` to select ten categories, or the default nine-category configuration. The optional NLTK lemmatizer requires the WordNet and stopword resources.

All experiments save a JSON report with configuration, feature names, classification accuracy, macro-F1, per-class metrics, objective value, number of distinct CV evaluations and timing.

## Example results

Actual Reuters archive, nine selected categories, 270 training and 270 test rows, 200 TF-IDF features, 5 individuals, 3 iterations, seed 1234, 20% selected subset.

| Method | Selected features | Test accuracy | Macro-F1 |
|---|---:|---:|---:|
| All-feature SVM | 200 | 0.7259 | 0.7204 |
| PSO + SVM | 40 | 0.6074 | 0.5920 |
| GA + SVM | 40 | 0.6407 | 0.6313 |
| GSA + SVM | 40 | 0.6407 | 0.6313 |

These results are from a reduced experiment, not the full-scale published evaluation. See the [experiment report](examples/reuters-smoke-report.json) and [synthetic example](examples/synthetic-report.json).

## Tests

```bash
python -m unittest discover -s tests -v
```

Tests cover archive parsing, document IDs, deterministic masks, grouped cross-validation, and execution of all three optimizers.

## Publication

E. Nazari, N. Haghshenas, A. Basiri, and M. R. Ahmadzadeh, "Application of Metaheurestic Optimization Algorithms for Feature Selection in Text Classification," 2025 33rd International Conference on Electrical Engineering (ICEE), pp. 589-594, 2025. DOI: [10.1109/ICEE67339.2025.11213576](https://doi.org/10.1109/ICEE67339.2025.11213576). [IEEE Xplore](https://ieeexplore.ieee.org/abstract/document/11213576/).

