"""Command-line experiments using NiaPy PSO, GA and GSA and scikit-learn SVM."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from niapy.algorithms.basic import ParticleSwarmOptimization, GeneticAlgorithm
from niapy.task import Task
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.svm import SVC

from .data import TOPICS, PAPER_TOPICS, read_reuters, limit_per_topic, synthetic_documents
from .objective import SVMFeatureSelection, decode_mask, vectorize
from .optimizers import StableGravitationalSearch

ALGORITHMS = {"pso": ParticleSwarmOptimization, "ga": GeneticAlgorithm,
              "gsa": StableGravitationalSearch}


def evaluate(X, y, Xt, yt):
    model = SVC()
    model.fit(X, y)
    predictions = model.predict(Xt)
    return {"accuracy": float(accuracy_score(yt, predictions)),
            "macro_f1": float(f1_score(yt, predictions, average="macro", zero_division=0)),
            "classification_report": classification_report(yt, predictions, output_dict=True, zero_division=0)}


def experiment(args):
    topics = PAPER_TOPICS if args.topic_set == "paper" else TOPICS
    train, test = synthetic_documents() if args.synthetic else read_reuters(args.archive, topics)
    train = limit_per_topic(train, args.limit_per_topic, args.seed)
    test = limit_per_topic(test, args.limit_per_topic, args.seed + 1)
    X, Xt, terms = vectorize(train, test, args.min_df, args.max_features, args.lemmatize)
    y = np.asarray([r.topic for r in train]); yt = np.asarray([r.topic for r in test])
    groups = np.asarray([r.identifier for r in train])
    if set(y) != set(yt):
        raise ValueError("Training and test labels do not match.")
    if set(groups) & {r.identifier for r in test}:
        raise ValueError("A document ID occurs in both train and test.")
    report = {"dataset": "synthetic" if args.synthetic else "Reuters-21578 Distribution 1.0 (ModLewis)",
              "train_rows": len(train), "test_rows": len(test),
              "train_documents": len(set(groups)), "test_documents": len({r.identifier for r in test}),
              "topics": sorted(set(y)), "total_features": X.shape[1], "config": vars(args).copy(),
              "baseline": evaluate(X, y, Xt, yt), "runs": []}
    report["config"] = {k: str(v) if isinstance(v, Path) else v for k, v in report["config"].items()}
    for name in args.algorithms:
        for percent in args.percentages:
            problem = SVMFeatureSelection(X, y, groups, percent, args.alpha,
                                          args.folds, args.seed, args.jobs)
            task = Task(problem, max_iters=args.iterations)
            kwargs = dict(population_size=args.population, seed=args.seed)
            if name == "ga":
                kwargs["tournament_size"] = min(5, args.population)
            algorithm = ALGORITHMS[name](**kwargs)
            start = time.perf_counter()
            scores, fitness = algorithm.run(task)
            mask = decode_mask(scores, percent)
            result = evaluate(X[:, mask], y, Xt[:, mask], yt)
            result.update(algorithm=name, percentage=percent, selected_count=int(mask.sum()),
                          selected_terms=terms[mask].tolist(), best_fitness=float(fitness),
                          unique_cv_evaluations=problem.evaluations, seconds=time.perf_counter()-start)
            report["runs"].append(result)
            print(f"{name.upper()} {percent}: {mask.sum()}/{len(mask)} features, "
                  f"accuracy={result['accuracy']:.4f}, macro-F1={result['macro_f1']:.4f}")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path("data/reuters21578.tar.gz"))
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--algorithms", nargs="+", choices=ALGORITHMS, default=list(ALGORITHMS))
    parser.add_argument("--percentages", type=float, nargs="+", default=[10, 12, 14, 18, 20])
    parser.add_argument("--topic-set", choices=["short", "paper"], default="paper")
    parser.add_argument("--population", type=int, default=30)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--alpha", type=float, default=.99)
    parser.add_argument("--folds", type=int, default=2)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--min-df", type=int, default=3)
    parser.add_argument("--max-features", type=int)
    parser.add_argument("--limit-per-topic", type=int)
    parser.add_argument("--lemmatize", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("results/report.json"))
    args = parser.parse_args()
    if args.population < 2 or args.iterations < 1 or any(not 0 < p <= 100 for p in args.percentages):
        parser.error("Population >= 2, iterations >= 1, percentages in (0,100] required.")
    report = experiment(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"All-feature SVM accuracy: {report['baseline']['accuracy']:.4f}; saved {args.output}")


if __name__ == "__main__":
    main()

