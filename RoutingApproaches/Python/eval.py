"""
Computes every number in the results table from the five CSV files, for the full test set and the human evaluation subset.

    ground_truth.csv    the full test set: lines 1000-1499 of the 10 test logs, and who replied to each line
    human_eval.csv      a human's confidence (0 to 1) that stig_ replies, for lines 1000-1049 of 2005-07-06_14
    symbolic_eval.csv   ┐ one row per test point (a line, and a candidate who spoke in the 20 lines up to it,
    ml_eval.csv         │ other than its speaker), with the approach's score. Written by evaluate_symbolic.py,
    llm_eval.csv        ┘ ml_inference.py and llm_inference.py with --eval

A point is positive when its candidate is one of the line's responders in ground_truth.csv (each file's actual
column is checked against this), and predicted positive when its score is at least CUTOFF. AUC is exact: the
chance a random positive point outscores a random negative one, with ties counting half. A metric with a zero
denominator (precision with nothing predicted positive, say) is nan.

The human evaluation subset is every line the human scored (stig_'s own lines are left blank) where stig_ is a
candidate. Every approach is scored on exactly those points, with the same labels.

Under each metric is its CONFIDENCE interval, from a percentile bootstrap over lines: each resample draws as many
lines as there are, with replacement, and takes all of each drawn line's points, since points of the same line share
its context and responders and so aren't independent. Every approach is scored on the same resamples (SEED fixes
them), and resamples where a metric is nan (AUC with no positives drawn, say) are left out of its interval. The
subset's intervals rest on 28 points with 3 positives, so they're wide and only a rough guide.

Usage: python eval.py [--points]
    --points  also lists every subset point, with each approach's score
"""

import csv
import sys
from pathlib import Path

import numpy as np

# relative to script so it works no matter the directory.
FOLDER = Path(__file__).resolve().parent

GROUND_TRUTH_CSV = FOLDER / "ground_truth.csv"
HUMAN_CSV        = FOLDER / "human_eval.csv"
APPROACH_CSVS    = {
    "symbolic": FOLDER / "symbolic_eval.csv",
    "ml"      : FOLDER / "ml_eval.csv",
    "llm"     : FOLDER / "llm_eval.csv",
}

CUTOFF    = 0.5  # machine_learning.ROUTING_CUTOFF, the same for every approach
HUMAN_LOG = "2005-07-06_14"
TARGET    = "stig_"

RESAMPLES  = 2000  # bootstrap resamples behind each interval
CONFIDENCE = 0.95
SEED       = 0     # same resamples every run, and for every approach

Key = tuple[str, int, str]  # (log, line, candidate)


def read_csv(path: Path) -> list[dict[str, str]]:
    with open(path, newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def load_ground_truth(path: Path = GROUND_TRUTH_CSV) -> dict[tuple[str, int], dict[str, str]]:
    return {(row["log"], int(row["line"])): row for row in read_csv(path)}


def label(ground_truth: dict[tuple[str, int], dict[str, str]], key: Key) -> bool:
    return key[2] in ground_truth[key[:2]]["responders"].split()


def load_approach(path: Path, ground_truth: dict[tuple[str, int], dict[str, str]]) -> dict[Key, float]:
    """
    Scores by point. Checks every row against ground_truth.csv, so a file made from different data can't slip through
    """
    scores = {}

    for row in read_csv(path):
        key = (row["log"], int(row["line"]), row["candidate"])
        score = float(row["score"])

        if key[:2] not in ground_truth:
            raise ValueError(f"{path.name}: {key} isn't a line in {GROUND_TRUTH_CSV.name}")
        if row["message"] != ground_truth[key[:2]]["message"]:
            raise ValueError(f"{path.name}: {key} message doesn't match {GROUND_TRUTH_CSV.name}")
        if bool(int(row["actual"])) != label(ground_truth, key):
            raise ValueError(f"{path.name}: {key} actual doesn't match {GROUND_TRUTH_CSV.name}")
        if bool(int(row["predicted"])) != (score >= CUTOFF):
            raise ValueError(f"{path.name}: {key} predicted doesn't match its score at cutoff {CUTOFF}")
        if key in scores:
            raise ValueError(f"{path.name}: {key} appears twice")

        scores[key] = score

    return scores


def load_human(path: Path = HUMAN_CSV, ground_truth: dict[tuple[str, int], dict[str, str]] | None = None) -> dict[Key, float]:
    """
    The human's scores for TARGET, by point. Blank confidences (TARGET's own lines) aren't predictions, so they're skipped
    """
    scores = {}

    for row in read_csv(path):
        key = (HUMAN_LOG, int(row["index"]), TARGET)

        if ground_truth is not None and row["line"] != ground_truth[key[:2]]["message"]:
            raise ValueError(f"{path.name}: line {key[1]} doesn't match {GROUND_TRUTH_CSV.name}")

        if row["confidence"].strip():
            scores[key] = float(row["confidence"])

    return scores


def ratio(numerator: float, denominator: float) -> float:
    return float(numerator / denominator) if denominator > 0 else float("nan")


def auc_score(ties: np.ndarray, t: np.ndarray, w: np.ndarray) -> float:
    """
    Exact ROC AUC (the Mann-Whitney U statistic), counting each point w times. ties numbers each point's group of
    equal scores, lowest first, so a positive beats every negative in a lower group and half of those in its own
    """
    positives = np.bincount(ties, weights=w *  t)
    negatives = np.bincount(ties, weights=w * ~t)
    below     = np.cumsum(negatives) - negatives

    return ratio(np.sum(positives * (below + negatives / 2)), positives.sum() * negatives.sum())


def compute_metrics(y: np.ndarray, t: np.ndarray, w: np.ndarray | None = None,
                    ties: np.ndarray | None = None) -> dict[str, float | int]:
    """
    Scores y against boolean labels t, at CUTOFF. w counts each point (how often a bootstrap resample drew it; once
    each by default), and ties is np.unique(y, return_inverse=True)[1], which resamples pass in to save recomputing it
    """
    w    = np.ones(len(y), dtype=int) if w is None else w
    ties = np.unique(y, return_inverse=True)[1] if ties is None else ties

    predicted = y >= CUTOFF

    tp = int(w @ ( predicted &  t))
    fp = int(w @ ( predicted & ~t))
    fn = int(w @ (~predicted &  t))

    return {
        "points"    : int(w.sum()),
        "positives" : int(w @ t),
        "tp"        : tp,
        "fp"        : fp,
        "fn"        : fn,
        "accuracy"  : ratio(w @ (predicted == t), w.sum()),
        "precision" : ratio(tp, tp + fp),
        "recall"    : ratio(tp, tp + fn),
        "f1"        : ratio(2 * tp, 2 * tp + fp + fn),
        "auc"       : auc_score(ties, t, w),
    }


Intervals = dict[str, tuple[float, float]]


def score(approach: dict[Key, float], keys: list[Key], ground_truth) -> tuple[dict[str, float | int], Intervals]:
    """
    The approach's metrics on keys, and a CONFIDENCE interval for each fractional one, bootstrapped over lines.
    The resamples depend only on keys and SEED, so every approach scored on the same keys gets the same ones
    """
    y = np.array([approach[key] for key in keys], dtype="float64")
    t = np.array([label(ground_truth, key) for key in keys], dtype=bool)

    line_numbers = {line: i for i, line in enumerate(dict.fromkeys(key[:2] for key in keys))}
    lines        = np.array([line_numbers[key[:2]] for key in keys])  # which line each point belongs to
    ties         = np.unique(y, return_inverse=True)[1]

    metrics = compute_metrics(y, t, ties=ties)

    rng       = np.random.default_rng(SEED)
    n         = len(line_numbers)
    resampled = [
        compute_metrics(y, t, np.bincount(rng.integers(n, size=n), minlength=n)[lines], ties)
        for _ in range(RESAMPLES)
    ]

    tail      = (1 - CONFIDENCE) / 2 * 100
    intervals = {
        name: tuple(float(bound) for bound in np.nanpercentile([r[name] for r in resampled], [tail, 100 - tail]))
        for name, value in metrics.items() if isinstance(value, float)
    }

    return metrics, intervals


def print_table(title: str, rows: dict[str, tuple[dict[str, float | int], Intervals]]) -> None:
    """
    One line of metrics per approach, with each fractional metric's interval on the line under it
    """
    print(f"=== {title} ===")
    first  = next(iter(rows.values()))[0]
    widths = {column: 15 if isinstance(value, float) else 10 for column, value in first.items()}

    print(f"{'approach':<10}" + "".join(f"{column:>{width}}" for column, width in widths.items()))
    for name, (metrics, intervals) in rows.items():
        print(f"{name:<10}" + "".join(
            f"{metrics[column]:>{width}.4f}" if column in intervals else f"{metrics[column]:>{width}}"
            for column, width in widths.items()
        ))
        print((" " * 10 + "".join(
            f"{f'{intervals[column][0]:.4f}-{intervals[column][1]:.4f}':>{width}}" if column in intervals else " " * width
            for column, width in widths.items()
        )).rstrip())
    print()


def print_points(keys: list[Key], scores: dict[str, dict[Key, float]], ground_truth) -> None:
    print(f"=== Subset points ===")
    print(f"{'line':<6}{'gold':>5}" + "".join(f"{name:>10}" for name in scores) + "  message")
    for key in keys:
        print(f"{key[1]:<6}{int(label(ground_truth, key)):>5}"
              + "".join(f"{approach[key]:>10.2f}" for approach in scores.values())
              + f"  {ground_truth[key[:2]]['message']}")


if __name__ == "__main__":
    ground_truth = load_ground_truth()

    approaches: dict[str, dict[Key, float]] = {}
    for name, path in APPROACH_CSVS.items():
        if path.exists():
            approaches[name] = load_approach(path, ground_truth)
        else:
            print(f"Skipping {name}: {path.name} doesn't exist yet\n")

    if not approaches:
        sys.exit("None of the approach CSVs exist yet")

    # every approach has to be scored on the same points, or the numbers can't be compared
    test_keys = sorted(next(iter(approaches.values())))
    for name, scores in approaches.items():
        if set(scores) != set(test_keys):
            sys.exit(f"{APPROACH_CSVS[name].name} has {len(scores)} points, but "
                     f"{APPROACH_CSVS[next(iter(approaches))].name} has {len(test_keys)}, and they aren't the same points")

    human       = load_human(HUMAN_CSV, ground_truth)
    subset_keys = sorted(key for key in human if key in approaches[next(iter(approaches))])

    print(f"(cutoff {CUTOFF}; under each metric, its {CONFIDENCE:.0%} interval from {RESAMPLES} bootstrap resamples of lines)\n")

    print_table(
        f"Full test set ({len(ground_truth)} lines of {len({log for log, _ in ground_truth})} logs)",
        {name: score(scores, test_keys, ground_truth) for name, scores in approaches.items()},
    )

    print_table(
        f"Human evaluation subset ({HUMAN_LOG} lines {min(k[1] for k in human)}-{max(k[1] for k in human)}, "
        f"candidate {TARGET}; {len(human) - len(subset_keys)} scored lines where {TARGET} isn't a candidate are left out)",
        {name: score(scores, subset_keys, ground_truth) for name, scores in {"human": human, **approaches}.items()},
    )

    if "--points" in sys.argv[1:]:
        print_points(subset_keys, {"human": human, **approaches}, ground_truth)
