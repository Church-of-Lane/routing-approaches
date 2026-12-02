"""
The three routing approaches behind one interface, for the Lane node (../Program.cs).

load(approach) returns a scorer: score(lines, candidate) -> the confidence (0 to 1) that candidate
should reply to the last line. lines are IRC lines ("[HH:MM] <user> message"), oldest first, the same
format test_sample.txt and symbolic.py use. Each approach only looks at as much history as it did when evaluated.
"""

from collections.abc import Callable

from machine_learning import FEATURE_HISTORY, HISTORY

APPROACHES = ("symbolic", "ml", "llm")

Scorer = Callable[[list[str], str], float]


def load(approach: str, weight_path: str | None = None) -> Scorer:
    """
    Loads one approach. weight_path only applies to ml, and defaults to ml_train.WEIGHTS_PATH
    """
    if approach == "symbolic":
        from symbolic import Symbolic

        # SpellChecker is slow to construct, so keep one evaluator per candidate
        evaluators: dict[str, Symbolic] = {}

        def score(lines: list[str], candidate: str) -> float:
            if candidate not in evaluators:
                evaluators[candidate] = Symbolic(candidate)

            return evaluators[candidate].score_text(lines[-HISTORY:])

        return score

    if approach == "ml":
        from ml_inference import load_model, predict
        from ml_train import WEIGHTS_PATH

        print(f"Loading model from {weight_path or WEIGHTS_PATH}", flush=True)
        model = load_model(weight_path or WEIGHTS_PATH)

        def score(lines: list[str], candidate: str) -> float:
            # The model needs at least HISTORY messages. Early in a conversation, pad the front with
            # blank lines, which become authorless, empty messages: "nothing happened here"
            lines = lines[-FEATURE_HISTORY:]
            return predict(model, [""] * (HISTORY - len(lines)) + lines, candidate)

        return score

    if approach == "llm":
        from llm_inference import MODEL, llm_predict

        print(f"Using {MODEL} through Ollama", flush=True)

        def score(lines: list[str], candidate: str) -> float:
            return llm_predict(lines, candidate)[0]

        return score

    raise ValueError(f"Unknown approach {approach!r}, expected one of {', '.join(APPROACHES)}")
