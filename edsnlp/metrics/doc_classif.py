from typing import Any, Dict, Iterable, List, Optional, Tuple, Union

from spacy.tokens import Doc
from spacy.training import Example

from edsnlp import registry
from edsnlp.metrics import make_examples


def _as_set(value: Any) -> set:
    """Normalize a head value into a set of labels (None -> empty set)."""
    if value is None:
        return set()
    if isinstance(value, (list, set, tuple)):
        return set(value)
    return {value}


def _prf(tp: int, fp: int, fn: int) -> Dict[str, float]:
    """Precision, recall and F1 from true/false positive and false negative counts."""
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (
        (2 * precision * recall) / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )
    return {"f": f1, "p": precision, "r": recall}


def _score_single_label(
    pred_labels: List, gold_labels: List, micro_key: str, macro_key: str
) -> Dict[str, Any]:
    """Score a single-label head: per-class, micro (with accuracy) and macro P/R/F1."""
    seen = set(gold_labels) | set(pred_labels)
    labels = {label for label in seen if label is not None}
    head_results: Dict[str, Any] = {}

    pairs = list(zip(pred_labels, gold_labels))
    for label in labels:
        tp = sum(1 for p, g in pairs if p == label and g == label)
        fp = sum(1 for p, g in pairs if p == label and g != label)
        fn = sum(1 for p, g in pairs if g == label and p != label)
        head_results[label] = {
            **_prf(tp, fp, fn),
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "support": tp + fn,
            "positives": tp + fp,
        }

    total_tp = sum(1 for p, g in pairs if p == g)
    total_fp = sum(1 for p, g in pairs if p != g)
    total_fn = total_fp
    micro = _prf(total_tp, total_fp, total_fn)
    accuracy = total_tp / len(pred_labels) if pred_labels else 0.0
    head_results[micro_key] = {
        "accuracy": accuracy,
        **micro,
        "tp": total_tp,
        "fp": total_fp,
        "fn": total_fn,
        "support": len(gold_labels),
        "positives": len(pred_labels),
    }

    head_results[macro_key] = _macro(head_results, labels)
    return head_results


def _score_multi_label(
    pred_labels: List, gold_labels: List, micro_key: str, macro_key: str
) -> Dict[str, Any]:
    """
    Score a multi-label head with set-based metrics.

    Micro counts aggregate per-document set intersections/differences; ``accuracy``
    is the exact-match ratio (prediction set equals gold set). Macro averages the
    per-label F1.
    """
    preds = [_as_set(p) for p in pred_labels]
    golds = [_as_set(g) for g in gold_labels]
    labels = set().union(*preds, *golds) if (preds or golds) else set()
    head_results: Dict[str, Any] = {}

    for label in labels:
        tp = sum(1 for p, g in zip(preds, golds) if label in p and label in g)
        fp = sum(1 for p, g in zip(preds, golds) if label in p and label not in g)
        fn = sum(1 for p, g in zip(preds, golds) if label in g and label not in p)
        head_results[label] = {
            **_prf(tp, fp, fn),
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "support": tp + fn,
            "positives": tp + fp,
        }

    total_tp = sum(len(p & g) for p, g in zip(preds, golds))
    total_fp = sum(len(p - g) for p, g in zip(preds, golds))
    total_fn = sum(len(g - p) for p, g in zip(preds, golds))
    exact_match = sum(1 for p, g in zip(preds, golds) if p == g)
    head_results[micro_key] = {
        "accuracy": exact_match / len(preds) if preds else 0.0,
        **_prf(total_tp, total_fp, total_fn),
        "tp": total_tp,
        "fp": total_fp,
        "fn": total_fn,
        "support": sum(len(g) for g in golds),
        "positives": sum(len(p) for p in preds),
    }

    head_results[macro_key] = _macro(head_results, labels)
    return head_results


def _macro(head_results: Dict[str, Any], labels) -> Dict[str, Any]:
    """Macro-average the per-label precision/recall/F1 already in `head_results`."""
    precisions = [head_results[label]["p"] for label in labels]
    recalls = [head_results[label]["r"] for label in labels]
    f1s = [head_results[label]["f"] for label in labels]
    return {
        "f": sum(f1s) / len(f1s) if f1s else 0.0,
        "p": sum(precisions) / len(precisions) if precisions else 0.0,
        "r": sum(recalls) / len(recalls) if recalls else 0.0,
        "support": len(labels),
        "classes": len(labels),
    }


def doc_classification_metric(
    examples: Union[Tuple[Iterable[Doc], Iterable[Doc]], Iterable[Example]],
    label_attr: List[str],
    micro_key: str = "micro",
    macro_key: str = "macro",
    filter_expr: Optional[str] = None,
) -> Dict[str, Dict[str, Any]]:
    """
    Scores multi-head document-level classification for each head.

    Single-label heads are scored with the usual accuracy / micro / macro
    precision-recall-F1. Heads whose values are lists/sets (multi-label, e.g.
    associated diagnoses) are scored with set-based micro / macro P/R/F1 and an
    exact-match accuracy.

    Parameters
    ----------
    examples: Examples
        The examples to score, either a tuple of (golds, preds) or a list of
        spacy.training.Example objects
    label_attr: List[str]
        The list of Doc._ attributes containing the labels for each head
    micro_key: str
        The key to use to store the micro-averaged results
    macro_key: str
        The key to use to store the macro-averaged results
    filter_expr: str
        The filter expression to use to filter the documents

    Returns
    -------
    Dict[str, Dict[str, Any]]
        Dictionary mapping head names to their respective metrics
    """
    examples = make_examples(examples)
    if filter_expr is not None:
        filter_fn = eval(f"lambda doc: {filter_expr}")
        examples = [eg for eg in examples if filter_fn(eg.reference)]

    all_head_results = {}

    for head_name in label_attr:
        pred_labels = [getattr(eg.predicted._, head_name, None) for eg in examples]
        gold_labels = [getattr(eg.reference._, head_name, None) for eg in examples]

        is_multilabel = any(
            isinstance(v, (list, set, tuple))
            for v in (*pred_labels, *gold_labels)
            if v is not None
        )

        if is_multilabel:
            all_head_results[head_name] = _score_multi_label(
                pred_labels, gold_labels, micro_key, macro_key
            )
        else:
            all_head_results[head_name] = _score_single_label(
                pred_labels, gold_labels, micro_key, macro_key
            )

    return all_head_results


@registry.metrics.register("eds.doc_classification")
@registry.metrics.register("eds.doc_classif")
class DocClassificationMetric:
    def __init__(
        self,
        label_attr: List[str],
        micro_key: str = "micro",
        macro_key: str = "macro",
        filter_expr: Optional[str] = None,
    ):
        """
        Multi-head document classification metric.

        Parameters
        ----------
        label_attr: List[str]
            List of Doc._ attributes containing the labels for each head
        micro_key: str
            The key to use to store the micro-averaged results
        macro_key: str
            The key to use to store the macro-averaged results
        filter_expr: str
            The filter expression to use to filter the documents
        """
        self.label_attr = label_attr
        self.micro_key = micro_key
        self.macro_key = macro_key
        self.filter_expr = filter_expr

    def __call__(self, *examples):
        return doc_classification_metric(
            examples,
            label_attr=self.label_attr,
            micro_key=self.micro_key,
            macro_key=self.macro_key,
            filter_expr=self.filter_expr,
        )


__all__ = [
    "doc_classification_metric",
    "DocClassificationMetric",
]
