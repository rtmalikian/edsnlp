import pytest

import edsnlp
import edsnlp.pipes as eds

pytest.importorskip("torch.nn")

from edsnlp.pipes.trainable.doc_classifier.heads import (  # noqa: E402
    MultiLabelHead,
    SingleLabelHead,
)


def _pooler(pooling_mode):
    return eds.doc_pooler(
        pooling_mode=pooling_mode,
        embedding=eds.transformer(
            model="hf-internal-testing/tiny-random-bert",
            window=128,
            stride=96,
        ),
    )


@pytest.mark.parametrize("pooling_mode", ["mean", "cls"])
def test_single_label_head(pooling_mode):
    labels = ["alive", "dead"]
    nlp = edsnlp.blank("eds")
    nlp.add_pipe(
        eds.doc_classifier(
            embedding=_pooler(pooling_mode),
            heads={"status": SingleLabelHead(labels=labels, loss="ce")},
        ),
        name="doc_classifier",
    )
    doc = nlp("Le patient est mort.")
    assert doc._.status in labels


def test_multi_head_with_count_topk():
    nlp = edsnlp.blank("eds")
    nlp.add_pipe(
        eds.doc_classifier(
            embedding=_pooler("mean"),
            heads={
                "dp": SingleLabelHead(labels=["A", "B", "C"], loss="ce"),
                "das": MultiLabelHead(
                    labels=["X", "Y", "Z", "W"],
                    loss="bce",
                    selection="topk",
                    count_head="das_count",
                ),
                "das_count": SingleLabelHead(labels=[0, 1, 2, 3], loss="ce"),
            },
        ),
        name="doc_classifier",
    )
    doc = nlp("Compte rendu d'hospitalisation.")
    assert doc._.dp in {"A", "B", "C"}
    assert isinstance(doc._.das, list)
    # topk selects exactly `das_count` labels
    assert len(doc._.das) == int(doc._.das_count)
    assert all(code in {"X", "Y", "Z", "W"} for code in doc._.das)
    # alternative (threshold) decoding is exposed for comparison
    assert isinstance(doc._.das_alt, list)


def test_multi_label_threshold():
    nlp = edsnlp.blank("eds")
    nlp.add_pipe(
        eds.doc_classifier(
            embedding=_pooler("mean"),
            heads={
                "das": MultiLabelHead(
                    labels=["X", "Y", "Z"],
                    loss="bce",
                    selection="threshold",
                    threshold=0.5,
                ),
            },
        ),
        name="doc_classifier",
    )
    doc = nlp("Texte clinique.")
    assert isinstance(doc._.das, list)
    assert all(code in {"X", "Y", "Z"} for code in doc._.das)
