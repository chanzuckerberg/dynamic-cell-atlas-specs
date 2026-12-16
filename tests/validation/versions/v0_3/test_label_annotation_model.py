"""
DCALabelGroupMetadataV0_3 (the runtime model of a label group's ``dca`` block) agrees
with docs/v0.3/schema.json ``$defs/LabelGroupDCA`` on ``annotation``: the Labels page's
example and the cases below validate the same way under both. The model checks
``annotation`` only, so every case carries a valid ``version`` and ``url``.
"""

import json
import re

import pydantic
import pytest

from dca_helpers.validation.versions.v0_3.labels import DCALabelGroupMetadataV0_3

from ...test_label_annotation import BAD, INSTANCE, SEMANTIC, label_dca

jsonschema = pytest.importorskip("jsonschema")

pytestmark = pytest.mark.unit


@pytest.fixture(scope="module")
def schema_validator(root_dir):
    schema = json.loads((root_dir / "docs" / "v0.3" / "schema.json").read_text("utf-8"))
    return jsonschema.Draft202012Validator(
        {**schema["$defs"]["LabelGroupDCA"], "$defs": schema["$defs"]}
    )


def _page_example(root_dir) -> dict:
    """The ``dca`` block of the Labels page's label group example."""
    text = (root_dir / "docs" / "v0.3" / "labels.rst").read_text("utf-8")
    blocks = re.findall(r"\.\. code-block:: json\n\n((?:   .*\n|\n)+)", text)
    docs = [json.loads("\n".join(line[3:] for line in b.splitlines())) for b in blocks]
    (example,) = [d["dca"] for d in docs if "annotation" in d.get("dca", {})]
    return example


def _model_accepts(dca) -> bool:
    try:
        DCALabelGroupMetadataV0_3.model_validate(dca)
    except pydantic.ValidationError:
        return False
    return True


VALID = {
    "instance": INSTANCE,
    "semantic": SEMANTIC,
    "binary mask": {
        "label_type": "semantic",
        "classes": [
            {"label_value": 1, "ontology_term_id": "unknown", "label": "foreground"}
        ],
    },
    "automated without method": {**INSTANCE, "method_type": "automated"},
    "chebi object": {
        **INSTANCE,
        "object": {"ontology_term_id": "CHEBI:18059", "label": "lipid"},
    },
    "extra fields": {**INSTANCE, "notes": "kept"},
}

# The schema does not express uniqueness of class label values; the model does.
MODEL_ONLY_INVALID = {"repeated class label_value"}


def test_page_example_validates(root_dir, schema_validator):
    example = _page_example(root_dir)
    assert [e.message for e in schema_validator.iter_errors(example)] == []
    assert _model_accepts(example)


@pytest.mark.parametrize("case", sorted(VALID))
def test_valid_cases_agree(schema_validator, case):
    dca = label_dca(VALID[case])
    assert schema_validator.is_valid(dca), case
    assert _model_accepts(dca), case


@pytest.mark.parametrize("case", sorted(BAD))
def test_invalid_cases_agree(schema_validator, case):
    dca = label_dca(BAD[case])
    assert not _model_accepts(dca), case
    assert schema_validator.is_valid(dca) == (case in MODEL_ONLY_INVALID), case


def test_missing_annotation_is_rejected_by_both(schema_validator):
    assert not schema_validator.is_valid(label_dca(None))
    assert not _model_accepts(label_dca(None))
