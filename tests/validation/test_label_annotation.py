"""
Functional tests for the v0.3 ``dca.annotation`` check on label image groups
(docs/v0.3/labels.rst § Annotation Metadata; versions/v0_3/labels.py), against
single-image stores and plates written to tmp_path. Assertions look only at the
label rows' issues under ``dca``.
"""

import json
import shutil
from pathlib import Path

import pytest

from dca_helpers.validation.result import Severity

from .test_labels import add_labels, label_rows, run

FIXTURES = Path(__file__).parent.parent / "fixtures"
IMAGE_V02 = FIXTURES / "v0_2" / "valid_two_level_pyramid.ome.zarr"
PLATE_V02 = FIXTURES / "v0_2" / "valid_plate.ome.zarr"

INSTANCE = {
    "label_type": "instance",
    "object": {"ontology_term_id": "GO:0005634", "label": "nucleus"},
}
SEMANTIC = {
    "label_type": "semantic",
    "classes": [
        {"label_value": 1, "ontology_term_id": "CL:0000000", "label": "cell"},
    ],
}


def label_dca(annotation: "dict | None") -> dict:
    """A v0.3 label group's dca block with `annotation` (None: no annotation)."""
    dca = {"version": "0.3", "url": "https://example.org/dca"}
    if annotation is not None:
        dca["annotation"] = annotation
    return dca


def _v03_copy(base: Path, dest: Path) -> Path:
    shutil.copytree(base, dest)
    for zj in dest.rglob("zarr.json"):
        doc = json.loads(zj.read_text())
        dca = doc.get("attributes", {}).get("dca")
        if isinstance(dca, dict):
            dca["version"] = "0.3"
            zj.write_text(json.dumps(doc))
    return dest


@pytest.fixture
def image(tmp_path):
    return _v03_copy(IMAGE_V02, tmp_path / "image.ome.zarr")


def _dca_errors(results) -> list[str]:
    return [
        i.message
        for r in label_rows(results)
        for i in r.issues
        if i.loc and i.loc[0] == "dca" and i.severity == Severity.ERROR
    ]


def _check(image, dca, spec_version="0.3"):
    add_labels(image, ["nuclei"], dca=dca)
    return run(image, spec_version).results


@pytest.mark.functional
class TestAnnotationPasses:
    @pytest.mark.parametrize("annotation", [INSTANCE, SEMANTIC])
    def test_minimal_annotation_passes(self, image, annotation):
        results = _check(image, label_dca(annotation))
        (label,) = label_rows(results)
        assert _dca_errors(results) == []
        assert label.passed

    def test_full_annotation_passes(self, image):
        annotation = {
            **INSTANCE,
            "object_count": 59,
            "source": "dca_generated",
            "method_type": "automated",
            "method": {"name": "cellpose", "version": "3.0.11", "input_channels": [0]},
            "ground_truth_status": False,
            "confidence": {"precision": 0.9, "recall": 1},
            "publications": ["doi:10.1000/xyz"],
        }
        assert _dca_errors(_check(image, label_dca(annotation))) == []

    @pytest.mark.parametrize(
        "term_id",
        ["unknown", "unavailable", "ZFA:0009075", "FBbt:00005106", "WBbt:0003679"],
    )
    def test_marker_and_model_organism_terms_pass(self, image, term_id):
        annotation = {
            "label_type": "instance",
            "object": {"ontology_term_id": term_id, "label": "vesicle cluster"},
        }
        assert _dca_errors(_check(image, label_dca(annotation))) == []

    def test_label_pointed_at_directly_is_checked(self, image):
        add_labels(image, ["nuclei"], dca=label_dca({"label_type": "instance"}))
        results = run(image / "labels" / "nuclei", "0.3").results
        assert any("object is required" in m for m in _dca_errors(results))

    def test_plate_field_label_is_checked(self, tmp_path):
        plate = _v03_copy(PLATE_V02, tmp_path / "plate.ome.zarr")
        add_labels(plate / "A/1/0", ["nuclei"], dca=label_dca(INSTANCE))
        assert _dca_errors(run(plate, "0.3").results) == []
        add_labels(plate / "A/1/0", ["nuclei"])
        results = run(plate, "0.3").results
        assert any("Missing 'dca'" in m for m in _dca_errors(results))
        assert not label_rows(results)[0].passed


BAD = {
    "no label_type": {"object": INSTANCE["object"]},
    "unknown label_type": {**INSTANCE, "label_type": "panoptic"},
    "instance without object": {"label_type": "instance"},
    "semantic without classes": {"label_type": "semantic"},
    "empty classes": {"label_type": "semantic", "classes": []},
    "object term outside the ontologies": {
        **INSTANCE,
        "object": {"ontology_term_id": "NCIT:C12345", "label": "x"},
    },
    "capitalised marker": {
        **INSTANCE,
        "object": {"ontology_term_id": "Unknown", "label": "x"},
    },
    "short FBbt id": {
        **INSTANCE,
        "object": {"ontology_term_id": "FBbt:0005106", "label": "x"},
    },
    "object without label": {
        **INSTANCE,
        "object": {"ontology_term_id": "GO:0005634"},
    },
    "class label_value 0": {
        **SEMANTIC,
        "classes": [{**SEMANTIC["classes"][0], "label_value": 0}],
    },
    "repeated class label_value": {
        **SEMANTIC,
        "classes": [SEMANTIC["classes"][0], SEMANTIC["classes"][0]],
    },
    "negative object_count": {**INSTANCE, "object_count": -1},
    "string object_count": {**INSTANCE, "object_count": "59"},
    "method without name": {**INSTANCE, "method": {"version": "1"}},
    "unknown source": {**INSTANCE, "source": "lab"},
}


@pytest.mark.functional
class TestAnnotationErrors:
    def test_missing_dca_is_error(self, image):
        results = _check(image, None)
        assert any("Missing 'dca'" in m for m in _dca_errors(results))
        assert not label_rows(results)[0].passed

    def test_missing_annotation_is_error(self, image):
        results = _check(image, label_dca(None))
        assert any("Missing dca.annotation" in m for m in _dca_errors(results))
        assert not label_rows(results)[0].passed

    @pytest.mark.parametrize("case", sorted(BAD))
    def test_bad_annotation_is_error(self, image, case):
        results = _check(image, label_dca(BAD[case]))
        assert _dca_errors(results), case
        assert not label_rows(results)[0].passed

    def test_annotation_error_keeps_array_findings(self, image):
        # The annotation check runs beside the array model, not inside it.
        add_labels(image, ["nuclei"], chunk_shape=[1, 1, 1, 2, 2], dca=label_dca(None))
        (label,) = label_rows(run(image, "0.3").results)
        assert any(i.loc and i.loc[0] == "dca" for i in label.errors)
        assert any(not i.loc or i.loc[0] != "dca" for i in label.issues)


@pytest.mark.functional
class TestV02Unaffected:
    def test_v02_label_without_dca_passes(self, tmp_path):
        image = tmp_path / "image.ome.zarr"
        shutil.copytree(IMAGE_V02, image)
        add_labels(image, ["nuclei"])
        results = run(image, "0.2").results
        (label,) = label_rows(results)
        assert _dca_errors(results) == []
        assert label.passed

    def test_v02_label_with_bad_annotation_is_not_checked(self, tmp_path):
        image = tmp_path / "image.ome.zarr"
        shutil.copytree(IMAGE_V02, image)
        add_labels(image, ["nuclei"], dca=label_dca({"label_type": "x"}))
        results = run(image, "0.2").results
        assert _dca_errors(results) == []
        assert label_rows(results)[0].passed
