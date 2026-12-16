"""
Pydantic models for the ``dca`` block of a v0.3 label image group (docs/v0.3/labels.rst
§ Annotation Metadata).

``DCALabelGroupMetadataV0_3`` mirrors ``docs/v0.3/schema.json`` ``$defs/LabelGroupDCA``
as far as ``annotation`` goes: the block is required, and inside it only
``label_type`` (``"instance"`` | ``"semantic"``), ``object`` for an instance label
image and ``classes`` for a semantic one. The other fields are SHOULD or MAY and are
checked only when present, against the schema's types and values (e.g.
``object_count`` is an integer >= 0, and a present ``method`` has a ``name``).
``tests/validation/versions/v0_3/test_label_annotation_model.py`` checks that the
model and the schema agree.

``check_label_annotation_v0_3`` runs the model on a label group's raw ``dca`` block. It
runs beside the label array model rather than as one of its fields, so that an
annotation error does not hide the array errors (pydantic skips a model's
after-validators once a field fails). ``version`` and ``url`` of the label group's
``dca`` block are not checked here.
"""

from __future__ import annotations

from typing import Annotated, Literal

import pydantic
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictFloat,
    StrictInt,
    StrictStr,
    model_validator,
)

from dca_helpers.validation.result import Issue, Severity

# Spec versions whose label image groups carry dca.annotation (labels.rst, new in v0.3).
LABEL_ANNOTATION_SPEC_VERSIONS: frozenset[str] = frozenset({"0.3"})

# labels.rst § Object terms: GO / CL / UBERON / CHEBI (and ZFA / FBbt / WBbt / PO for
# model organisms) CURIEs, or "unknown" / "unavailable".
OBJECT_TERM_ID_PATTERN = (
    r"^(GO:\d{7}|CL:\d{7}|UBERON:\d{7}|CHEBI:\d+"
    r"|ZFA:\d{7}|FBbt:\d{8}|WBbt:\d{7}|PO:\d{7}|unknown|unavailable)$"
)


class AnnotationObjectTermV0_3(BaseModel):
    """``annotation.object``: what each instance is."""

    model_config = ConfigDict(extra="allow")

    ontology_term_id: StrictStr = Field(pattern=OBJECT_TERM_ID_PATTERN)
    label: StrictStr = Field(min_length=1)


class AnnotationClassV0_3(AnnotationObjectTermV0_3):
    """One ``annotation.classes`` entry: a label value and its class."""

    label_value: StrictInt = Field(gt=0)


class AnnotationWorkflowV0_3(BaseModel):
    model_config = ConfigDict(extra="allow")

    name: StrictStr
    version: StrictStr = None


class AnnotationMethodV0_3(BaseModel):
    """``annotation.method``; when present, ``name`` is required."""

    model_config = ConfigDict(extra="allow")

    name: StrictStr = Field(min_length=1)
    version: StrictStr = None
    description: StrictStr = None
    input_channels: list[StrictInt] = None
    parameters: dict = None
    workflow: AnnotationWorkflowV0_3 = None

    @model_validator(mode="after")
    def check_input_channels(self) -> "AnnotationMethodV0_3":
        if any(i < 0 for i in self.input_channels or []):
            raise ValueError("method.input_channels are zero-based channel indices")
        return self


class AnnotationConfidenceV0_3(BaseModel):
    model_config = ConfigDict(extra="allow")

    precision: StrictFloat | StrictInt = Field(default=None, ge=0, le=1)
    recall: StrictFloat | StrictInt = Field(default=None, ge=0, le=1)
    ground_truth_used: StrictStr = None


class AnnotationMethodLinkV0_3(BaseModel):
    model_config = ConfigDict(extra="allow")

    link: StrictStr
    link_type: Literal[
        "documentation", "models_weights", "source_code", "website", "other"
    ]
    name: StrictStr = None


class AnnotationV0_3(BaseModel):
    """``dca.annotation`` of a label image group."""

    model_config = ConfigDict(extra="allow")

    label_type: Literal["instance", "semantic"]
    object: AnnotationObjectTermV0_3 = None
    classes: list[AnnotationClassV0_3] = Field(default=None, min_length=1)
    object_description: StrictStr = None
    object_count: StrictInt = Field(default=None, ge=0)
    source: Literal["dataset_author", "community", "dca_generated"] = None
    method_type: Literal["manual", "automated", "hybrid", "simulated"] = None
    method: AnnotationMethodV0_3 = None
    ground_truth_status: StrictBool = None
    confidence: AnnotationConfidenceV0_3 = None
    method_links: list[AnnotationMethodLinkV0_3] = None
    publications: list[Annotated[StrictStr, Field(pattern=r"^doi:10\..+/.+$")]] = None

    @model_validator(mode="after")
    def check_kind_fields(self) -> "AnnotationV0_3":
        if self.label_type == "instance" and self.object is None:
            raise ValueError(
                "dca.annotation.object is required for an instance label image "
                "(labels.rst § Fields)"
            )
        if self.label_type == "semantic" and self.classes is None:
            raise ValueError(
                "dca.annotation.classes is required for a semantic label image "
                "(labels.rst § Fields)"
            )
        values = [c.label_value for c in self.classes or []]
        repeated = sorted({v for v in values if values.count(v) > 1})
        if repeated:
            raise ValueError(
                f"dca.annotation.classes repeats label_value {repeated}; each class "
                "has its own label value"
            )
        return self


class DCALabelGroupMetadataV0_3(BaseModel):
    """The ``dca`` block of a v0.3 label image group (only ``annotation`` is checked)."""

    model_config = ConfigDict(extra="allow")

    annotation: AnnotationV0_3

    @model_validator(mode="before")
    @classmethod
    def check_annotation_present(cls, data: object) -> object:
        if isinstance(data, dict) and "annotation" not in data:
            raise ValueError(
                "Missing dca.annotation; every v0.3 label image group MUST have one "
                "(labels.rst § Annotation Metadata)"
            )
        return data


def check_label_annotation_v0_3(dca: object) -> "list[Issue]":
    """ERROR issues for a v0.3 label image group's raw ``dca`` block: missing, or
    an ``annotation`` that fails ``DCALabelGroupMetadataV0_3``."""
    if dca is None:
        return [
            Issue(
                loc=("dca",),
                message=(
                    "Missing 'dca' key in the label image group's zarr.json; a v0.3 "
                    "label image group MUST have a 'dca' object with an 'annotation' "
                    "block (labels.rst § Annotation Metadata)"
                ),
                severity=Severity.ERROR,
            )
        ]
    try:
        DCALabelGroupMetadataV0_3.model_validate(dca)
    except pydantic.ValidationError as exc:
        issues = []
        for e in exc.errors(include_url=False):
            loc = ("dca", *e.get("loc", ()))
            message = e.get("msg", "").removeprefix("Value error, ")
            if e.get("type") == "missing":
                message = f"{'.'.join(str(p) for p in loc)}: {message}"
            issues.append(Issue(loc=loc, message=message, severity=Severity.ERROR))
        return issues
    return []
