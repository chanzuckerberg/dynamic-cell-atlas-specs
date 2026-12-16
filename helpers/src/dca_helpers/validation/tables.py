"""
Store-level table checks (docs/v0.3/tables.rst; listed in docs/v0.3/validator.rst),
for v0.3 stores only.

Every table is an ngio table at the store root, ``<store>/tables/<name>/``, and
``<store>/tables/obs`` is the store's condition table. These checks run once per
store, after its image groups are validated, from a few metadata reads: the
``tables/`` listing, each table group's ``zarr.json``, each ``table.parquet`` footer,
and, for a table of objects, one label image's ``zarr.json`` and level-0 array
metadata. Column values are read only where a rule needs them, and then only the key
columns: ``zarr_path`` of the condition table, and ``zarr_path`` / ``t`` / ``label``
of an object index (``label`` of a ``feature_table`` only when the Parquet statistics
cannot show that every label is > 0).

ERROR (MUST):

* the store has no ``tables/obs`` condition table, or ``tables/obs`` keeps the v0.2
  ``obs.parquet`` instead of ``table.parquet``; ``tables/obs`` is not a
  ``condition_table``, or another table is one;
* ``tables/zarr.json`` is missing, or its ``tables`` attribute lists a table with no
  group, or leaves out a group whose ``zarr.json`` carries ngio table attributes (a
  ``type`` among ngio's table types, or ``backend`` and ``table_version``). Any other
  group under ``tables/`` (no ``zarr.json``, or one without table attributes) is not
  a table and is ignored;
* a listed table group has no ``zarr.json``, or its attributes fail ``StoreTable``
  (``versions/v0_3/tables.py``);
* ``table.parquet`` is missing or unreadable;
* the condition table has no ``zarr_path`` column, a ``zarr_path`` twice, or a set of
  ``zarr_path`` values that differs from the store's image groups (for an HCS plate,
  the declared fields of its wells; a store whose root is the image group has one
  row, with ``zarr_path`` ``""``). When only some wells were opened (``--wells``, or
  a well that failed to open), only the presence of the opened wells' fields is
  checked;
* a table of objects (``feature_table``, ``masking_roi_table``) has no ``zarr_path``
  or ``label`` column, a ``label`` that is not an integer or is null or <= 0 (with
  ``index_type`` ``"str"``, a string ``label`` holding the decimal string of an integer
  > 0 without leading zeros is accepted), only one
  of ``parent_label_name`` / ``parent_label``, or no ``t`` column while its label
  image has more than one timepoint (read from the first validated image group that
  has that label image; skipped when none does);
* a ``masking_roi_table`` has two rows with the same (``zarr_path``, ``t``,
  ``label``) (``t`` left out of the key when the table has no ``t`` column);
* a validated image group of an HCS plate has its own ``tables`` group (reported by
  the caller; for a store whose root is the image group, the two locations are the
  same);
* the condition table has a label-inventory column (labels.rst § Label inventory in
  the condition table) whose values do not parse: ``labels`` not a JSON list of
  strings, ``labels_n_objects`` not a JSON object of integers >= 0, ``n_frames`` not
  an integer >= 1 (null values are accepted). Only these columns, and ``zarr_path``,
  are read.

WARNING (SHOULD):

* a table of objects in a plate store lacks ``row``, ``column`` or ``path_in_well``;
* a label image of a validated image group has no ``masking_roi_table`` whose
  ``region`` is ``../labels/<label_name>``, unless its ``dca.annotation.label_type``
  is ``"semantic"`` in every validated image group that has it (an object index is
  recommended for instance label images only; a missing or unreadable annotation
  counts as instance);
* ``labels_n_objects`` gives a count for a label image of a validated image group
  that differs from that label image's ``dca.annotation.object_count``.
"""

from __future__ import annotations

import io
import json
import os
from collections import Counter
from collections.abc import Collection, Iterable

import obstore
import obstore.exceptions as _obs_exc
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import pydantic

from dca_helpers.validation.discovery import _is_s3, _s3_store, open_zarr_group
from dca_helpers.validation.result import Issue, Severity
from dca_helpers.validation.versions.v0_3.tables import (
    OBJECT_TABLE_TYPES,
    TABLE_TYPES,
    StoreTableV0_3,
)

# Spec versions that define store-level tables (tables.rst, new in v0.3).
TABLES_SPEC_VERSIONS: frozenset[str] = frozenset({"0.3"})

_NOT_FOUND = (FileNotFoundError, _obs_exc.NotFoundError)
_PLATE_KEY_COLUMNS = ("row", "column", "path_in_well")
_REGION_PREFIX = "../labels/"
# labels.rst § Label inventory in the condition table: optional tables/obs columns.
_INVENTORY_JSON_COLUMNS = ("labels", "labels_n_objects")
_INVENTORY_COLUMNS = (*_INVENTORY_JSON_COLUMNS, "n_frames")
_EXAMPLES = 5


def _err(loc: tuple, message: str) -> Issue:
    return Issue(loc=loc, message=message, severity=Severity.ERROR)


def _warn(loc: tuple, message: str) -> Issue:
    return Issue(loc=loc, message=message, severity=Severity.WARNING)


def _some(values: Iterable) -> str:
    """A sorted, truncated rendering of `values` for an issue message."""
    items = sorted(values, key=str)
    shown = ", ".join(repr(v) for v in items[:_EXAMPLES])
    more = len(items) - _EXAMPLES
    return f"{shown} (and {more} more)" if more > 0 else shown


def _join(base: str, *parts: str) -> str:
    return "/".join([base.rstrip("/"), *(p for p in parts if p)])


# ---------------------------------------------------------------------------
# Store access (local or S3 via obstore)
# ---------------------------------------------------------------------------


def _list_child_dirs(path: str) -> "list[str] | None":
    """Names of the sub-groups (directories / common prefixes) under `path`, or
    None when nothing exists there. One LIST call on S3."""
    if _is_s3(path):
        store, key = _s3_store(path)
        listing = obstore.list_with_delimiter(store, prefix=f"{key.rstrip('/')}/")
        if not listing["common_prefixes"] and not listing["objects"]:
            return None
        return sorted(
            p.rstrip("/").rsplit("/", 1)[-1] for p in listing["common_prefixes"]
        )
    if not os.path.isdir(path):
        return None
    return sorted(e.name for e in os.scandir(path) if e.is_dir())


def _exists(path: str) -> bool:
    if _is_s3(path):
        store, key = _s3_store(path)
        try:
            obstore.head(store, key)
        except _obs_exc.NotFoundError:
            return False
        return True
    return os.path.isfile(path)


class _ObstoreFile(io.RawIOBase):
    """A seekable file over an obstore reader, so pyarrow reads only the byte
    ranges it asks for (the footer, then the projected column chunks)."""

    def __init__(self, reader: "obstore.ReadableFile") -> None:
        self._reader = reader

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def seek(self, offset: int, whence: int = 0) -> int:
        return self._reader.seek(offset, whence)

    def tell(self) -> int:
        return self._reader.tell()

    def read(self, size: int = -1) -> bytes:
        return bytes(self._reader.read(None if size is None or size < 0 else size))

    def readinto(self, buffer) -> int:
        data = self.read(len(buffer))
        buffer[: len(data)] = data
        return len(data)


def _open_parquet(path: str) -> pq.ParquetFile:
    """Open a Parquet file, reading only its footer."""
    if _is_s3(path):
        store, key = _s3_store(path)
        return pq.ParquetFile(_ObstoreFile(obstore.open_reader(store, key)))
    return pq.ParquetFile(path)


def _group_attrs(path: str) -> dict:
    """The attributes of the group at `path`; raises a _NOT_FOUND error when it
    has no zarr.json."""
    return dict(open_zarr_group(path).attrs)


def has_tables_group(image_path: str) -> bool:
    """Whether an image group has its own ``tables`` group (one GET)."""
    try:
        open_zarr_group(_join(image_path, "tables"))
    except Exception:
        return False
    return True


def _label_time_size(label_path: str) -> "int | None":
    """The t size of a label image's level 0, from its zarr.json and its level-0
    array's metadata; 1 when it has no time axis, None when unreadable."""
    try:
        group = open_zarr_group(label_path)
        ms = dict(group.attrs)["ome"]["multiscales"][0]
        axes = ms["axes"]
        t_index = next(
            (
                i
                for i, a in enumerate(axes)
                if a.get("type") == "time" or str(a.get("name", "")).lower() == "t"
            ),
            None,
        )
        if t_index is None:
            return 1
        return int(group[ms["datasets"][0]["path"]].shape[t_index])
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Column checks
# ---------------------------------------------------------------------------


def _label_stats(pf: pq.ParquetFile) -> "tuple[object, int] | None":
    """(min, null count) of the ``label`` column from the row-group statistics,
    or None when any row group lacks them."""
    md = pf.metadata
    idx = next(
        (i for i in range(md.num_columns) if md.schema.column(i).path == "label"),
        None,
    )
    if idx is None:
        return None
    low, nulls = None, 0
    for rg in range(md.num_row_groups):
        if md.row_group(rg).num_rows == 0:
            continue
        stats = md.row_group(rg).column(idx).statistics
        if stats is None or not stats.has_min_max or not stats.has_null_count:
            return None
        low = stats.min if low is None else min(low, stats.min)
        nulls += stats.null_count
    return (1 if low is None else low), nulls


def _bad_label_count(pf: pq.ParquetFile, column: "pa.ChunkedArray | None") -> int:
    """Rows whose ``label`` is null or <= 0."""
    if column is None:
        stats = _label_stats(pf)
        if stats is not None and stats[0] > 0 and stats[1] == 0:
            return 0
        column = pf.read(columns=["label"]).column(0)
    nonpositive = pc.sum(pc.less_equal(column, 0)).as_py() or 0
    return column.null_count + nonpositive


def _is_integer(dtype: pa.DataType) -> bool:
    if pa.types.is_dictionary(dtype):
        dtype = dtype.value_type
    return pa.types.is_integer(dtype)


def _is_string(dtype: pa.DataType) -> bool:
    if pa.types.is_dictionary(dtype):
        dtype = dtype.value_type
    return pa.types.is_string(dtype) or pa.types.is_large_string(dtype)


def _parse_str_labels(column: pa.ChunkedArray) -> "tuple[pa.ChunkedArray, int]":
    """String labels (index_type "str") as int64, and the count of rows whose
    label is null or not the canonical decimal string of an integer > 0 (no sign,
    no leading zeros: "1", not "01"). Other values become null."""
    column = pc.cast(column, pa.string())
    ok = pc.fill_null(pc.match_substring_regex(column, r"^[1-9][0-9]{0,17}$"), False)
    parsed = pc.cast(pc.if_else(ok, column, pa.scalar(None, pa.string())), pa.int64())
    bad = pc.sum(pc.invert(ok)).as_py() or 0
    return parsed, bad


def _check_condition_table(
    pf: pq.ParquetFile,
    image_groups: "Collection[str] | None",
    image_groups_complete: bool,
) -> list[Issue]:
    loc = ("tables", "obs")
    if "zarr_path" not in pf.schema_arrow.names:
        return [_err(loc, "tables/obs has no 'zarr_path' column")]
    if image_groups is None:
        rows = pf.metadata.num_rows
        if rows != 1:
            return [
                _err(
                    loc,
                    f"tables/obs has {rows} rows; a store whose root is its image "
                    f"group has one image group, so one row",
                )
            ]
        value = pf.read(columns=["zarr_path"]).column(0)[0].as_py()
        if value != "":
            return [
                _err(
                    loc + ("zarr_path",),
                    f"tables/obs has zarr_path {value!r}; the zarr_path of an image "
                    f"group that is the store root is the empty string ''",
                )
            ]
        return []
    values = pf.read(columns=["zarr_path"]).column(0).to_pylist()
    issues: list[Issue] = []
    duplicates = [v for v, n in Counter(values).items() if n > 1]
    if duplicates:
        issues.append(
            _err(
                loc + ("zarr_path",),
                f"tables/obs has more than one row for zarr_path {_some(duplicates)}",
            )
        )
    present = set(values)
    missing = set(image_groups) - present
    if missing:
        issues.append(
            _err(
                loc + ("zarr_path",),
                f"tables/obs has no row for {len(missing)} image group(s): "
                f"{_some(missing)}",
            )
        )
    if image_groups_complete:
        extra = present - set(image_groups)
        if extra:
            issues.append(
                _err(
                    loc + ("zarr_path",),
                    f"tables/obs has rows for {len(extra)} zarr_path value(s) that "
                    f"are not image groups of the store: {_some(extra)}",
                )
            )
    return issues


def _check_object_table(
    name: str,
    table_type: str,
    pf: pq.ParquetFile,
    *,
    is_plate: bool,
    label_t_size: "int | None",
    index_type: "str | None" = None,
) -> list[Issue]:
    loc = ("tables", name)
    schema = pf.schema_arrow
    columns = set(schema.names)
    issues: list[Issue] = []
    for key in ("zarr_path", "label"):
        if key not in columns:
            issues.append(
                _err(loc + (key,), f"{table_type} tables/{name} has no '{key}' column")
            )

    label_type = schema.field("label").type if "label" in columns else None
    str_labels = (
        label_type is not None and index_type == "str" and _is_string(label_type)
    )
    label_ok = str_labels or (label_type is not None and _is_integer(label_type))
    if label_type is not None and not label_ok:
        issues.append(
            _err(
                loc + ("label",),
                f"'label' of tables/{name} must be an integer column (or, with "
                f"index_type 'str', a string column of integers), got {label_type}",
            )
        )

    if ("parent_label_name" in columns) != ("parent_label" in columns):
        issues.append(
            _err(
                loc,
                f"tables/{name} has only one of 'parent_label_name' and "
                f"'parent_label'; they are given together or not at all",
            )
        )

    if is_plate:
        missing = [c for c in _PLATE_KEY_COLUMNS if c not in columns]
        if missing:
            issues.append(
                _warn(
                    loc,
                    f"tables/{name} in a plate should have the key columns "
                    f"{missing}",
                )
            )

    if "t" not in columns and label_t_size is not None and label_t_size > 1:
        issues.append(
            _err(
                loc + ("t",),
                f"tables/{name} has no 't' column, but its label image has "
                f"{label_t_size} timepoints",
            )
        )

    label_column = None
    str_bad = 0
    if str_labels:
        label_column, str_bad = _parse_str_labels(pf.read(columns=["label"]).column(0))
    if table_type == "masking_roi_table" and {"zarr_path", "label"} <= columns:
        keys = [k for k in ("zarr_path", "t", "label") if k in columns]
        key_table = pf.read(columns=keys)
        if str_labels:
            # Compare the parsed integers (string labels are canonical).
            key_table = key_table.set_column(keys.index("label"), "label", label_column)
        distinct = key_table.group_by(keys).aggregate([]).num_rows
        repeated = key_table.num_rows - distinct
        if repeated:
            issues.append(
                _err(
                    loc,
                    f"object index tables/{name} has {repeated} row(s) that repeat "
                    f"another row's ({', '.join(keys)})",
                )
            )
        label_column = key_table.column("label")

    if str_labels:
        if str_bad:
            issues.append(
                _err(
                    loc + ("label",),
                    f"tables/{name} has {str_bad} row(s) whose 'label' is not the "
                    f"decimal string of an integer > 0, without leading zeros",
                )
            )
    elif label_ok:
        bad = _bad_label_count(pf, label_column)
        if bad:
            issues.append(
                _err(
                    loc + ("label",),
                    f"tables/{name} has {bad} row(s) whose 'label' is null or <= 0",
                )
            )
    return issues


def _parse_inventory(column: str, value: str) -> object:
    """The parsed value of a label-inventory JSON cell, or None when it does not
    parse as the column requires."""
    try:
        parsed = json.loads(value)
    except ValueError:
        return None
    if column == "labels":
        ok = isinstance(parsed, list) and all(isinstance(n, str) for n in parsed)
    else:
        ok = isinstance(parsed, dict) and all(
            isinstance(n, int) and not isinstance(n, bool) and n >= 0
            for n in parsed.values()
        )
    return parsed if ok else None


def _check_label_inventory(
    pf: pq.ParquetFile,
    label_annotations: "dict[str, dict[str, dict | None]]",
) -> list[Issue]:
    """The label-inventory columns of the condition table, when present."""
    schema = pf.schema_arrow
    present = [c for c in _INVENTORY_COLUMNS if c in schema.names]
    if not present:
        return []
    issues: list[Issue] = []
    readable = []
    for column in present:
        dtype = schema.field(column).type
        ok = _is_integer(dtype) if column == "n_frames" else _is_string(dtype)
        if ok:
            readable.append(column)
        else:
            kind = "an int64" if column == "n_frames" else "a string (JSON)"
            issues.append(
                _err(
                    ("tables", "obs", column),
                    f"tables/obs column '{column}' must be {kind} column, got {dtype}",
                )
            )
    if not readable:
        return issues
    has_key = "zarr_path" in schema.names
    table = pf.read(columns=readable + (["zarr_path"] if has_key else []))
    zarr_paths = (
        table.column("zarr_path").to_pylist() if has_key else [None] * table.num_rows
    )

    counts: dict[str, dict] = {}
    for column in readable:
        values = table.column(column).to_pylist()
        bad = []
        for zp, value in zip(zarr_paths, values):
            if value is None:
                continue
            if column == "n_frames":
                if value < 1:
                    bad.append(zp)
                continue
            parsed = _parse_inventory(column, value)
            if parsed is None:
                bad.append(zp)
            elif column == "labels_n_objects" and zp is not None:
                counts[zp] = parsed
        if bad:
            rule = {
                "labels": "a JSON list of label image names",
                "labels_n_objects": "a JSON object of object counts (integers >= 0)",
                "n_frames": "an integer >= 1",
            }[column]
            issues.append(
                _err(
                    ("tables", "obs", column),
                    f"tables/obs has {len(bad)} row(s) whose '{column}' is not "
                    f"{rule}: zarr_path {_some(str(z) for z in bad)}",
                )
            )

    for zp, by_label in sorted(label_annotations.items()):
        for label, annotation in sorted(by_label.items()):
            expected = (annotation or {}).get("object_count")
            given = counts.get(zp, {}).get(label)
            if (
                isinstance(expected, int)
                and not isinstance(expected, bool)
                and given is not None
                and given != expected
            ):
                issues.append(
                    _warn(
                        ("tables", "obs", "labels_n_objects"),
                        f"tables/obs labels_n_objects gives {given} objects for "
                        f"label image '{label}' of {zp!r}, but its "
                        f"dca.annotation.object_count is {expected}",
                    )
                )
    return issues


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def _region_label(attrs: dict) -> "str | None":
    region = attrs.get("region")
    path = region.get("path") if isinstance(region, dict) else None
    if isinstance(path, str) and path.startswith(_REGION_PREFIX):
        label = path[len(_REGION_PREFIX) :]
        if label and "/" not in label:
            return label
    return None


def _looks_like_table(attrs: dict) -> bool:
    """Whether a group's attributes carry ngio table attributes."""
    return attrs.get("type") in TABLE_TYPES or {"backend", "table_version"} <= set(
        attrs
    )


def _unlisted_tables(tables_path: str, names: Iterable[str]) -> list[str]:
    """The groups among `names` that look like tables (``obs`` always does: the
    name is reserved for the condition table). Other groups are not tables."""
    found = []
    for name in names:
        if name == "obs":
            found.append(name)
            continue
        try:
            attrs = _group_attrs(_join(tables_path, name))
        except _obs_exc.BaseError:
            raise
        except Exception:
            continue
        if _looks_like_table(attrs):
            found.append(name)
    return found


def _check_listing(
    tables_path: str, present: list[str]
) -> "tuple[list[Issue], list[str]]":
    """Issues of the ``tables/zarr.json`` listing, and the table groups to check:
    the listed ones that exist, plus any unlisted group that looks like a table."""
    loc = ("tables", "zarr.json")
    try:
        attrs = _group_attrs(tables_path)
    except _NOT_FOUND:
        issue = _err(
            loc,
            "tables/ has no zarr.json; it must list every table of the store "
            "in a 'tables' attribute",
        )
        return [issue], _unlisted_tables(tables_path, present)
    listed = attrs.get("tables")
    if not isinstance(listed, list) or not all(isinstance(n, str) for n in listed):
        issue = _err(loc, "tables/zarr.json must have a 'tables' list of names")
        return [issue], _unlisted_tables(tables_path, present)
    issues = []
    absent = set(listed) - set(present)
    if absent:
        issues.append(
            _err(
                loc,
                f"tables/zarr.json lists table(s) with no group: {_some(absent)}",
            )
        )
    unlisted = _unlisted_tables(tables_path, sorted(set(present) - set(listed)))
    if unlisted:
        issues.append(
            _err(
                loc,
                f"tables/zarr.json does not list table group(s): {_some(unlisted)}",
            )
        )
    tables = sorted((set(listed) & set(present)) | set(unlisted))
    return issues, tables


def _model_issues(name: str, attrs: dict) -> list[Issue]:
    try:
        StoreTableV0_3.model_validate(attrs)
    except pydantic.ValidationError as exc:
        issues = []
        for e in exc.errors(include_url=False):
            loc = tuple(e.get("loc", ()))
            message = f"tables/{name}: {e.get('msg', '').removeprefix('Value error, ')}"
            if e.get("type") == "missing" and loc:
                message += ": " + ".".join(str(p) for p in loc)
            issues.append(_err(("tables", name, *loc), message))
        return issues
    return []


def check_store_tables(
    store_path: str,
    *,
    is_plate: bool,
    image_groups: "Collection[str] | None",
    image_groups_complete: bool,
    labels_by_image: "dict[str, set[str]]",
    label_annotations: "dict[str, dict[str, dict | None]] | None" = None,
) -> list[Issue]:
    """Check a v0.3 store's tables (see the module docstring).

    image_groups: the store's image groups as ``zarr_path`` values, relative to the
        store root (an HCS plate's declared on-disk fields, e.g. ``A/1/0``); None for
        a store whose root is its single image group.
    image_groups_complete: whether image_groups is every image group of the store;
        when False only their presence in the condition table is checked.
    labels_by_image: label image names of each validated image group, keyed by
        ``zarr_path`` (``""`` for a store whose root is the image group).
    label_annotations: the raw ``dca.annotation`` (None when missing or unreadable)
        of each validated label image, keyed by ``zarr_path`` then label name; already
        read by the label checks. Absent entries count as missing annotations.
    """
    try:
        return _check_store_tables(
            store_path,
            is_plate=is_plate,
            image_groups=image_groups,
            image_groups_complete=image_groups_complete,
            labels_by_image=labels_by_image,
            label_annotations=label_annotations or {},
        )
    except _obs_exc.BaseError as exc:
        return [
            _err(
                ("tables", "s3_io"),
                f"S3 access error (network/throttling/auth) reading tables: {exc}",
            )
        ]


def _check_store_tables(
    store_path: str,
    *,
    is_plate: bool,
    image_groups: "Collection[str] | None",
    image_groups_complete: bool,
    labels_by_image: "dict[str, set[str]]",
    label_annotations: "dict[str, dict[str, dict | None]]",
) -> list[Issue]:
    issues: list[Issue] = []
    tables_path = _join(store_path, "tables")
    present = _list_child_dirs(tables_path)
    tables: list[str] = []
    if present is not None:
        listing_issues, tables = _check_listing(tables_path, present)
        issues.extend(listing_issues)

    indexed_labels: set[str] = set()
    obs_ok = False
    for name in tables:
        table_path = _join(tables_path, name)
        loc = ("tables", name)
        try:
            attrs = _group_attrs(table_path)
        except _NOT_FOUND:
            issues.append(_err(loc, f"tables/{name}/ has no zarr.json"))
            continue
        except Exception as exc:
            issues.append(_err(loc, f"tables/{name}/zarr.json is unreadable: {exc}"))
            continue
        issues.extend(_model_issues(name, attrs))
        table_type = attrs.get("type")

        if name == "obs":
            if table_type != "condition_table":
                issues.append(
                    _err(
                        loc + ("type",),
                        f"tables/obs is reserved for the condition table; its type "
                        f"must be 'condition_table', got {table_type!r}",
                    )
                )
            obs_ok = True
        elif table_type == "condition_table":
            issues.append(
                _err(
                    loc + ("type",),
                    f"tables/{name} is a condition_table; a store has exactly one, "
                    f"tables/obs",
                )
            )

        parquet_path = _join(table_path, "table.parquet")
        try:
            pf = _open_parquet(parquet_path)
        except _NOT_FOUND:
            if name == "obs" and _exists(_join(table_path, "obs.parquet")):
                message = (
                    "tables/obs has the v0.2 obs.parquet instead of table.parquet; "
                    "a v0.3 condition table keeps its data in "
                    "tables/obs/table.parquet, the file ngio reads"
                )
            else:
                message = f"tables/{name} has no table.parquet"
            issues.append(_err(loc + ("table.parquet",), message))
            continue
        except _obs_exc.BaseError:
            raise
        except Exception as exc:
            issues.append(
                _err(
                    loc + ("table.parquet",),
                    f"tables/{name}/table.parquet is unreadable: {exc}",
                )
            )
            continue

        if name == "obs":
            issues.extend(
                _check_condition_table(pf, image_groups, image_groups_complete)
            )
            issues.extend(_check_label_inventory(pf, label_annotations))
        if table_type in OBJECT_TABLE_TYPES:
            label = _region_label(attrs)
            if table_type == "masking_roi_table" and label is not None:
                indexed_labels.add(label)
            sample = next(
                (g for g, names in labels_by_image.items() if label in names), None
            )
            t_size = (
                _label_time_size(_join(store_path, sample, "labels", label))
                if sample is not None
                else None
            )
            issues.extend(
                _check_object_table(
                    name,
                    table_type,
                    pf,
                    is_plate=is_plate,
                    label_t_size=t_size,
                    index_type=attrs.get("index_type"),
                )
            )

    if not obs_ok:
        issues.append(
            _err(
                ("tables", "obs"),
                "the store has no tables/obs condition table; every v0.3 store "
                "has one, with one row per image group",
            )
        )

    all_labels = set().union(*labels_by_image.values()) if labels_by_image else set()
    for label in sorted(all_labels - indexed_labels):
        if _is_semantic(label, labels_by_image, label_annotations):
            continue
        issues.append(
            _warn(
                ("tables", f"{label}_ROI_table"),
                f"label image '{label}' has no object index (a masking_roi_table "
                f"with region '../labels/{label}'); an instance label image "
                f"should have one",
            )
        )
    return issues


def _is_semantic(
    label: str,
    labels_by_image: "dict[str, set[str]]",
    label_annotations: "dict[str, dict[str, dict | None]]",
) -> bool:
    """Whether `label` is a semantic label image in every validated image group that
    has it, by its dca.annotation.label_type (a missing annotation is not)."""
    return all(
        (label_annotations.get(g, {}).get(label) or {}).get("label_type") == "semantic"
        for g, names in labels_by_image.items()
        if label in names
    )
