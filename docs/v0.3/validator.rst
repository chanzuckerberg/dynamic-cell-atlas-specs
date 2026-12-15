Validator
=========

``dca-validate --spec-version 0.3`` applies the v0.2 checks, with the v0.3 changes
below. Installation, the CLI, the Python API and the v0.2 checks are described on the
:doc:`v0.2 validator page </v0.2/validator>`.

Tables
------

The validator checks the tables (see :doc:`tables`) of every store it validates from a
few metadata reads: the ``tables/`` listing, each table's ``zarr.json`` and Parquet
footer, and only the key columns where values are needed. v0.2 stores are not checked.

Errors (MUST):

* The store has no ``tables/obs`` condition table, or ``tables/obs`` keeps the v0.2
  ``obs.parquet`` instead of ``table.parquet``; ``tables/obs`` is not a
  ``condition_table``, or another table is.
* ``tables/zarr.json`` is missing; its ``tables`` attribute lists a table with no group,
  or leaves out a group whose ``zarr.json`` carries ngio table attributes (a ``type``
  among ngio's table types, or ``backend`` and ``table_version``). Any other group under
  ``tables/`` is not a table and is ignored.
* A listed table has no ``zarr.json``, or its attributes do not match
  ``$defs/StoreTable`` of the v0.3 schema; ``table.parquet`` is missing or unreadable.
* ``tables/obs`` has no ``zarr_path`` column, a ``zarr_path`` twice, or ``zarr_path``
  values that are not the store's image groups (for a plate, the fields its wells
  declare; for a store whose root is the image group, one row with ``zarr_path``
  ``""``). When ``--wells`` selects some wells, only their fields are checked for a row.
* A table of objects has no ``zarr_path`` or ``label`` column, a ``label`` that is not
  an integer greater than 0, only one of ``parent_label_name`` and ``parent_label``, or
  no ``t`` column while its label image has more than one timepoint. When its
  ``index_type`` is ``"str"``, a string ``label`` is accepted if every value is the
  decimal string of an integer greater than 0, without leading zeros.
* Two rows of a ``masking_roi_table`` share (``zarr_path``, ``t``, ``label``); string
  labels are compared by their integer value.
* A validated image group of a plate has its own ``tables`` group.

Warnings (SHOULD):

* A table of objects in a plate has no ``row``, ``column`` or ``path_in_well`` column.
* A label image of a validated image group has no ``masking_roi_table`` whose ``region``
  names it. Only an instance label image needs an object index, and the metadata does not
  say which label images are instance segmentations, so this is not an error.

Not checked: the columns of a ``generic_table`` with one row per image group, and
whether run-level information is repeated per image group, since the metadata does not
say what a ``generic_table`` holds.
