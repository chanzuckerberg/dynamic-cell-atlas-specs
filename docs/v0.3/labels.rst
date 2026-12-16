Labels and Segmentations
========================

Overview
--------

A **label image** is an integer array that assigns each pixel of an image to an object
or class. It is the stored form of a segmentation. This version specifies:

* the array layout of label images (building on OME-NGFF 0.5 ``labels``),
* a ``dca.annotation`` block that says *what* is segmented and *how* the segmentation
  was made, and
* optional label-inventory columns of the condition table.

Annotation metadata is aligned with the `CZ CryoET Data Portal
<https://cryoetdataportal.czscience.com/>`_ annotation model, so that light-microscopy
segmentations and cryo-ET annotations can be queried with one vocabulary. See
:ref:`v03-labels-cryoet-mapping`.

Scope
~~~~~

This version covers **raster** label images only: instance segmentations and semantic
(class) segmentations, including binary masks. Point, oriented-point and mesh
annotations are out of scope; their CryoET Data Portal counterparts are listed in the
mapping table so that a later version can add them without renaming fields.

Layout
------

Label images follow the `OME-NGFF 0.5 labels specification
<https://ngff.openmicroscopy.org/0.5/#labels-md>`_:

* Label images **MUST** be stored in a ``labels`` group inside the image group they
  annotate, e.g. ``plate.ome.zarr/A/3/0/labels/nuclei/``.
* The ``labels`` group **MUST** list every label image it contains in
  ``ome.labels``.
* Each label image **MUST** be a multiscale group with ``ome.multiscales`` and
  ``ome.image-label`` metadata.
* Each image group **SHOULD** have at most one ``labels`` group. Label images
  **MUST NOT** be written as extra channels of the intensity image.

.. code-block:: text

   A/3/0/                   image group (dca block with channels, floor, ...)
   ├── 0/  1/  2/           intensity image levels
   └── labels/              ome.labels = ["nuclei", "cells"]
       ├── nuclei/          label image group (ome.image-label, dca.annotation)
       │   ├── 0/  1/  2/   label levels
       └── cells/

Names
~~~~~

* Label image names **SHOULD** be lowercase ``snake_case`` and **SHOULD** name the
  segmented object in the plural (``nuclei``, ``cells``, ``cytoplasm``).
* The name is a path, not the identity of the object. What was segmented **MUST** be
  recorded in ``dca.annotation.object`` (below); consumers **MUST NOT** infer the
  object from the name.
* When the same object is segmented more than once on one image (e.g. the depositors'
  segmentation and a segmentation generated during curation), the names **MUST**
  differ. A generated segmentation **SHOULD** use a suffix (e.g. ``nuclei_dca``) and
  leave the plain name to the depositors' label.

Arrays
------

Dimensions
~~~~~~~~~~

* Label arrays **MUST** have five dimensions with the same axis names and order as the
  parent image (``t, c, z, y, x``).
* The ``c`` dimension **MUST** have size 1. A segmentation of several objects is
  several label images, not several channels.
* ``t``, ``z``, ``y`` and ``x`` at level 0 **MUST** have the same size as level 0 of
  the parent image, and the level-0 ``scale`` and ``translation`` **MUST** match the
  parent's, so that pixel ``(t, z, y, x)`` of the label and the image refer to the
  same location. A segmentation computed on a downsampled image **MUST** be upsampled
  to the parent grid before it is stored.
* A label image **MUST** have the same number of resolution levels as its parent
  image, and level *n* of the label **MUST** have the same shape in ``t, z, y, x`` as
  level *n* of the image.

Data type and values
~~~~~~~~~~~~~~~~~~~~

* Label arrays **MUST** be unsigned integers. They **SHOULD** be ``uint32``; ``uint16``
  **MAY** be used when the maximum label value fits.
* ``0`` **MUST** mean background (no object).
* In an **instance** label image, each non-zero value identifies one object. A value
  **MUST NOT** be reused for a different object within the same field of view and
  timepoint. Values **SHOULD** be stable across timepoints for tracked objects.
* In a **semantic** label image, each non-zero value identifies a class. Every value
  used **MUST** be listed in ``dca.annotation.classes``. A binary mask is a semantic
  label image with the single class value ``1``.

Downsampling
~~~~~~~~~~~~

Lower resolution levels **MUST** be produced with a decimation (nearest-neighbour) or
maximum filter, as stated in the :doc:`array standard <array-standard>`. They **MUST
NOT** be produced with a mean filter, which creates label values that do not exist at
level 0.

``image-label`` metadata
~~~~~~~~~~~~~~~~~~~~~~~~

* ``ome.image-label.source.image`` **SHOULD** be set to ``"../../"``, the relative
  path to the parent image group.
* ``ome.image-label.colors`` **MAY** be provided as a display hint. Its absence means
  "use a default colormap".
* For a semantic label image, ``ome.image-label.properties`` **SHOULD** list one entry
  per class with ``label-value`` and a human-readable ``class_name``. The authoritative
  class definition is ``dca.annotation.classes``; ``properties`` is its display mirror.

Annotation Metadata
-------------------

Each label image group **MUST** carry a ``dca`` object in its ``zarr.json``. Unlike an
image group, it does not carry ``channels``, ``normalization_statistics`` or the
experimental-metadata floor; those are inherited from the parent image. It **MUST**
contain:

* ``version`` and ``url``, as for image groups (see :doc:`dca-metadata`), and
* ``annotation``, an object described below. Inside it only ``label_type`` and, by
  label type, ``object`` or ``classes`` are **MUST**.

.. code-block:: json

   {
     "ome": {
       "version": "0.5",
       "multiscales": [ "..." ],
       "image-label": { "version": "0.5", "source": { "image": "../../" } }
     },
     "dca": {
       "version": "0.3",
       "url": "...",
       "annotation": {
         "label_type": "instance",
         "object": { "ontology_term_id": "GO:0005634", "label": "nucleus" },
         "object_count": 59,
         "source": "dca_generated",
         "method_type": "automated",
         "method": {
           "name": "cellpose",
           "version": "3.0.11",
           "description": "Cellpose nuclei model on the DAPI channel",
           "input_channels": [0],
           "parameters": { "model_type": "nuclei", "diameter": 30.0 },
           "workflow": {
             "name": "fractal-cellpose-3-segmentation-task",
             "version": "0.1.1"
           }
         },
         "ground_truth_status": false
       }
     }
   }

Fields
~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 22 14 14 50

   * - Field
     - Type
     - Requirement
     - Description
   * - ``label_type``
     - string
     - **MUST**
     - ``"instance"`` (one value per object) or ``"semantic"`` (one value per class).
   * - ``object``
     - OntologyTerm
     - **MUST** for ``instance``
     - What each instance is, as an ``ontology_term_id`` + ``label`` pair. See
       :ref:`v03-labels-object-terms`.
   * - ``classes``
     - list
     - **MUST** for ``semantic``
     - One entry per non-zero label value: ``label_value`` (integer), plus the
       ``ontology_term_id`` + ``label`` pair of the class. For a binary mask, one entry
       with ``label_value`` 1.
   * - ``object_description``
     - string
     - MAY
     - Free text qualifying the object (e.g. "nuclei of mitotic cells only").
   * - ``object_count``
     - integer
     - **SHOULD**
     - Number of distinct non-zero values in level 0, over all timepoints. For
       ``instance`` this is the number of objects.
   * - ``source``
     - string
     - **SHOULD**
     - Who produced the label image: ``"dataset_author"`` (deposited with the data),
       ``"community"`` (contributed later by a third party) or ``"dca_generated"``
       (produced during curation with a standard method).
   * - ``method_type``
     - string
     - **SHOULD**
     - ``"manual"``, ``"automated"``, ``"hybrid"`` (automated, then manually
       corrected) or ``"simulated"``.
   * - ``method``
     - object
     - **SHOULD**
     - How the label image was produced. See :ref:`v03-labels-method`.
   * - ``ground_truth_status``
     - boolean
     - **SHOULD**
     - ``true`` if this label image is intended as ground truth for training or
       evaluation. Defaults to ``false``.
   * - ``confidence``
     - object
     - MAY
     - Agreement with a ground-truth label image: ``precision`` and ``recall`` as
       fractions in ``[0, 1]``, and ``ground_truth_used``, the path or name of the
       reference label image.
   * - ``method_links``
     - list
     - MAY
     - Links to documentation, code or weights. Each entry: ``link`` (URL),
       ``link_type`` (``"documentation"``, ``"models_weights"``, ``"source_code"``,
       ``"website"`` or ``"other"``) and optional ``name``.
   * - ``publications``
     - list of strings
     - MAY
     - DOIs of publications describing the annotation, as ``doi:`` CURIEs.

.. _v03-labels-object-terms:

Object terms
~~~~~~~~~~~~

``object`` and each ``classes`` entry use the same ``ontology_term_id`` + ``label``
shape as the experimental metadata. The id **MUST** be a CURIE from one of these
ontologies, chosen in this order of preference:

#. **GO** cellular component, for subcellular structures (``GO:0005634`` nucleus,
   ``GO:0005739`` mitochondrion, ``GO:0005737`` cytoplasm).
#. **CL**, for whole cells (``CL:0000000`` cell when the type is not known, a specific
   type such as ``CL:0000236`` B cell when it is); **ZFA**, **FBbt** or **WBbt** cell
   terms for zebrafish, fly or worm.
#. **UBERON**, for multicellular anatomy (e.g. a tissue region or organ); **ZFA**,
   **FBbt**, **WBbt** or **PO** for zebrafish, fly, worm or plant anatomy.
#. **CHEBI**, for chemical entities (e.g. lipid droplets labelled by content).

Two markers replace an id:

* ``"unknown"``: the curator does not know what the objects are.
* ``"unavailable"``: what the objects are is known, but no listed ontology has a term
  for it; ``label`` and ``object_description`` **SHOULD** describe it in free text.

GO, UBERON and CHEBI are also accepted by the CryoET Data Portal for
``annotation_object.id``. CL and the model-organism ontologies are DCA's additions, for
light microscopy; the portal's UniProtKB and CDPO terms are not accepted here yet (a
protein term would be written ``uniprot:<accession>``).

.. _v03-labels-method:

Method
~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 22 14 14 50

   * - Field
     - Type
     - Requirement
     - Description
   * - ``name``
     - string
     - **MUST** if ``method`` is present
     - Name of the algorithm or tool (e.g. ``"cellpose"``, ``"stardist"``,
       ``"CellProfiler"``, ``"manual"``).
   * - ``version``
     - string
     - **SHOULD**
     - Version of the tool, without the name (e.g. ``"3.0.11"``).
   * - ``description``
     - string
     - **SHOULD**
     - Free text summarising the method, as it would appear in a methods section.
   * - ``input_channels``
     - list of integers
     - **SHOULD**
     - Zero-based indices into the parent image's ``dca.channels`` of the channels the
       method was run on.
   * - ``parameters``
     - object
     - MAY
     - Parameters that differ from the tool's defaults, as a flat JSON object.
   * - ``workflow``
     - object
     - MAY
     - Workflow wrapper that ran the tool, if any: ``name`` and ``version`` of the
       task package (e.g. a `Fractal <https://fractal-analytics-platform.github.io/>`_
       task).

Segmentations produced with Fractal tasks
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Fractal tasks write label images in OME-NGFF layout with ``image-label`` metadata, and
these are accepted as written, with two exceptions:

* A Fractal task may write a label array without a channel axis. The stored array
  **MUST** be reshaped to five dimensions with ``c`` of size 1 (see `Dimensions`_).
* Fractal does not write ``dca.annotation``. The pipeline that runs the task **MUST**
  add it. The tool goes in ``method`` (e.g. ``cellpose``), and the Fractal task package
  goes in ``method.workflow``.

A Fractal masking ROI table can serve as the label image's object index if it follows
:doc:`tables` (store root, key columns). Other Fractal tables follow :doc:`tables` too.

Object Tables
-------------

Per-object tables and the object index of a label image follow :doc:`tables`. A label
image's tables name it with ngio's ``region`` (``{"path": "../labels/<label_name>"}``).

.. _v03-labels-inventory:

Label inventory in the condition table
--------------------------------------

``tables/obs`` (see :doc:`tables`) **MAY** have these columns, one value per image group:

.. list-table::
   :header-rows: 1
   :widths: 22 12 66

   * - Column
     - Type
     - Meaning
   * - ``labels``
     - string
     - JSON list of the image group's label image names, in the order of its ``labels``
       index (``ome.labels``), e.g. ``["nuclei", "cells"]``.
   * - ``labels_n_objects``
     - string
     - JSON object ``{"<label_name>": <count>}``: the number of objects of each label
       image, summed over timepoints. A label image that was not counted is left out,
       never recorded as 0.
   * - ``n_frames``
     - int64
     - The image group's number of timepoints; 1 without a ``t`` axis.

When ``labels_n_objects`` gives a count for a label image that also has
``object_count``, the two **SHOULD** agree.

Relation to OME-NGFF RFCs
-------------------------

This page keeps the OME-NGFF 0.5 label layout: label images in the image group's
``labels/`` group, with ``image-label`` metadata. OME-NGFF is replacing that layout:
`RFC-8 <https://ngff.openmicroscopy.org/rfc/8/index.html>`_ (collections) makes label
images nodes that reference their source image, and RFC-18 (labels/pixel type, in
preparation) will describe a label image as an image of categorical values. DCA keeps the
0.5 layout until those proposals are adopted. ``dca.annotation`` records what the 0.5
layout cannot: whether the labels are instances or classes, what they represent, and how
they were made. Under RFC-8 it would become a DCA trait of the label node, without
changing its meaning.

.. _v03-labels-cryoet-mapping:

Mapping to the CryoET Data Portal
---------------------------------

The table maps ``dca.annotation`` to the annotation model of the CryoET Data Portal
(``cdp-meta`` LinkML schema, ``schema/core/v2.0.0/metadata.yaml`` in
`cryoet-data-portal-backend <https://github.com/chanzuckerberg/cryoet-data-portal-backend>`_;
the files declare ``version: 1.1.0``). **Exact** means same meaning and same values.
**Close** means a conversion is needed, and the note gives it.

.. list-table::
   :header-rows: 1
   :widths: 26 30 10 34

   * - DCA ``dca.annotation``
     - CryoET Data Portal
     - Match
     - Note
   * - ``object.ontology_term_id``
     - ``annotation_object.id``
     - close
     - Both are CURIEs. GO, UBERON and CHEBI are shared. DCA's CL and model-organism
       terms have no portal equivalent; the portal's UniProtKB (``UniProtKB:``, which
       DCA would write ``uniprot:``) and CDPO terms are not accepted by DCA yet.
   * - ``object.label``
     - ``annotation_object.name``
     - exact
     -
   * - ``object_description``
     - ``annotation_object.description``
     - exact
     -
   * - (none)
     - ``annotation_object.state``
     - —
     - No DCA field; record a state such as "open" or "closed" in
       ``object_description``.
   * - ``classes[]``
     - one ``Annotation`` per class
     - close
     - The portal stores a semantic segmentation as one binary mask per object class.
       A DCA semantic label image with *n* classes maps to *n* portal annotations,
       each selecting one ``label_value`` (the portal's ``mask_label``).
   * - ``object_count``
     - ``object_count``
     - exact
     -
   * - ``label_type`` = ``instance``
     - shape type ``InstanceSegmentationMask``
     - exact
     - Raster instance labels. (The portal's ``InstanceSegmentation`` is point-based
       and has no DCA equivalent yet.)
   * - ``label_type`` = ``semantic``
     - shape type ``SegmentationMask``
     - close
     - Exact for a binary mask; see ``classes[]`` above for multiple classes.
   * - ``source``
     - ``AnnotationFile.source``
     - close
     - ``dataset_author`` and ``community`` are exact; ``dca_generated`` corresponds
       to ``portal_standard``.
   * - ``method_type``
     - ``method_type``
     - exact
     - Same four values.
   * - ``method.description``
     - ``annotation_method``
     - exact
     - Free text.
   * - ``method.name`` + ``method.version``
     - ``annotation_software``
     - close
     - The portal uses one string; join as ``"<name> <version>"``.
   * - ``method_links[]``
     - ``method_links[]``
     - exact
     - Same ``link_type`` values; DCA ``name`` is the portal's ``custom_name``.
   * - ``ground_truth_status``
     - ``ground_truth_status``
     - exact
     -
   * - ``confidence.precision`` / ``.recall``
     - ``confidence.precision`` / ``.recall``
     - close
     - DCA uses fractions in ``[0, 1]``; the portal schema uses percentages (0–100).
   * - ``confidence.ground_truth_used``
     - ``confidence.ground_truth_used``
     - exact
     -
   * - ``publications``
     - ``annotation_publications``
     - close
     - The portal takes a comma-separated string of DOI / EMPIAR / EMDB / PDB ids.
   * - (none)
     - ``is_curator_recommended``
     - —
     - No DCA equivalent; DCA does not rank alternative segmentations.
   * - (none)
     - ``authors``, ``dates``, ``version``
     - —
     - In DCA these come from the study-level experimental metadata and catalog
       records, not the label image.

Two storage differences matter when converting data, not only metadata:

* **Units.** Portal volumes use ``angstrom``; DCA images use the OME-NGFF unit of the
  acquisition, typically ``micrometer``. Scales are converted (1 µm = 10\ :sup:`4` Å).
* **Grid.** A portal mask is on the grid of a tomogram voxel spacing, not of a stored
  image, and its OME-Zarr has ``z, y, x`` axes. A DCA label image is on the grid of its
  parent image and has five axes.
