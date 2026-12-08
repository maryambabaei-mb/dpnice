"""Declarative description of a tabular dataset.

A :class:`DatasetSpec` says *what a CSV means* — which column is the target,
which columns are categorical, which features a counterfactual is allowed to
touch and what it costs to touch them. It carries no data. Loading a spec into
arrays is :func:`dataloader.loader.load_dataset`'s job.

Everything here is per-dataset domain knowledge, so it lives in the registry
next to the dataset it describes rather than being inferred at load time.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Optional, Sequence


@dataclass(frozen=True)
class DatasetSpec:
    """How to turn ``dataset/<filename>`` into a supervised learning problem.

    Attributes
    ----------
    name
        Registry key, also the artifact directory name.
    target
        Column holding the label.
    filename
        CSV basename inside the dataset directory. Defaults to ``<name>.csv``.
    positive_class
        Raw value of ``target`` that maps to label ``1``. ``None`` means the
        column is already 0/1 (or otherwise numeric) and is cast as-is.
    positive_threshold
        For a continuous target: label ``1`` where the column exceeds this
        value. Mutually exclusive with ``positive_class``.
    favourable_class
        The label a counterfactual should aim for — "loan granted", "no
        recidivism". Unused during training; stored for CF generation later.
    categorical, numerical
        Explicit column lists. Either may be ``None``, in which case the
        remaining columns are split by pandas dtype (object/bool/category ->
        categorical, everything else -> numerical).
    drop
        Columns removed before anything else (IDs, leakage, weights).
    immutable
        Features a counterfactual may **not** change (age, race, sex). Becomes
        the inverse of the ``changeable`` mask.
    change_cost
        Per-feature cost of changing a feature, defaulting to
        ``default_change_cost``. Higher means "harder to act on".
    na_values
        Extra sentinel values read as missing (HELOC's ``-9``/``-8``/``-7``).
    exclude_rows
        ``{column: (values, ...)}`` of rows to drop before fitting, for levels
        too rare to model.
    """

    name: str
    target: str
    filename: Optional[str] = None
    positive_class: Any = None
    #: Binarise a *continuous* target at a threshold: label 1 where the column
    #: is strictly greater. For a target that is already a pair of labels, use
    #: ``positive_class`` instead; setting both is an error. Stored as a plain
    #: number so the split is reproducible and visible in the spec rather than
    #: recomputed per run -- a median taken inside the loader would shift with
    #: the split and silently relabel records between seeds.
    positive_threshold: Optional[float] = None
    favourable_class: int = 1

    categorical: Optional[Sequence[str]] = None
    numerical: Optional[Sequence[str]] = None
    drop: Sequence[str] = ()

    immutable: Sequence[str] = ()
    change_cost: Mapping[str, float] = field(default_factory=dict)
    default_change_cost: float = 1.0

    na_values: Sequence[Any] = ()
    #: Rows to exclude, as ``{column: (values, ...)}``. Applied after ``drop``
    #: and before anything is fitted, so an excluded row is absent from the
    #: split, the encoder's codebook and every artifact downstream. Use it for
    #: levels too rare to model rather than editing the CSV: a level with one
    #: record cannot be learned, cannot be split across train/test/eval, and
    #: would sit in the declared domain as a category the codebook may not even
    #: carry. Keeping the exclusion here means it travels with the spec and
    #: survives re-syncing the raw data, which editing the file does not.
    exclude_rows: Mapping[str, Sequence[Any]] = field(default_factory=dict)
    description: str = ""

    # The feature domain as *declared* from documentation, keyed by column:
    #
    #     "age":   ("int",   18, 100)      numeric, integer-valued, in [18, 100]
    #     "ratio": ("float", 0.0, 1.0)     numeric, continuous
    #     "race":  ("1", "2", "3")         categorical, the complete level list
    #
    # This is what the privacy mechanisms treat as public: Laplace sensitivity,
    # the range values are clipped back into, randomised response's level
    # count, the scale the distance metric normalises by. A column left out
    # falls back to what the data happens to contain, and
    # :class:`dataloader.domain.PublicDomain` records that it did, because a
    # bound read off the data is not covered by the epsilon that is quoted for
    # the mechanism using it. See dataloader/domain.py.
    #
    # A plain ``None`` default rather than a factory: it becomes a class
    # attribute, so specs pickled before this field existed still resolve it.
    domain: Optional[Mapping[str, Any]] = None

    @property
    def csv_name(self) -> str:
        return self.filename or f"{self.name}.csv"

    def with_overrides(self, **kwargs: Any) -> "DatasetSpec":
        """Return a copy with fields replaced — for per-experiment tweaks.

        Handy when you want, say, a different immutable set without editing
        the registry:

        >>> spec = get_spec("adult").with_overrides(immutable=["sex"])
        """
        from dataclasses import replace

        return replace(self, **kwargs)
