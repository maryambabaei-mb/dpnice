"""CSV -> arrays, in the layout NICE expects.

NICE works on a single numeric matrix plus index lists (``cat_feat``,
``num_feat``), not on a DataFrame, so categorical columns are ordinal-encoded
to integer codes here and the vocabulary is kept in
:attr:`LoadedDataset.categories` so explanations can be decoded back.

The split is train / test / eval. ``eval`` is held out for counterfactual
generation and is never touched during training.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .domain import is_numeric_declaration
from .spec import DatasetSpec
from .registry import get_spec

DEFAULT_DATASET_DIR = Path(__file__).resolve().parent.parent / "datasets"

#: Placeholder inserted for missing categorical values, so "missing" stays a
#: category a counterfactual can reason about instead of silently becoming NaN.
MISSING_CATEGORY = "__missing__"


@dataclass
class LoadedDataset:
    """A dataset resolved into everything downstream code needs.

    This object is what gets pickled per (dataset, seed) and shared across all
    models — so an RF run and an XGBoost run at the same seed see byte-identical
    splits.
    """

    name: str
    seed: int

    X_train: np.ndarray
    y_train: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    X_eval: np.ndarray
    y_eval: np.ndarray

    feature_names: List[str]
    cat_feat: List[int]
    num_feat: List[int]
    categories: Dict[int, List[Any]]

    change_cost: np.ndarray
    changeable: np.ndarray

    target_name: str
    class_names: List[str]
    favourable_class: int
    spec: DatasetSpec
    split_sizes: Tuple[float, float, float]

    # -- convenience ------------------------------------------------------
    @property
    def n_features(self) -> int:
        return len(self.feature_names)

    @property
    def immutable_feat(self) -> List[int]:
        return [i for i in range(self.n_features) if not self.changeable[i]]

    @property
    def changeable_feat(self) -> List[int]:
        return [i for i in range(self.n_features) if self.changeable[i]]

    def index_of(self, feature: str) -> int:
        return self.feature_names.index(feature)

    def as_frame(self, X: np.ndarray) -> pd.DataFrame:
        """Decode a coded matrix back to readable values (for inspection)."""
        X = np.atleast_2d(np.asarray(X))
        out = pd.DataFrame(X, columns=self.feature_names)
        for j, cats in self.categories.items():
            col = self.feature_names[j]
            codes = out[col].to_numpy().astype(int)
            out[col] = [cats[c] if 0 <= c < len(cats) else None for c in codes]
        return out

    def summary(self) -> str:
        return (
            f"{self.name} (seed={self.seed}): "
            f"{self.n_features} features "
            f"({len(self.num_feat)} numeric, {len(self.cat_feat)} categorical), "
            f"train={len(self.y_train)} test={len(self.y_test)} eval={len(self.y_eval)}, "
            f"{len(self.changeable_feat)} changeable, "
            f"positive rate={self.y_train.mean():.3f}"
        )


# =========================================================================
# loading
# =========================================================================
def _read_csv(spec: DatasetSpec, dataset_dir: Path) -> pd.DataFrame:
    path = dataset_dir / spec.csv_name
    if not path.exists():
        available = sorted(p.name for p in dataset_dir.glob("*.csv")) if dataset_dir.exists() else []
        raise FileNotFoundError(
            f"{spec.name}: expected CSV at {path}\n"
            f"  CSVs present in {dataset_dir}: {available or 'none'}\n"
            f"  Place the file there, or point --dataset-dir elsewhere."
        )
    na = ["", "NA", "N/A", "?", *[str(v) for v in spec.na_values]]
    df = pd.read_csv(path, na_values=na, skipinitialspace=True)
    df.columns = [str(c).strip() for c in df.columns]
    # Numeric sentinels survive `na_values` only as strings, so blank them here.
    if spec.na_values:
        numeric_sentinels = [v for v in spec.na_values if isinstance(v, (int, float))]
        if numeric_sentinels:
            df = df.replace(numeric_sentinels, np.nan)
    return df


def _resolve_columns(
    spec: DatasetSpec, df: pd.DataFrame
) -> Tuple[List[str], List[str]]:
    """Decide which columns are categorical and which numeric.

    An explicit list in the spec always wins; anything the spec leaves out is
    assigned by dtype.
    """
    features = [c for c in df.columns if c != spec.target]

    declared_cat = [c for c in (spec.categorical or ()) if c in features]
    declared_num = [c for c in (spec.numerical or ()) if c in features]

    assigned = set(declared_cat) | set(declared_num)
    cat, num = list(declared_cat), list(declared_num)
    for col in features:
        if col in assigned:
            continue
        if df[col].dtype == object or str(df[col].dtype) in ("bool", "category"):
            cat.append(col)
        else:
            num.append(col)

    # Preserve CSV order so feature indices are stable and readable.
    order = {c: i for i, c in enumerate(features)}
    return sorted(cat, key=order.get), sorted(num, key=order.get)


def _encode_labels(spec: DatasetSpec, y_raw: pd.Series) -> Tuple[np.ndarray, List[str]]:
    threshold = getattr(spec, "positive_threshold", None)
    if threshold is not None:
        if spec.positive_class is not None:
            raise ValueError(
                f"{spec.name}: set positive_class or positive_threshold, not both"
            )
        numeric = pd.to_numeric(y_raw, errors="coerce")
        if numeric.isna().all():
            raise ValueError(
                f"{spec.name}: target {spec.target!r} is not numeric, so "
                f"positive_threshold={threshold} cannot be applied"
            )
        # Strictly greater, so the threshold itself falls in the negative
        # class. Stated here because "above the mean" is ambiguous at the
        # boundary and the choice has to be reproducible.
        return (numeric > threshold).to_numpy().astype(np.int64), [
            f"<= {threshold:g}",
            f"> {threshold:g}",
        ]

    if spec.positive_class is not None:
        positive = y_raw.astype(str).str.strip() == str(spec.positive_class)
        return positive.to_numpy().astype(np.int64), [
            f"not {spec.positive_class}",
            str(spec.positive_class),
        ]

    values = pd.unique(y_raw.dropna())
    if len(values) != 2:
        raise ValueError(
            f"{spec.name}: target {spec.target!r} has {len(values)} distinct values "
            f"({values[:10]}); set `positive_class` in the spec to binarise it."
        )
    if set(np.asarray(values).astype(float)) <= {0.0, 1.0}:
        return y_raw.to_numpy().astype(np.int64), ["0", "1"]
    ordered = sorted(values, key=str)
    return (y_raw == ordered[1]).to_numpy().astype(np.int64), [str(v) for v in ordered]


def load_dataset(
    name: str,
    seed: int = 0,
    dataset_dir: Optional[Path] = None,
    split_sizes: Tuple[float, float, float] = (0.6, 0.2, 0.2),
    spec: Optional[DatasetSpec] = None,
    change_cost: Optional[Mapping[str, float]] = None,
    immutable: Optional[Sequence[str]] = None,
) -> LoadedDataset:
    """Read ``dataset/<name>.csv`` and return a fully resolved dataset.

    Parameters
    ----------
    seed
        Controls the split only. Same seed + same dataset == same split, which
        is what lets every model share one dataset artifact.
    split_sizes
        ``(train, test, eval)`` fractions, summing to 1. ``eval`` is reserved
        for counterfactual generation.
    change_cost, immutable
        Per-call overrides of the registry defaults.
    """
    spec = spec or get_spec(name)
    if change_cost is not None:
        spec = spec.with_overrides(change_cost=dict(change_cost))
    if immutable is not None:
        spec = spec.with_overrides(immutable=tuple(immutable))

    if not np.isclose(sum(split_sizes), 1.0):
        raise ValueError(f"split_sizes must sum to 1, got {split_sizes}")

    dataset_dir = Path(dataset_dir) if dataset_dir else DEFAULT_DATASET_DIR
    df = _read_csv(spec, dataset_dir)

    if spec.target not in df.columns:
        raise KeyError(
            f"{spec.name}: target column {spec.target!r} not in "
            f"{spec.csv_name}. Columns found: {list(df.columns)}"
        )
    df = df.drop(columns=[c for c in spec.drop if c in df.columns])
    df = df[df[spec.target].notna()]

    # Rare levels the spec asks to exclude. Compared as strings so a code
    # written "3" in the spec matches an int64 3 in the file, which is how
    # every other level list in the registry is spelled.
    for column, values in (getattr(spec, "exclude_rows", None) or {}).items():
        if column not in df.columns:
            raise KeyError(
                f"{spec.name}: exclude_rows names column {column!r}, which is "
                f"not in {spec.csv_name} after drop. Columns: {list(df.columns)}"
            )
        wanted = {str(v).strip() for v in values}
        mask = df[column].astype(str).str.strip().isin(wanted)
        if mask.any():
            print(f"          excluded {int(mask.sum())} row(s) where "
                  f"{column} in {sorted(wanted)}")
        df = df[~mask]

    cat_cols, num_cols = _resolve_columns(spec, df)
    feature_names = cat_cols + num_cols  # categorical first: stable, readable

    y, class_names = _encode_labels(spec, df[spec.target])

    # -- impute, then encode ---------------------------------------------
    frame = df[feature_names].copy()
    for col in num_cols:
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
        if frame[col].isna().any():
            frame[col] = frame[col].fillna(frame[col].median())

    categories: Dict[int, List[Any]] = {}
    declaration = spec.domain or {}
    for col in cat_cols:
        values = frame[col].astype(object).where(frame[col].notna(), MISSING_CATEGORY)
        decl = declaration.get(col)
        if decl is not None and not is_numeric_declaration(decl):
            # A declared level list fixes the codebook: codes follow the
            # declaration, and a level the file lacks still gets a code, so
            # the encoded domain is the public one rather than the sample's.
            levels = [str(v) for v in decl]
            as_cat = pd.Categorical(values.astype(str), categories=levels)
            if (as_cat.codes < 0).any():
                extra = sorted(set(values.astype(str)) - set(levels))
                raise ValueError(
                    f"{spec.name}.{col}: the file contains levels {extra} that the "
                    "declared domain does not. Extend the declaration in "
                    "dataloader/registry.py or drop the rows -- the declaration "
                    "is the public domain, and data outside it voids the guarantee."
                )
        else:
            as_cat = pd.Categorical(values.astype(str))
        categories[feature_names.index(col)] = list(as_cat.categories)
        frame[col] = as_cat.codes.astype(np.float64)

    X = frame.to_numpy(dtype=np.float64)

    cat_feat = [feature_names.index(c) for c in cat_cols]
    num_feat = [feature_names.index(c) for c in num_cols]

    # -- per-feature action metadata --------------------------------------
    costs = np.full(len(feature_names), spec.default_change_cost, dtype=np.float64)
    for col, cost in spec.change_cost.items():
        if col in feature_names:
            costs[feature_names.index(col)] = float(cost)
    changeable = np.ones(len(feature_names), dtype=bool)
    for col in spec.immutable:
        if col in feature_names:
            changeable[feature_names.index(col)] = False

    # -- split ------------------------------------------------------------
    train_frac, test_frac, eval_frac = split_sizes
    stratify = y if min(np.bincount(y)) >= 2 else None
    X_train, X_rest, y_train, y_rest = train_test_split(
        X, y, train_size=train_frac, random_state=seed, stratify=stratify, shuffle=True
    )
    rest_stratify = y_rest if stratify is not None else None
    X_test, X_eval, y_test, y_eval = train_test_split(
        X_rest,
        y_rest,
        train_size=test_frac / (test_frac + eval_frac),
        random_state=seed,
        stratify=rest_stratify,
        shuffle=True,
    )

    return LoadedDataset(
        name=spec.name,
        seed=seed,
        X_train=np.ascontiguousarray(X_train),
        y_train=y_train,
        X_test=np.ascontiguousarray(X_test),
        y_test=y_test,
        X_eval=np.ascontiguousarray(X_eval),
        y_eval=y_eval,
        feature_names=feature_names,
        cat_feat=cat_feat,
        num_feat=num_feat,
        categories=categories,
        change_cost=costs,
        changeable=changeable,
        target_name=spec.target,
        class_names=class_names,
        favourable_class=spec.favourable_class,
        spec=spec,
        split_sizes=split_sizes,
    )
