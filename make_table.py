"""Average the per-seed cf_summary files into one LaTeX table.

    python make_table.py --dataset adult --model RF

Reads every ``cf_results/cf_summary_<seed>.json`` it can find for one
dataset/model, groups the entries by combination — method, epsilon, k,
epsilon_split — and averages each metric across seeds. One row per
combination, ordered so NICE comes first and the DP settings follow by split,
then epsilon, then k.

Columns
-------
Validity (\\%)   share of returned counterfactuals that flip the class
Proximity       HEOM distance from the query, the explainer's own metric
$M_0$ / $M_1$ / $M_{2+}$
                share of counterfactuals with no exact match in the training
                set, with exactly one, and with two or more. $M_0$ comes from
                the summary; the other two need the per-row match counts and
                are read from ``cf_results_<seed>.csv``, since a mean of
                ``n_identical_train`` cannot say how many had exactly one
d_min           ``min_dist_train``: distance to the nearest training row
M_1 (\\%)        ``1 - in_train_rate``: share of counterfactuals that are *not*
                verbatim copies of a training record

The last two are the disclosure-flavoured ones and read in opposite
directions, which is the point of putting them side by side: d_min falling
towards zero and M_1 falling towards 0\\% both mean counterfactuals are sitting
on top of real training rows. A private method should hold M_1 near 100\\% and
d_min away from zero without giving up too much validity.

What gets averaged
------------------
Twice, at two different levels.

generate_cf.py already averaged *within* a run: ``proximity`` in a summary is
the mean over that run's valid counterfactuals, ``in_train_rate`` the share of
them that copy a training record. This script averages those per-seed numbers
*across seeds* — an unweighted mean of means, one contribution per seed.

The seed is not a detail of the run; it is the run. It fixes the train/test/
eval split, the model fit, which instances get explained, and every random draw
the DP mechanism makes. A single seed's validity is therefore one sample of a
random quantity, and the gap between two settings at one seed can easily be
noise. The ± is the population standard deviation over seeds, which is what
says whether a difference between rows survives re-running the experiment.

Unweighted is a deliberate choice: seeds are the unit of replication, so a seed
whose run happened to produce more valid counterfactuals does not get a louder
vote. It does mean these are not the same as the numbers you would get by
pooling every instance from every seed into one average, and with wildly
uneven ``n_valid`` the two can differ.

Cells are ``mean ± std`` over seeds, with the seed count per row in its own
column — a sweep where one setting crashed on one seed still tabulates, and the
n column says so rather than hiding it.

Note on mixed runs: ``validity`` changed meaning when cf_files became
valid-only. Summaries written before that counted a failed explanation as
invalid; ones written after divide by the returned counterfactuals. Averaging
across the two would silently mix them, so ``--strict`` refuses any summary
missing the ``n_valid`` key that the newer format writes.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from dataloader import artifacts, list_datasets
from models import MODEL_NAMES, UNTUNED, all_tuning_names

#: Where the pipeline actually writes. Every batch script sets
#: ``ARTIFACTS="${ARTIFACTS:-$PROJECT_ROOT/artifacts}"`` and explainer_train.py,
#: generate_cf.py and run_aia.py all default to ``artifacts/`` -- so this script
#: defaulting to ``artifacts_tasks/`` sent it looking in a tree nothing writes,
#: and every invocation needed --artifact-dir to find its own results. The
#: per-seed ``artifacts_tasks/seed_<n>/`` layout belongs to
#: build_ensemble_data.py, which says so in its own docstring; summaries_for()
#: still searches for a ``seed_*/`` level, so pointing --artifact-dir at such a
#: tree keeps working.
DEFAULT_ARTIFACT_DIR = Path(__file__).resolve().parent / "artifacts"
DEFAULT_TABLE_DIR = Path(__file__).resolve().parent / "tables"

#: How each method is written in a table. Fixed here rather than at each call
#: site so every table -- CF, attack, TPR -- spells them the same way.
METHOD_LABELS = {
    "nice":    r"\textsc{Nice}",
    "dp_nice": r"\textsc{Dp-nice}",
    "funcdpc": r"\textsc{Dp-func}",
    "dpctgan": r"\textsc{Dp-ctgan}",
}

#: Row order: the non-private baseline first, then the DP methods grouped by
#: what they privatise -- the search, the model of the data, the data itself.
METHOD_ORDER = {"nice": 0, "dp_nice": 1, "funcdpc": 2, "dpctgan": 3}

#: Methods renamed aside by scripts/archive_method_results.py. They stay on disk
#: and stay readable, but a superseded result must not turn up in a paper table
#: beside the run that replaced it. Suffix check rather than a fixed name, so the
#: same mechanism works the next time a method is superseded.
ARCHIVE_SUFFIX = "_old"


def is_archived(method: str) -> bool:
    return str(method).endswith(ARCHIVE_SUFFIX)



# (json key, column header, formatter) — order here is column order.
#
# Quality first, then disclosure. The two groups read in opposite directions:
#   validity        share of returned counterfactuals that flip the class
#   d_prox          HEOM distance from the query -- the explainer's own metric
#   d_plaus         mean distance to the 5 nearest REAL training rows, so a
#                   counterfactual sitting in empty space scores badly
#   d_min           distance to the single nearest real training row
#   M_0             share with NO exact match in the training set
#   M_1             share matching exactly one training row -- the disclosure
#                   case, since a unique match names a person
# A private method should hold validity up and M_0 up while keeping d_min away
# from zero, without letting d_prox and d_plaus drift too far.
CORE_COLUMNS: List[Tuple[str, str, str]] = [
    ("validity_pct", r"Validity (\%)", "{:.1f}"),
    ("proximity", r"$d_{\mathrm{prox}}$", "{:.3f}"),
    ("avg_dist_knn", r"$d_{\mathrm{plaus}}$", "{:.3f}"),
    ("min_dist_train", r"$d_{\min}$", "{:.3f}"),
    ("m0_pct", r"$M_0$ (\%)", "{:.1f}"),
    ("m1_pct", r"$M_1$ (\%)", "{:.1f}"),
]

# Everything cf_summary records. The core four are what a reader needs; this
# is what a reviewer asks for. Order follows the summary: how much came back,
# then what it looked like, then how close it sits to the training data.
ALL_COLUMNS: List[Tuple[str, str, str]] = [
    ("n_instances", r"$n$", "{:.0f}"),
    ("coverage_pct", r"Coverage (\%)", "{:.1f}"),
    ("validity_pct", r"Validity (\%)", "{:.1f}"),
    ("sparsity", r"Sparsity", "{:.3f}"),
    ("proximity", r"$d_{\mathrm{prox}}$", "{:.3f}"),
    ("cost", r"Cost", "{:.3f}"),
    ("in_train_pct", r"In-train (\%)", "{:.1f}"),
    ("m0_pct", r"$M_0$ (\%)", "{:.1f}"),
    ("m1_pct", r"$M_1$ (\%)", "{:.1f}"),
    ("m2plus_pct", r"$M_{2+}$ (\%)", "{:.1f}"),
    ("n_identical_train", r"$n_{\mathrm{dup}}$", "{:.2f}"),
    ("min_dist_train", r"$d_{\min}$", "{:.3f}"),
    ("avg_dist_knn", r"$d_{\mathrm{plaus}}$", "{:.3f}"),
    ("avg_dist_random_k", r"$d_{\mathrm{rand}}$", "{:.3f}"),
    ("immutable_violations", r"Immut.", "{:.1f}"),
    ("seconds_per_instance", r"s/inst.", "{:.4f}"),
]

COLUMNS: List[Tuple[str, str, str]] = CORE_COLUMNS


# =========================================================================
def find_summaries(
    dataset: str, model: str, artifact_dir: Optional[Path], seeds: Optional[List[int]],
    tuning: Optional[str] = None,
) -> List[Tuple[int, Path]]:
    """Locate one summary per seed, in either artifact layout.

    The cluster gives each seed its own tree (``seed_<seed>/``) while a local
    run keeps the seed in the filename, so both are searched and whatever turns
    up is keyed by the seed in the file's own name.
    """
    root = artifacts.artifact_root(artifact_dir)
    candidates: List[Path] = []

    seed_dirs = sorted(p for p in root.glob("seed_*") if p.is_dir())
    for base in [*seed_dirs, root]:
        directory = artifacts.cf_results_dir(dataset, model, base, tuning)
        if directory.is_dir():
            candidates.extend(sorted(directory.glob("cf_summary_*.json")))

    found: Dict[int, Path] = {}
    for path in candidates:
        match = re.fullmatch(r"cf_summary_(\d+)", path.stem)
        if match is None:
            continue
        seed = int(match.group(1))
        if seeds is not None and seed not in seeds:
            continue
        # A seed_<seed>/ tree wins over a flat one: it is the newer layout, and
        # a stale flat copy of the same seed would otherwise double-count.
        found.setdefault(seed, path)

    if not found:
        raise SystemExit(
            f"no cf_summary_*.json for {dataset}/{model} under {root}. "
            "Run generate_cf.py first, or point --artifact-dir at the right tree."
        )
    return sorted(found.items())


def exact_match_rates(results_path: Path) -> Dict[str, Dict[str, float]]:
    """Per-combination shares of 0, 1 and 2+ exact training matches.

    The summary keeps only the *mean* of ``n_identical_train``, and a mean
    cannot say how many counterfactuals had exactly one match -- so this reads
    the per-row table, which is the only place that distribution exists.

    Rates are over valid counterfactuals alone, matching every other aggregate
    in the summary and the rows written to ``cf_files``.

    ``cf_results`` is append-only, so a combination re-run leaves both sets of
    rows in the file. The last ``n_valid`` valid rows are the most recent run
    -- appends go at the end -- so the tail is taken and the caller is told
    when there was more than one run's worth to choose from. Without that a
    combination regenerated at a different ``--instance-num`` would average
    the old sample in at the old weight.
    """
    import pandas as pd

    if not results_path.exists() or results_path.stat().st_size == 0:
        return {}
    try:
        # NICE rows hold "-" where DP rows hold numbers; low_memory=False reads
        # the file in one pass instead of warning per chunk. The mixed types
        # are harmless: _key_part normalises both spellings.
        frame = pd.read_csv(results_path, low_memory=False)
    except Exception as exc:                      # unreadable is not fatal
        print(f"  ! cannot read {results_path}: {exc}", file=sys.stderr)
        return {}
    needed = {"cf_method", "epsilon", "k", "n_identical_train", "valid"}
    if not needed <= set(frame.columns):
        return {}

    out: Dict[str, Dict[str, float]] = {}
    keys = ["cf_method", "epsilon", "k"]
    if "epsilon_split" in frame.columns:
        keys.append("epsilon_split")
    for values, block in frame.groupby(keys, dropna=False, sort=False):
        block = block[block["valid"].astype(str).str.lower() == "true"]
        if block.empty:
            continue
        counts = block["n_identical_train"].dropna().astype(int)
        if counts.empty:
            continue
        values = values if isinstance(values, tuple) else (values,)
        label = "|".join(_key_part(v) for v in values)
        out[label] = {
            "_m0_rate": float((counts == 0).mean()),
            "_m1_rate": float((counts == 1).mean()),
            "_m2plus_rate": float((counts >= 2).mean()),
            "_n_rows": int(counts.size),
        }
    return out


def _key_part(value: Any) -> str:
    """One component of a combination key, spelled the same either side.

    NICE has no epsilon and no k: the summary stores them as ``None`` and the
    csv as ``-``, and a key built straight from ``str()`` therefore never
    matches between the two. Numbers are normalised through float so that
    "1.0" from the csv and 1.0 from the json agree as well.
    """
    if value is None or (isinstance(value, float) and value != value):
        return "-"
    text = str(value).strip()
    if text in ("-", "", "nan", "None"):
        return "-"
    try:
        return repr(float(text))
    except ValueError:
        return text


def match_key(entry: Dict[str, Any], with_split: bool) -> str:
    """The exact_match_rates key for one summary entry.

    Built from the values as pandas will have parsed them out of the csv, so
    that "1.0" in the table and 1.0 in the json meet in the middle.
    """
    parts = [str(entry.get("cf_method", "?"))]
    for name in ("epsilon", "k") + (("epsilon_split",) if with_split else ()):
        parts.append(_key_part(entry.get(name)))
    return "|".join(parts)


def load_entries(
    summaries: List[Tuple[int, Path]], strict: bool
) -> Dict[Tuple, List[Dict[str, Any]]]:
    """Group every summary entry by its combination.

    The dict key is the combination itself rather than the label string, so the
    rows can be sorted numerically — ``epsilon`` 10 belongs after 2, not
    between 1 and 2.
    """
    grouped: Dict[Tuple, List[Dict[str, Any]]] = {}
    per_seed_rates: Dict[int, Dict[str, Dict[str, float]]] = {}

    for seed, path in summaries:
        try:
            payload = json.loads(path.read_text())
        except json.JSONDecodeError as exc:
            raise SystemExit(f"{path} is not valid JSON: {exc}")

        for label, entry in payload.items():
            if "n_valid" not in entry:
                message = (
                    f"{path} entry {label!r} predates the valid-only cf_files "
                    "change, so its `validity` counts failures as invalid and "
                    "is not comparable with the newer runs"
                )
                if strict:
                    raise SystemExit(message + " (drop --strict to include it)")
                print(f"  ! {message}; including anyway")

            if is_archived(entry.get("cf_method", "")):
                continue          # superseded; see ARCHIVE_SUFFIX
            key = (
                entry.get("cf_method", "?"),
                _number(entry.get("epsilon")),
                _number(entry.get("k")),
                _number(entry.get("epsilon_split")),
            )
            enriched = {**entry, "seed": seed}
            # cf_results sits beside cf_summary, one per seed.
            rates = per_seed_rates.get(seed)
            if rates is None:
                rates = exact_match_rates(
                    path.parent / f"cf_results_{seed}.csv"
                )
                per_seed_rates[seed] = rates
            found = rates.get(match_key(entry, with_split=True)) \
                or rates.get(match_key(entry, with_split=False))
            if found:
                enriched.update(found)
                n_valid = entry.get("n_valid")
                if n_valid and found["_n_rows"] > int(n_valid):
                    print(
                        f"  ! {label} seed {seed}: cf_results holds "
                        f"{found['_n_rows']} valid rows for a run of "
                        f"{n_valid} -- the combination was generated more "
                        "than once and M_1/M_2+ mix the runs. Purge the old "
                        "rows with scripts/cf_purge.py.",
                        file=sys.stderr,
                    )
            grouped.setdefault(key, []).append(enriched)

    return grouped


def _number(value: Any) -> Optional[float]:
    """A sortable epsilon/k/split, or None for NICE's ``-``."""
    if value is None or value == artifacts.NO_VALUE:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


# =========================================================================
def derive(entry: Dict[str, Any]) -> Dict[str, float]:
    """The four reported metrics for one seed's run of one combination.

    ``validity`` and ``in_train_rate`` are stored as fractions and reported as
    percentages. ``M_1`` inverts ``in_train_rate`` — the share of
    counterfactuals that are *not* an exact copy of some training row — so that
    every column here reads "higher is better" except the distances.
    """
    in_train_rate = entry.get("in_train_rate")
    out = {
        "validity_pct": 100.0 * _float(entry.get("validity")),
        "proximity": _float(entry.get("proximity")),
        "min_dist_train": _float(entry.get("min_dist_train")),
        # M_0 is the share of counterfactuals matching *no* training row.
        # 1 - in_train_rate gives exactly that, because in_train_rate is the
        # mean of verbatim = (n_identical_train > 0). M_1 and M_2+ need the
        # per-row counts and are filled in from cf_results; see
        # exact_match_rates. They stay NaN when that table is unavailable,
        # rather than silently reporting M_0 under another name.
        "m0_pct": 100.0 * (1.0 - _float(in_train_rate)),
        "m1_pct": _float(entry.get("_m1_rate")) * 100.0,
        "m2plus_pct": _float(entry.get("_m2plus_rate")) * 100.0,
        "coverage_pct": 100.0 * _float(entry.get("coverage")),
        "in_train_pct": 100.0 * _float(in_train_rate),
    }
    # Reported as stored, so a metric added to cf_summary later needs only a
    # line in ALL_COLUMNS rather than an edit here as well.
    for name in ("n_instances", "n_explained", "n_valid", "n_failed",
                 "sparsity", "cost", "n_identical_train", "avg_dist_knn",
                 "avg_dist_random_k", "immutable_violations",
                 "seconds_per_instance"):
        out[name] = _float(entry.get(name))
    return out


def _float(value: Any) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return float("nan")
    return out


def aggregate(entries: List[Dict[str, Any]]) -> Dict[str, Tuple[float, float, int]]:
    """Mean, std and contributing-seed count per metric.

    A metric is averaged over the seeds that actually reported it: a run with
    no valid counterfactual leaves NaN behind, and letting that NaN swallow the
    whole row would hide the seeds that did work.
    """
    derived = [derive(entry) for entry in entries]
    out: Dict[str, Tuple[float, float, int]] = {}
    for name, _, _ in COLUMNS:
        values = np.array([d[name] for d in derived], dtype=float)
        values = values[~np.isnan(values)]
        if values.size == 0:
            out[name] = (float("nan"), float("nan"), 0)
        else:
            out[name] = (float(values.mean()), float(values.std(ddof=0)), values.size)
    return out


# =========================================================================
#: Methods whose `k` is not the neighbour count the column reports. funcdpc's k
#: is the autoencoder's hidden width -- a fixed architectural constant, not a
#: swept privacy parameter -- so printing 8 in the same column as DP-NICE's
#: neighbour count invites reading them as the same quantity. Shown as a dash,
#: with the width stated in the caption instead.
K_NOT_APPLICABLE = {"funcdpc"}


def setting_cells(key: Tuple) -> List[str]:
    """The identifying columns, with absent parameters as dashes.

    The split is part of the key (it still orders the rows) but is not shown.
    """
    method, epsilon, k, _split = key
    name = METHOD_LABELS.get(method, method.replace("_", r"\_"))
    k_cell = "--" if method in K_NOT_APPLICABLE else _pretty(k)
    return [name, _pretty(epsilon), k_cell]


def _pretty(value: Optional[float]) -> str:
    if value is None:
        return "--"
    return f"{int(value)}" if float(value).is_integer() else f"{value:g}"


def sort_key(key: Tuple) -> Tuple:
    """Grouped by epsilon, with the methods in a fixed order inside each block.

    Epsilon is the primary key so that rows sharing a budget are adjacent: the
    table then draws one rule per epsilon and prints the value once, which is
    what makes a long sweep readable. The non-private baseline has no epsilon
    and sorts to the top on its own.

    Within a budget the order is Nice, Dp-nice, Dp-func, Dp-ctgan -- the
    baseline, then the methods that privatise the search, the model of the
    data, and the data itself.
    """
    method, epsilon, k, split = key
    return (
        # NICE first whatever else is present; -inf rather than a flag so the
        # comparison stays numeric.
        float("-inf") if epsilon is None else epsilon,
        METHOD_ORDER.get(method, len(METHOD_ORDER)),
        method,
        float("inf") if k is None else k,
        float("inf") if split is None else split,
    )


def render(
    grouped: Dict[Tuple, List[Dict[str, Any]]],
    dataset: str,
    model: str,
    with_std: bool,
) -> str:
    """One book-style table, rows grouped by epsilon.

    Layout comes from tables_style.book_table, shared with the attack tables so
    the two cannot drift apart: booktabs rules, every other row washed grey,
    a rule at each epsilon change, and the epsilon printed once per block.
    """
    from tables_style import book_table

    header = [
        "Method", r"$\varepsilon$", "$k$",
        *[title for _, title, _ in COLUMNS],
    ]
    align = "l" + "r" * (len(header) - 1)

    body = []
    for key in sorted(grouped, key=sort_key):
        entries = grouped[key]
        stats = aggregate(entries)
        cells = setting_cells(key)
        for name, _, fmt in COLUMNS:
            mean, std, count = stats[name]
            if count == 0:
                cells.append("--")
            elif with_std and count > 1:
                cells.append(f"${fmt.format(mean)} \\pm {fmt.format(std)}$")
            else:
                cells.append(f"${fmt.format(mean)}$")
        body.append(cells)

    caption = (
        rf"Counterfactual quality and disclosure on \textsc{{{_escape(dataset)}}} "
        rf"({_escape(model)}), averaged over seeds"
        + (r" ($\pm$ standard deviation)." if with_std else ".")
        + r" $d_{\mathrm{prox}}$ is the HEOM distance from the query and"
        r" $d_{\mathrm{plaus}}$ the mean distance to the five nearest real"
        r" training rows; $d_{\min}$ is the distance to the nearest training"
        r" row. $M_m$ is the share of counterfactuals having exactly $m$ exact"
        r" matches in the training set, so $M_0$ are the ones that disclose no"
        r" training record verbatim and $M_1$ the ones that name a single"
        r" record. $k$ is shown only for \textsc{Dp-nice}, where it is the"
        r" neighbour count; it is a dash for \textsc{Dp-func}, whose $k$ is the"
        r" autoencoder's hidden width (fixed at 8) rather than a swept privacy"
        r" parameter, and for \textsc{Dp-ctgan}, which has none."
    )
    # Column 1 is epsilon: the grouping column, so its repeats are blanked and
    # a rule falls wherever it changes.
    return book_table(
        header, body, align, caption,
        f"tab:cf-{dataset}-{model.lower()}", group_col=1,
    )


def _escape(text: str) -> str:
    return text.replace("_", r"\_")


# =========================================================================
def main(argv=None) -> int:
    args = parse_args(argv)
    artifact_dir = args.artifact_dir or DEFAULT_ARTIFACT_DIR

    # Module-level because aggregate() and the renderer both read it; set once
    # here rather than threaded through six call sites.
    global COLUMNS
    COLUMNS = ALL_COLUMNS if args.columns == "all" else CORE_COLUMNS

    summaries = find_summaries(
        args.dataset, args.model, artifact_dir, args.seeds, args.tuning
    )
    print(f"reading   {len(summaries)} summary file(s):", file=sys.stderr)
    for seed, path in summaries:
        print(f"    seed {seed}: {path}", file=sys.stderr)

    grouped = load_entries(summaries, args.strict)
    print(f"combinations: {len(grouped)}", file=sys.stderr)
    for key in sorted(grouped, key=sort_key):
        if len(grouped[key]) < len(summaries):
            method, epsilon, k, split = key
            name = f"{method} eps={_pretty(epsilon)} k={_pretty(k)} split={_pretty(split)}"
            seeds = ", ".join(str(e["seed"]) for e in grouped[key])
            print(f"  ! {name} is present for seeds {seeds} only; its row averages "
                  "over fewer seeds than the others", file=sys.stderr)

    table = render(grouped, args.dataset, args.model, not args.no_std)

    stem = f"cf_{args.dataset}_{args.model}"
    if args.tuning != UNTUNED:
        stem += f"_{args.tuning}"
    out = args.out or DEFAULT_TABLE_DIR / f"{stem}.tex"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(table + "\n")
    print(f"table     saved   {out}", file=sys.stderr)

    # Diagnostics go to stderr, so `--print > wherever.tex` stays clean too.
    if args.print_table:
        print(table)
    return 0


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="LaTeX table of counterfactual metrics, averaged over seeds.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--dataset", default="adult", choices=list_datasets())
    p.add_argument("--model", default="RF", choices=list(MODEL_NAMES))
    p.add_argument("--tuning", default=UNTUNED, choices=all_tuning_names(),
                   help="which tuned model's results to tabulate; each setting "
                        "has its own cf_results directory")
    p.add_argument("--seeds", type=int, nargs="+", default=None,
                   help="restrict to these seeds (default: every one found)")
    p.add_argument("--artifact-dir", type=Path, default=None,
                   help="tree holding cf_results/ (default: ./artifacts). "
                        "Both seed_<seed>/ and flat layouts are searched")
    p.add_argument("--out", type=Path, default=None,
                   help="where to write the table "
                        "(default: ./tables/cf_<dataset>_<model>.tex)")
    p.add_argument("--columns", default="core", choices=("core", "all"),
                   help="'core' is the four-column table for the paper body; "
                        "'all' is every metric cf_summary records, for the "
                        "appendix")
    p.add_argument("--print", dest="print_table", action="store_true",
                   help="also echo the table to stdout")
    p.add_argument("--no-std", action="store_true",
                   help="report bare means, without the +/- spread")
    p.add_argument("--strict", action="store_true",
                   help="refuse summaries written before the valid-only change, "
                        "whose `validity` is not comparable")
    return p.parse_args(argv)


if __name__ == "__main__":
    sys.exit(main())
