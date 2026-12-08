"""Shared LaTeX styling for the result tables.

One module so the counterfactual tables and the attack tables cannot drift
apart: the same rules, the same shading, the same way of grouping rows by
epsilon. Both call :func:`book_table`.

The style
---------
* ``booktabs`` rules only -- no vertical lines, a single rule at the top, under
  the header, and at the bottom.
* Every other body row carries a light grey wash (``\\rowcolor``), which is
  what makes a wide row of numbers followable across the page.
* The float is ``table*`` so it spans both columns of a two-column layout,
  and the tabular is a ``tabularx`` at ``\\textwidth`` so it fills that full
  width: the label column keeps its natural width and the number columns share
  the rest. ``tabularx`` rather than ``tabular*``, because ``\\rowcolor``
  leaves white gaps between columns under ``\\extracolsep``.
* Placement is ``[!t]`` and the body is ``\\small``. A double-column float
  taller than ``\\dbltopfraction`` (0.7 of the page by default) is otherwise
  moved to a page of its own and centred there, with no text around it; the
  ``!`` lifts that limit, so the table sits at the top of a page with text
  continuing below it.
* Rows are grouped by one column -- epsilon -- with a rule at each change and
  the value printed only on the group's first row. A repeated number down a
  column is noise; the rule plus one label says the same thing.

Preamble
--------
The emitted tables need these, and say so in a comment at the top of each:

    \\usepackage{booktabs}
    \\usepackage[table]{xcolor}
    \\usepackage{tabularx}

``[table]`` is what gives ``xcolor`` the ``\\rowcolor`` machinery; without it
the tables compile but come out unshaded.
"""
from __future__ import annotations

from typing import List, Optional, Sequence

#: The wash. Light enough to photocopy and to read black text through, dark
#: enough to be visible on a projector -- 8% is about the floor for the latter.
SHADE = "gray!8"

#: LaTeX packages a document needs for these tables to compile as intended.
REQUIRED_PACKAGES = (r"\usepackage{booktabs}", r"\usepackage[table]{xcolor}",
                     r"\usepackage{tabularx}")

#: A stretching column for numbers: shares the spare width, right-aligned.
NUMBER_COLUMN = r">{\raggedleft\arraybackslash}X"


def column_spec(align: Sequence[str]) -> str:
    """A tabularx column spec: ``l``/``c`` columns keep their natural width,
    and every ``r`` column becomes a right-aligned ``X`` that stretches."""
    return " ".join(NUMBER_COLUMN if a == "r" else a for a in align)


def book_table(
    header: Sequence[str],
    rows: Sequence[Sequence[str]],
    align: Sequence[str],
    caption: str,
    label: str,
    group_col: Optional[int] = None,
    shade: str = SHADE,
    placement: str = "!t",
) -> str:
    """One table, book style.

    ``group_col`` names the column whose value groups the rows -- epsilon in
    every table here. Rows must already be sorted so equal values are adjacent;
    this does not reorder them, it only draws the rules and blanks the repeats.
    Passing ``None`` gives a plain table with no group rules.
    """
    if len(align) != len(header):
        raise ValueError(
            f"{len(align)} alignments for {len(header)} columns -- the two "
            "must line up or the table will not compile"
        )

    body: List[str] = []
    previous = object()          # sentinel: never equal to a real cell
    for i, row in enumerate(rows):
        cells = list(row)
        if group_col is not None:
            current = cells[group_col]
            if current != previous:
                # A new epsilon: rule it off, unless this is the first row.
                if body:
                    body.append(r"    \midrule")
                previous = current
            else:
                # Same epsilon as the row above, so say nothing.
                cells[group_col] = ""
        # Wash every other data row, starting with the second.
        wash = rf"\rowcolor{{{shade}}} " if i % 2 == 1 else ""
        body.append("    " + wash + " & ".join(cells) + r" \\")

    return "\n".join([
        f"% requires: {' '.join(REQUIRED_PACKAGES)}",
        rf"\begin{{table*}}[{placement}]",
        r"  \centering",
        r"  \small",
        rf"  \caption{{{caption}}}",
        rf"  \label{{{label}}}",
        rf"  \begin{{tabularx}}{{\textwidth}}{{{column_spec(align)}}}",
        r"    \toprule",
        "    " + " & ".join(header) + r" \\",
        r"    \midrule",
        *body,
        r"    \bottomrule",
        r"  \end{tabularx}",
        r"\end{table*}",
    ]) + "\n"


def escape(text: str) -> str:
    """Escape the characters that actually appear in dataset and column names."""
    return (str(text).replace("\\", r"\textbackslash{}")
            .replace("_", r"\_").replace("%", r"\%")
            .replace("&", r"\&").replace("#", r"\#"))
