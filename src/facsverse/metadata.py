"""Sample metadata from FlowJo keywords.

FlowJo keeps two kinds of keywords per sample:

* keywords copied from the FCS file (``$DATE``, ``TUBENAME``, laser settings, ...)
* keywords added by the user inside FlowJo (``Group``, ``MouseID``, ``Weight``, ...)

facsverse keeps **every user keyword** plus the FCS keywords that are not
instrument or file-format internals, always under their **original names**.
The list of what is dropped by default is ``DEFAULT_EXCLUDE`` and
``DEFAULT_EXCLUDE_PATTERNS``. Both can be extended from the config.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

DEFAULT_EXCLUDE_PATTERNS = [
    r"^\$",                 # FCS standard keywords ($PnN, $TOT, $DATE, ...)
    r"^P\d+[A-Z]+$",        # P1DISPLAY, P5BS, P5MS, ...
    r"^LASER\d+",           # laser names, delays, area scaling factors
    r"^FJ_",                # FlowJo internals
    r"^FLOWJO",
    r"^CST ",               # BD CS&T settings
    r"^SPILL",
    r"^\$?COMP",
]
DEFAULT_EXCLUDE = {
    "APPLY COMPENSATION", "FSC ASF", "WINDOW EXTENSION", "THRESHOLD",
    "USERSETTINGNAME", "CHARSET", "CREATOR", "GUID", "ORIGINALGUID",
    "PLATEROWS", "PLATECOLS", "PLATEID", "PLATENAME", "FILENAME",
    "CYTOMETER CONFIG NAME", "CYTOMETER CONFIG CREATE DATE",
    "EXPORT USER NAME", "EXPORT TIME", "AUTOBS", "FCSversion",
}


def is_excluded(name: str, extra: set[str] | None = None) -> bool:
    if name in DEFAULT_EXCLUDE or (extra and name in extra):
        return True
    return any(re.search(p, name) for p in DEFAULT_EXCLUDE_PATTERNS)


def select_keywords(
    wsp_keywords: dict[str, str],
    fcs_keywords: dict[str, str] | None = None,
    include: list[str] | None = None,
    exclude: list[str] | None = None,
) -> dict[str, tuple[str, str]]:
    """Pick the keywords that become ``obs`` columns.

    Parameters
    ----------
    wsp_keywords
        All keywords FlowJo stores for the sample (FCS + user-added).
    fcs_keywords
        Keywords found in the FCS file itself. Anything in ``wsp_keywords``
        but not here was added in FlowJo and is labelled ``"workspace"``.
        The exclusion rules apply to both sources, because FlowJo also
        writes derived FCS-style keywords ($P24N, FJ_FCS_VERSION, ...).
    include
        If given, keep exactly these names (in this order).
    exclude
        Extra names to drop on top of the defaults.

    Returns
    -------
    ``{name: (value, source)}`` with source ``"workspace"`` or ``"fcs"``.
    """
    def norm(k: str) -> str:  # FlowIO lower-cases keys and strips '$'
        return k.lstrip("$").upper()

    fcs_upper = {norm(k) for k in (fcs_keywords or {})}
    extra = set(exclude or [])
    out: dict[str, tuple[str, str]] = {}
    names = include if include is not None else list(wsp_keywords)
    for name in names:
        if name not in wsp_keywords:
            if include is not None:
                out[name] = ("", "missing")
            continue
        if fcs_keywords is None:
            source = "unknown"
        else:
            source = "fcs" if norm(name) in fcs_upper else "workspace"
        # FlowJo also writes derived FCS-style keywords ($P24N, FJ_FCS_VERSION, ...)
        # that are not in the file, so the exclusion rules apply to every source.
        if include is None and is_excluded(name, extra):
            continue
        out[name] = (wsp_keywords[name], source)
    return out


def _to_number(values: pd.Series):
    """Return a numeric Series if every non-empty value parses as a number."""
    s = values.replace("", np.nan)
    num = pd.to_numeric(s, errors="coerce")
    if s.notna().sum() == 0 or num[s.notna()].isna().any():
        return None
    if np.all(np.isclose(num.dropna() % 1, 0)):
        return num.astype("Int64")
    return num.astype(float)


def keyword_table(per_sample: dict[str, dict[str, tuple[str, str]]], as_category: list[str] | None = None) -> tuple[pd.DataFrame, dict[str, str]]:
    """Build a samples x keywords table with sensible dtypes.

    Numeric-looking keywords become numbers (``Weight`` -> float), unless
    they are listed in ``as_category``. List every ID-like keyword there
    (``MouseID``, ``Plate``, ...): otherwise ``"07"`` and ``"7"`` both become 7.
    Text keywords become pandas categoricals. A keyword that a sample does
    not have is a **missing value** (NaN), never a category of its own.

    Returns the table and ``{keyword: source}``.
    """
    as_category = set(as_category or [])
    names: list[str] = []
    sources: dict[str, str] = {}
    for kws in per_sample.values():
        for k, (_, src) in kws.items():
            if k not in sources:
                names.append(k)
                sources[k] = src
            elif src == "workspace":
                sources[k] = "workspace"
    data = {
        k: [per_sample[s].get(k, ("", ""))[0] for s in per_sample] for k in names
    }
    df = pd.DataFrame(data, index=list(per_sample), dtype=object)
    for col in df.columns:
        num = None if col in as_category else _to_number(df[col].astype(str))
        if num is not None:
            df[col] = num.values
        else:
            text = df[col].astype(str)
            df[col] = pd.Categorical(text.where(text != "", np.nan))
    return df, sources
