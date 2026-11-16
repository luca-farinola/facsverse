"""Axis ticks in the units a cytometrist expects.

``adata.X`` is on FlowJo's display scale (biex channels 0-4096, linear
channels 0-1). To label axes with real intensities (0, 10^3, 10^4 ...)
the workspace transforms stored in ``adata.uns['transforms']`` are
re-created with FlowKit and applied to "nice" values.
"""
from __future__ import annotations

import json
from functools import lru_cache

import numpy as np

_SUPERSCRIPT = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")


def _transform_row(adata, channel: str, sample_id: str | None = None):
    tab = adata.uns.get("transforms")
    if tab is None or len(tab) == 0:
        return None
    if sample_id is None:
        sample_id = tab["sample_id"].iloc[0]
    sub = tab[tab["sample_id"] == sample_id]
    for name in (f"Comp-{channel}", channel):
        hit = sub[sub["channel"] == name]
        if len(hit):
            return hit.iloc[0]["transform"], hit.iloc[0]["params_json"]
    return None


@lru_cache(maxsize=256)
def _build(tname: str, params_json: str):
    import flowkit as fk
    cls = getattr(fk.transforms, tname)
    return cls(**json.loads(params_json))


def get_transform(adata, var_name: str, sample_id: str | None = None):
    """FlowKit transform used for ``var_name`` (a var name or channel)."""
    channel = adata.var.loc[var_name, "channel"] if var_name in adata.var_names else var_name
    row = _transform_row(adata, channel, sample_id)
    return None if row is None else _build(*row)


def forward(adata, var_name: str, values, sample_id: str | None = None) -> np.ndarray:
    """Map raw intensities to the scale of ``adata.X`` for this channel."""
    values = np.asarray(values, dtype=float)
    mode = adata.uns.get("facsverse", {}).get("transform", "flowjo")
    vtype = adata.var.loc[var_name, "type"] if var_name in adata.var_names else "fluorescence"
    if mode == "arcsinh" and vtype in ("fluorescence", "autofluorescence"):
        cof = json.loads(adata.uns["facsverse"]["arcsinh_cofactor"])
        if isinstance(cof, dict):
            cof = cof.get(adata.var.loc[var_name, "channel"], 5000.0)
        return np.arcsinh(values / float(cof))
    t = get_transform(adata, var_name, sample_id)
    if t is None:
        return values
    return np.asarray(t.apply(values.reshape(-1, 1))).ravel()


def _fmt_decade(v: float) -> str:
    if v == 0:
        return "0"
    e = int(round(np.log10(abs(v))))
    sign = "-" if v < 0 else ""
    return f"{sign}10{str(e).translate(_SUPERSCRIPT)}"


def _fmt_linear(v: float) -> str:
    for div, suf in ((1e6, "M"), (1e3, "K")):
        if abs(v) >= div:
            s = f"{v / div:.1f}".rstrip("0").rstrip(".")
            return f"{s}{suf}"
    return f"{v:g}"


def axis_ticks(adata, var_name: str, lim: tuple[float, float] | None = None, sample_id: str | None = None):
    """Return ``(major_pos, major_labels, minor_pos)`` for one axis."""
    vtype = adata.var.loc[var_name, "type"] if var_name in adata.var_names else "fluorescence"
    t = get_transform(adata, var_name, sample_id)
    mode = adata.uns.get("facsverse", {}).get("transform", "flowjo")
    is_log = (mode == "arcsinh" and vtype in ("fluorescence", "autofluorescence")) or (
        t is not None and type(t).__name__ not in ("LinearTransform",))
    if not is_log:
        top = float(getattr(t, "param_t", 1.0)) if t is not None else 1.0
        raw = np.linspace(0, top, 5)
        step = 10 ** np.floor(np.log10(top / 4)) if top > 0 else 1
        nice = np.arange(0, top + step, step)
        while len(nice) > 6:
            step *= 2
            nice = np.arange(0, top + step / 2, step)
        raw = nice[nice <= top]
        pos = forward(adata, var_name, raw, sample_id)
        return pos, [_fmt_linear(v) for v in raw], np.array([])
    decades = np.array([-1e4, -1e3, 0, 1e3, 1e4, 1e5, 1e6, 1e7])
    pos = forward(adata, var_name, decades, sample_id)
    minor_raw = np.concatenate([np.arange(2, 10) * 10.0 ** e for e in range(2, 7)])
    minor_raw = np.concatenate([-minor_raw[::-1], minor_raw])
    minor = forward(adata, var_name, minor_raw, sample_id)
    raw = decades
    if lim is not None:
        lo, hi = lim
        keep = (pos >= lo - 1e-9) & (pos <= hi + 1e-9)
        pos, raw = pos[keep], raw[keep]
        minor = minor[(minor >= lo) & (minor <= hi)]
    labels = [_fmt_decade(v) for v in raw]
    # drop labels that would collide (e.g. 0 and -10^3 squeezed together);
    # priority: 0, then positive decades, then negative decades
    if len(pos) > 1:
        span = (lim[1] - lim[0]) if lim else (pos.max() - pos.min())
        prio = sorted(range(len(pos)), key=lambda i: (raw[i] != 0, raw[i] < 0, abs(raw[i])))
        kept: list[int] = []
        for i in prio:
            if all(abs(pos[i] - pos[j]) > 0.11 * span for j in kept):
                kept.append(i)
        kept.sort()
        pos = pos[kept]
        labels = [labels[i] for i in kept]
    return pos, labels, minor


def apply_ticks(ax, adata, x: str | None = None, y: str | None = None, sample_id: str | None = None) -> None:
    """Label x/y axes of ``ax`` with intensity ticks for channels ``x`` / ``y``."""
    if x is not None:
        pos, lab, minor = axis_ticks(adata, x, ax.get_xlim(), sample_id)
        ax.set_xticks(pos, lab)
        ax.set_xticks(minor, minor=True)
    if y is not None:
        pos, lab, minor = axis_ticks(adata, y, ax.get_ylim(), sample_id)
        ax.set_yticks(pos, lab)
        ax.set_yticks(minor, minor=True)
