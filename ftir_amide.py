"""FTIR amide I secondary-structure analysis (Agilent Cary 630 or any 2-column spectrum).

One engine shared by the notebook, the command line and the Dash app (app.py):

* wide-window fit (default 1480-1800 cm-1): polynomial baseline, amide II and ester C=O
  bands are fitted *together with* the amide I components, so their tails no longer bend
  the amide I baseline;
* components seeded from the 2nd derivative, then pruned when they collapse
  (tiny area or width pinned at FWHM_MIN) and refitted;
* global fitting: band centres and widths shared by all spectra, only amplitudes
  (and each spectrum's baseline / auxiliary bands) are free per spectrum;
* Monte-Carlo uncertainty with block-bootstrapped residuals and randomised starting points;
* sensitivity analysis over a grid of processing settings;
* metadata sheet (file -> sample, group, replicate, ...) and Excel/CSV/JSON export.

CLI:
    python ftir_amide.py --demo
    python ftir_amide.py data/*.csv --meta samples.csv --config settings.yaml --sensitivity
    python ftir_amide.py --write-config settings.yaml
"""
from __future__ import annotations

import io
import itertools
import json
import platform
import re
from dataclasses import asdict, dataclass, field, fields, replace
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from lmfit import Parameters
from scipy.interpolate import CubicSpline
from scipy.optimize import least_squares
from scipy.signal import find_peaks, savgol_filter

FWHM_PER_SIGMA = 2 * np.sqrt(2 * np.log(2))

DEFAULT_ASSIGNMENT = [
    (1600, 1625, "Side chains / aggregated strands"),
    (1625, 1640, "beta-sheet"),
    (1640, 1650, "Random coil"),
    (1650, 1660, "alpha-helix"),
    (1660, 1685, "beta-turn"),
    (1685, 1700.01, "beta-sheet (antiparallel, high freq.)"),
]

DEFAULT_SENSITIVITY_GRID = {
    "baseline_order": [1, 2],
    "wide_min": [1480.0, 1500.0],
    "sg_window_cm": [9.0, 11.0, 13.0],
    "center_tol": [3.0, 5.0],
    "shape": ["gaussian", "pseudovoigt"],
}


# --------------------------------------------------------------------------- settings
@dataclass
class Settings:
    # input
    y_mode: str = "auto"            # "auto", "absorbance" or "transmittance" (%T -> A)
    water_lo: float = 1900.0        # region used to scale the water/buffer reference
    water_hi: float = 2300.0
    # windows
    wide_min: float = 1480.0        # whole fitted window: amide II + amide I + ester C=O
    wide_max: float = 1800.0
    fit_min: float = 1600.0         # amide I: component search and % calculation
    fit_max: float = 1700.0
    baseline_order: int = 1         # polynomial fitted simultaneously with the bands
    aux_bands: list = field(default_factory=lambda: [
        dict(name="amide II", center=1545.0, tol=25.0, fwhm_min=20.0, fwhm_max=120.0),
        dict(name="ester/lipid C=O", center=1740.0, tol=20.0, fwhm_min=10.0, fwhm_max=80.0),
    ])
    # peak finding (2nd derivative)
    sg_window_cm: float = 11.0
    sg_order: int = 4
    prominence: float = 0.04        # fraction of the strongest 2nd-derivative minimum
    max_components: int = 8
    min_separation: float = 5.0
    manual_centres: list | None = None
    # fit
    fit_mode: str = "global"        # "global" (shared centres/widths) or "individual"
    shape: str = "gaussian"         # "gaussian" or "pseudovoigt"
    pv_fraction: float = 0.3        # Lorentzian fraction for pseudovoigt (fixed)
    center_tol: float = 4.0
    fwhm_min: float = 7.0
    fwhm_max: float = 26.0
    min_area_pct: float = 1.5       # prune components below this % of amide I area
    gap_fill_cm: float | None = 18.0  # try an extra band between centres further apart than this (None = off)
    bic_threshold: float = 10.0     # BIC decrease required to accept that extra band
    # uncertainty
    n_monte_carlo: int = 100
    seed: int = 0
    # assignment
    assignment: list = field(default_factory=lambda: [list(a) for a in DEFAULT_ASSIGNMENT])
    exclude_from_percent: list = field(default_factory=lambda: ["Side chains / aggregated strands"])
    combine: dict = field(default_factory=lambda: {"helix + coil": ["alpha-helix", "Random coil"]})
    group_regex: str = r"^(.*?)(?:[_\-\s]*(?:r|rep|replicate)?\d+)?$"

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, d):
        names = {f.name for f in fields(cls)}
        unknown = set(d) - names
        if unknown:
            raise ValueError(f"unknown settings: {sorted(unknown)}")
        return cls(**d)

    @classmethod
    def from_yaml(cls, path):
        import yaml
        return cls.from_dict(yaml.safe_load(Path(path).read_text()) or {})

    def to_yaml(self, path):
        import yaml
        Path(path).write_text(yaml.safe_dump(self.to_dict(), sort_keys=False))


# --------------------------------------------------------------------------- input
def _parse_text(text):
    """Parse any 2-column numeric text (CSV, TSV, ';'-separated with decimal comma, whitespace)."""
    rows = []
    for line in text.splitlines():
        line = line.strip()
        if not line or line[0] == "#":
            continue
        if "\t" in line or ";" in line:
            parts = [p.strip().replace(",", ".") for p in re.split(r"[\t;]+", line)]
        elif "," in line:
            parts = [p.strip() for p in line.split(",")]
        else:
            parts = line.split()
        try:
            rows.append((float(parts[0]), float(parts[1])))
        except (ValueError, IndexError):
            continue
    return np.array(rows, float).reshape(-1, 2)


def load_spectrum(source, name=None):
    """Read a Cary 630 / MicroLab export (CSV, TXT, DPT, XLSX). `source` is a path, bytes or a buffer."""
    label = str(name or source)
    if label.lower().endswith((".xlsx", ".xls")):
        buf = io.BytesIO(source) if isinstance(source, bytes) else source
        raw = pd.read_excel(buf, header=None)
        num = raw.apply(pd.to_numeric, errors="coerce").dropna(how="all", axis=1).dropna(how="any")
        arr = num.iloc[:, :2].to_numpy(float)
    else:
        if isinstance(source, bytes):
            text = source.decode("utf-8", errors="replace")
        elif hasattr(source, "read"):
            text = source.read()
            text = text.decode("utf-8", errors="replace") if isinstance(text, bytes) else text
        else:
            text = Path(source).read_text(errors="replace")
        arr = _parse_text(text)
    if len(arr) < 20:
        raise ValueError(f"{label}: fewer than 20 numeric (wavenumber, signal) rows found")
    x, y = arr[:, 0], arr[:, 1]
    if x.min() < 100 or x.max() > 10000:
        raise ValueError(f"{label}: first column does not look like wavenumber in cm-1")
    o = np.argsort(x)
    return x[o], y[o]


def load_metadata(source, name=None):
    """Sample sheet with a `file` column (file name, with or without extension) plus any other
    columns, e.g. sample, group, replicate, concentration, date. Returns a DataFrame indexed by file stem."""
    label = str(name or source)
    if label.lower().endswith((".xlsx", ".xls")):
        meta = pd.read_excel(io.BytesIO(source) if isinstance(source, bytes) else source)
    else:
        meta = pd.read_csv(io.BytesIO(source) if isinstance(source, bytes) else source, sep=None, engine="python")
    meta.columns = [str(c).strip().lower() for c in meta.columns]
    if "file" not in meta.columns:
        raise ValueError("metadata sheet needs a 'file' column")
    meta["file"] = meta["file"].astype(str).map(lambda s: Path(s.strip()).stem)
    return meta.set_index("file")


def to_absorbance(y, mode):
    if mode == "auto":
        mode = "transmittance" if np.nanmedian(y) > 5 else "absorbance"
    if mode == "transmittance":
        return 2 - np.log10(np.clip(y, 1e-6, None))
    return y


def subtract_water(x, y, wx, wy, lo=1900, hi=2300):
    """Scale the water/buffer spectrum so its ~2125 cm-1 combination band cancels, then subtract."""
    wy_i = np.interp(x, wx, wy)
    m = (x >= lo) & (x <= hi)
    k = np.linalg.lstsq(np.c_[wy_i[m], np.ones(m.sum())], y[m], rcond=None)[0][0]
    return y - k * wy_i, k


# --------------------------------------------------------------------------- demo data
DEMO_CENTRES = [1618, 1631, 1645, 1656, 1672, 1688]
DEMO_WIDTHS = [10, 14, 14, 14, 16, 12]
DEMO_GROUPS = {
    "native":    [0.012, 0.050, 0.030, 0.040, 0.020, 0.010],
    "conjugate": [0.020, 0.058, 0.032, 0.028, 0.020, 0.012],
}


def make_demo(heights=None, seed=1, scale=1.0):
    """Synthetic Cary 630-like spectrum with amide I, amide II and ester bands. Returns x, y, true %."""
    rng = np.random.default_rng(seed)
    heights = DEMO_GROUPS["native"] if heights is None else heights
    x = np.arange(650, 4000, 1.928)
    g = lambda c, f, a: a * np.exp(-(x - c) ** 2 / (2 * (f / FWHM_PER_SIGMA) ** 2))
    y = sum(g(c, f, a) for c, f, a in zip(DEMO_CENTRES, DEMO_WIDTHS, heights))
    y += .004 * np.exp(-(x - 1550) ** 2 / (2 * 40 ** 2)) + .003 * np.exp(-(x - 1740) ** 2 / (2 * 25 ** 2))
    y = scale * y + .0005 + (x - 1600) * rng.uniform(1e-6, 3e-6)
    y += rng.normal(0, 2e-4, x.size)
    area = {c: f * a for c, f, a in zip(DEMO_CENTRES, DEMO_WIDTHS, heights)}
    return x, y, area


def make_demo_set(n_rep=3, seed=1):
    """Three native + three conjugate replicates with pressure (scale) and composition jitter."""
    rng = np.random.default_rng(seed)
    samples, truth = {}, {}
    for grp, h in DEMO_GROUPS.items():
        for r in range(1, n_rep + 1):
            hj = np.array(h) * rng.normal(1, 0.04, len(h))
            x, y, area = make_demo(hj, seed=int(rng.integers(1e6)), scale=rng.uniform(0.8, 1.2))
            samples[f"{grp}_r{r}"] = (x, y)
            truth[f"{grp}_r{r}"] = area
    return samples, truth


def truth_percent(area_by_centre, cfg):
    t = pd.DataFrame({"centre": list(area_by_centre), "area": list(area_by_centre.values())})
    return percentages(t, cfg)


# --------------------------------------------------------------------------- 2nd derivative
def second_derivative(x, y, cfg, step=0.5):
    xi = np.arange(x.min(), x.max() + 1e-9, step)
    yi = CubicSpline(x, y)(xi)
    w = int(round(cfg.sg_window_cm / step)) | 1
    return xi, savgol_filter(yi, w, cfg.sg_order, deriv=2, delta=step)


def find_centres(spectra, cfg):
    """Component centres from minima of the mean 2nd derivative of the (normalised) spectra.
    The derivative is computed over the wide window, so the amide I window edges are not edges
    of the data and no spurious minima appear there."""
    d2s = [second_derivative(x, y, cfg) for x, y in spectra.values()]
    lo = max(d[0][0] for d in d2s)
    hi = min(d[0][-1] for d in d2s)
    xi = np.arange(lo, hi + 1e-9, 0.5)
    d2 = np.mean([np.interp(xi, a, b) for a, b in d2s], axis=0)
    if cfg.manual_centres:
        return np.sort(np.asarray(cfg.manual_centres, float)), (xi, d2)
    m = (xi >= cfg.fit_min) & (xi <= cfg.fit_max)
    xs, neg = xi[m], -d2[m]
    if neg.max() <= 0:
        return np.array([]), (xi, d2)
    pk, pr = find_peaks(neg, prominence=cfg.prominence * neg.max(), distance=max(1, int(cfg.min_separation / 0.5)))
    keep = np.argsort(pr["prominences"])[::-1][:cfg.max_components]
    return np.sort(xs[pk][keep]), (xi, d2)


# --------------------------------------------------------------------------- model
def _band(x, area, centre, fwhm, shape="gaussian", eta=0.0):
    s = fwhm / FWHM_PER_SIGMA
    g = area / (s * np.sqrt(2 * np.pi)) * np.exp(-0.5 * ((x - centre) / s) ** 2)
    if shape != "pseudovoigt":
        return g
    hw = fwhm / 2
    lor = area * hw / np.pi / ((x - centre) ** 2 + hw ** 2)
    return (1 - eta) * g + eta * lor


def _active_aux(cfg):
    return [b for b in cfg.aux_bands if cfg.wide_min < b["center"] < cfg.wide_max]


def _tvar(x, cfg):
    mid, half = (cfg.wide_max + cfg.wide_min) / 2, (cfg.wide_max - cfg.wide_min) / 2
    return (x - mid) / half


def _evaluate(v, j, x, n_comp, cfg):
    """Return amide I components (n_comp, n), auxiliary bands (n_aux, n) and baseline (n,) of spectrum j."""
    eta = cfg.pv_fraction
    comps = np.array([_band(x, v[f"s{j}_a{i}"], v[f"c{i}"], v[f"w{i}"], cfg.shape, eta) for i in range(n_comp)]).reshape(n_comp, -1)
    aux = np.array([_band(x, v[f"s{j}_x{k}_a"], v[f"s{j}_x{k}_c"], v[f"s{j}_x{k}_w"])
                    for k in range(len(_active_aux(cfg)))]).reshape(-1, x.size)
    t = _tvar(x, cfg)
    base = sum(v[f"s{j}_b{q}"] * t ** q for q in range(cfg.baseline_order + 1))
    return comps, aux, base


def _build_params(spectra, centres, cfg, rng=None):
    """Shared centres c{i} and widths w{i}; per-spectrum amplitudes, auxiliary bands and baseline.
    With `rng`, starting centres/widths are randomised inside their bounds (used by Monte-Carlo)."""
    p = Parameters()
    for i, c in enumerate(centres):
        c0, w0 = c, 12.0
        if rng is not None:
            c0 = c + rng.uniform(-cfg.center_tol / 2, cfg.center_tol / 2)
            w0 = rng.uniform(cfg.fwhm_min + 1, min(cfg.fwhm_max - 1, 20))
        p.add(f"c{i}", value=c0, min=c - cfg.center_tol, max=c + cfg.center_tol)
        p.add(f"w{i}", value=w0, min=cfg.fwhm_min, max=cfg.fwhm_max)
    for j, (x, y) in enumerate(spectra.values()):
        floor = float(np.min(y))
        ymax = float(np.max(y) - floor)
        for i, c in enumerate(centres):
            h = max(float(np.interp(c, x, y)) - floor, 0.05 * ymax) * 0.6
            p.add(f"s{j}_a{i}", value=h * 12 * 1.0645, min=0, max=10 * ymax * cfg.fwhm_max * 1.0645)
        for k, b in enumerate(_active_aux(cfg)):
            w = (b["fwhm_min"] + b["fwhm_max"]) / 2
            h = max(float(np.interp(b["center"], x, y)) - floor, 0.01 * ymax) * 0.8
            p.add(f"s{j}_x{k}_a", value=h * w * 1.0645, min=0, max=20 * ymax * b["fwhm_max"] * 1.0645)
            p.add(f"s{j}_x{k}_c", value=b["center"], min=b["center"] - b["tol"], max=b["center"] + b["tol"])
            p.add(f"s{j}_x{k}_w", value=w, min=b["fwhm_min"], max=b["fwhm_max"])
        for q in range(cfg.baseline_order + 1):
            p.add(f"s{j}_b{q}", value=floor if q == 0 else 0.0)
    return p


def _residual(v, spectra, n_comp, cfg):
    out = []
    for j, (x, y) in enumerate(spectra.values()):
        comps, aux, base = _evaluate(v, j, x, n_comp, cfg)
        out.append(comps.sum(0) + aux.sum(0) + base - y)
    return np.concatenate(out)


def assign(c, cfg):
    for lo, hi, lab in cfg.assignment:
        if lo <= c < hi:
            return lab
    return "Unassigned"


def percentages(table, cfg):
    t = table.copy()
    if "assignment" not in t:
        t["assignment"] = t["centre"].map(lambda c: assign(c, cfg))
    use = t[(t.centre >= cfg.fit_min) & (t.centre <= cfg.fit_max) & (~t.assignment.isin(cfg.exclude_from_percent))]
    s = use.groupby("assignment")["area"].sum()
    return 100 * s / s.sum()


def combined(pct, cfg):
    return pd.Series({name: pct.reindex(parts).fillna(0).sum() for name, parts in cfg.combine.items()}, dtype=float)


# --------------------------------------------------------------------------- fitting
@dataclass
class SampleFit:
    name: str
    x: np.ndarray
    y: np.ndarray            # normalised absorbance in the wide window
    scale: float             # y_raw = y * scale
    best: np.ndarray
    comps: np.ndarray
    aux: np.ndarray
    baseline: np.ndarray
    table: pd.DataFrame
    pct: pd.Series
    r2: float
    rmse: float
    mc: pd.DataFrame | None = None

    @property
    def corrected(self):
        """Data with baseline and auxiliary bands removed: the amide I signal alone."""
        return self.y - self.baseline - self.aux.sum(0)


@dataclass
class GroupFit:
    names: list
    centres: np.ndarray       # starting centres after pruning
    result: FitResult
    warnings: list


def _sample_tables(v, spectra, n_comp, cfg):
    out = {}
    for j, (name, (x, y)) in enumerate(spectra.items()):
        comps, aux, base = _evaluate(v, j, x, n_comp, cfg)
        best = comps.sum(0) + aux.sum(0) + base
        rows = [dict(component=i + 1, centre=v[f"c{i}"], fwhm=v[f"w{i}"], area=v[f"s{j}_a{i}"]) for i in range(n_comp)]
        t = pd.DataFrame(rows, columns=["component", "centre", "fwhm", "area"])
        t["area_pct"] = 100 * t.area / t.area.sum() if t.area.sum() > 0 else 0.0
        t["assignment"] = t.centre.map(lambda c: assign(c, cfg))
        ss_res, ss_tot = np.sum((y - best) ** 2), np.sum((y - y.mean()) ** 2)
        out[name] = dict(comps=comps, aux=aux, base=base, best=best, table=t,
                         r2=1 - ss_res / ss_tot, rmse=float(np.sqrt(ss_res / y.size)))
    return out


@dataclass
class FitResult:
    """Minimal stand-in for lmfit's MinimizerResult."""
    params: Parameters
    var_names: list
    covar: np.ndarray | None
    chisqr: float
    bic: float
    nfev: int
    success: bool


def _fit_once(spectra, centres, cfg, rng=None):
    """Bounded least squares (scipy TRF). Per-spectrum parameters only touch that spectrum's residuals,
    so the same parameter of every spectrum is perturbed in one function call: the finite-difference
    Jacobian costs (shared + per-spectrum) calls instead of one call per parameter."""
    params = _build_params(spectra, centres, cfg, rng)
    names = list(params)
    lo = np.array([params[n].min for n in names])
    hi = np.array([params[n].max for n in names])
    x0 = np.clip([params[n].value for n in names], lo, hi)
    n_comp = len(centres)
    fun = lambda v: _residual(dict(zip(names, v)), spectra, n_comp, cfg)

    off = np.r_[0, np.cumsum([len(x) for x, _ in spectra.values()])]
    rows, groups = [], {}
    for k, n in enumerate(names):
        m = re.match(r"s(\d+)_(.*)", n)
        if m:
            j = int(m.group(1))
            rows.append(slice(off[j], off[j + 1]))
            groups.setdefault(m.group(2), []).append(k)
        else:
            rows.append(slice(None))
            groups[n] = [k]
    groups = [np.array(g) for g in groups.values()]

    def jac(v):
        f0 = fun(v)
        J = np.zeros((f0.size, v.size))
        h = 1.5e-8 * np.maximum(1.0, np.abs(v))
        h = np.where(v + h > hi, -h, h)              # stay inside the bounds
        for g in groups:
            v2 = v.copy()
            v2[g] += h[g]
            df = fun(v2) - f0
            for k in g:
                J[rows[k], k] = df[rows[k]] / h[k]
        return J

    r = least_squares(fun, x0, jac=jac, bounds=(lo, hi), method="trf")
    for n, v in zip(names, r.x):
        params[n].value = v
    J = r.jac
    npts, k = r.fun.size, len(names)
    chisqr = float(r.fun @ r.fun)
    try:
        covar = np.linalg.pinv(J.T @ J) * chisqr / max(npts - k, 1)
    except np.linalg.LinAlgError:
        covar = None
    bic = npts * np.log(chisqr / npts) + np.log(npts) * k
    return FitResult(params, names, covar, chisqr, bic, r.nfev, r.success)


def _at_bound(par, rel=1e-3):
    span = par.max - par.min
    return np.isfinite(span) and (par.value - par.min < rel * span or par.max - par.value < rel * span)


def fit_group(spectra, centres, cfg):
    """Fit spectra together (shared centres/widths), pruning collapsed components and refitting.
    Then, where neighbouring centres are further apart than `gap_fill_cm` (a band hidden between
    two stronger ones is often invisible in the 2nd derivative), try one extra component in the gap
    and keep it only if BIC improves by more than `bic_threshold`."""
    warn = []
    centres = list(np.asarray(centres, float))
    if len(centres) == 0:
        raise ValueError("no amide I components found: lower `prominence` or set `manual_centres`")
    res, centres = _fit_pruned(spectra, centres, cfg, warn)
    while cfg.gap_fill_cm and not cfg.manual_centres and len(centres) < cfg.max_components:
        cs = sorted(centres)
        cands = [(a + b) / 2 for a, b in zip(cs, cs[1:]) if b - a > cfg.gap_fill_cm]
        trials = []
        for c in cands:
            w = []
            r, kept = _fit_pruned(spectra, sorted(cs + [c]), cfg, w)
            if len(kept) > len(cs):
                trials.append((r.bic, c, r, kept, w))
        if not trials:
            break
        bic, c, r, kept, w = min(trials, key=lambda t: t[0])
        if bic > res.bic - cfg.bic_threshold:
            break
        warn += w + [f"added component near {c:.1f} cm-1 (gap in the 2nd derivative, delta BIC = {bic - res.bic:.0f})"]
        res, centres = r, kept

    for i in range(len(centres)):
        for key in ("c", "w"):
            if _at_bound(res.params[f"{key}{i}"]):
                what = "centre" if key == "c" else "FWHM"
                warn.append(f"component at {res.params[f'c{i}'].value:.1f} cm-1: {what} at its limit "
                            f"({res.params[f'{key}{i}'].value:.1f}); consider widening CENTER_TOL / FWHM range")
    warn += _correlation_warnings(res, spectra, centres, cfg)
    return GroupFit(list(spectra), np.array(centres), res, warn)


def _fit_pruned(spectra, centres, cfg, warn):
    for _ in range(5):
        res = _fit_once(spectra, centres, cfg)
        tabs = _sample_tables(res.params.valuesdict(), spectra, len(centres), cfg)
        pct = np.array([t["table"].area_pct.to_numpy() for t in tabs.values()])   # samples x comps
        max_pct = pct.max(0)
        pinned = np.array([res.params[f"w{i}"].value - cfg.fwhm_min < 1e-3 * (cfg.fwhm_max - cfg.fwhm_min)
                           for i in range(len(centres))])
        drop = [i for i in range(len(centres)) if max_pct[i] < cfg.min_area_pct or (pinned[i] and max_pct[i] < 5)]
        if not drop or len(centres) - len(drop) < 2:
            break
        warn.append("pruned " + ", ".join(
            f"{res.params[f'c{i}'].value:.1f} cm-1 (area {max_pct[i]:.1f} %{', width pinned at FWHM_MIN' if pinned[i] else ''})"
            for i in drop) + "; refitted")
        centres = [c for i, c in enumerate(centres) if i not in drop]
    return res, centres


def _correlation_warnings(res, spectra, centres, cfg, limit=0.9):
    if getattr(res, "covar", None) is None:
        return ["covariance not available: parameters may be poorly determined"]
    idx = {n: k for k, n in enumerate(res.var_names)}
    cov = res.covar
    sd = np.sqrt(np.clip(np.diag(cov), 1e-300, None))
    out = set()
    for j in range(len(spectra)):
        for a, b in itertools.combinations(range(len(centres)), 2):
            pa, pb = f"s{j}_a{a}", f"s{j}_a{b}"
            if pa in idx and pb in idx:
                r = cov[idx[pa], idx[pb]] / (sd[idx[pa]] * sd[idx[pb]])
                la, lb = assign(res.params[f"c{a}"].value, cfg), assign(res.params[f"c{b}"].value, cfg)
                if abs(r) > limit and la != lb:
                    out.add(f"areas of {res.params[f'c{a}'].value:.0f} ({la}) and {res.params[f'c{b}'].value:.0f} ({lb}) "
                            f"are strongly correlated (r = {r:.2f}); their split is uncertain, see the combined value")
    return sorted(out)


# --------------------------------------------------------------------------- analysis
@dataclass
class Analysis:
    cfg: Settings
    fits: dict                 # name -> SampleFit
    groups: list               # GroupFit
    deriv: dict                # group key -> (xi, d2)
    meta: pd.DataFrame
    warnings: list
    sensitivity: dict | None = None

    # ---- tables
    def percent_long(self):
        rows = []
        for n, f in self.fits.items():
            pct = pd.concat([f.pct, combined(f.pct, self.cfg)])
            kind = ["structure"] * len(f.pct) + ["combined"] * len(self.cfg.combine)
            mc = None
            if f.mc is not None and len(f.mc):
                mc = pd.concat([f.mc, f.mc.apply(lambda r: combined(r, self.cfg), axis=1)], axis=1)
            for (lab, v), k in zip(pct.items(), kind):
                row = dict(sample=n, structure=lab, kind=k, percent=v)
                if mc is not None and lab in mc:
                    row.update(sd_mc=mc[lab].std(ddof=1), ci95_lo=mc[lab].quantile(.025), ci95_hi=mc[lab].quantile(.975))
                rows.append(row)
        df = pd.DataFrame(rows)
        return df.merge(self.meta, left_on="sample", right_index=True, how="left")

    def components_long(self):
        return pd.concat([f.table.assign(sample=n) for n, f in self.fits.items()], ignore_index=True)[
            ["sample", "component", "centre", "fwhm", "area", "area_pct", "assignment"]]

    def fit_quality(self):
        return pd.DataFrame([dict(sample=n, R2=f.r2, rmse=f.rmse, n_components=len(f.table),
                                  scale=f.scale) for n, f in self.fits.items()])

    def summary_wide(self):
        return self.percent_long().pivot(index="structure", columns="sample", values="percent")

    def group_summary(self):
        d = self.percent_long()
        g = d.groupby(["group", "structure", "kind"], sort=False)
        out = g.percent.agg(mean="mean", sd="std", n="count")
        if "sd_mc" in d:
            out["mean_sd_mc"] = g.sd_mc.mean()
        return out.reset_index()


def _infer_meta(names, meta, cfg):
    df = pd.DataFrame(index=pd.Index(list(names), name="file"))
    if meta is not None:
        df = df.join(meta, how="left")
    if "group" not in df or df["group"].isna().any():
        inferred = pd.Series({n: (re.match(cfg.group_regex, n).group(1) or n) for n in names})
        df["group"] = df["group"].fillna(inferred) if "group" in df else inferred
    if "replicate" not in df:
        df["replicate"] = df.groupby("group").cumcount() + 1
    return df


def preprocess(samples, cfg, water=None, log=None):
    """To absorbance, optional water subtraction, crop to the wide window and normalise.
    No baseline is subtracted here: it is fitted together with the bands."""
    out, scales = {}, {}
    if water is not None:
        water = (water[0], to_absorbance(water[1], cfg.y_mode))
    for n, (x, y) in samples.items():
        y = to_absorbance(np.asarray(y, float), cfg.y_mode)
        if water is not None:
            y, k = subtract_water(x, y, *water, cfg.water_lo, cfg.water_hi)
            if log is not None:
                log.append(f"{n}: water scale factor {k:.3f}")
        m = (x >= cfg.wide_min) & (x <= cfg.wide_max)
        if m.sum() < 30:
            raise ValueError(f"{n}: fewer than 30 points between {cfg.wide_min} and {cfg.wide_max} cm-1")
        xc, yc = x[m], y[m]
        a1 = (xc >= cfg.fit_min) & (xc <= cfg.fit_max)
        s = float(np.ptp(yc[a1])) or 1.0
        out[n], scales[n] = (xc, yc / s), s
    return out, scales


def run_analysis(samples, cfg=None, meta=None, water=None, monte_carlo=True, progress=None):
    """Full pipeline. `samples`: {name: (wavenumber, signal)}. Returns an Analysis."""
    cfg = cfg or Settings()
    log = []
    spectra, scales = preprocess(samples, cfg, water, log)
    batches = [list(spectra)] if cfg.fit_mode == "global" else [[n] for n in spectra]
    fits, groups, deriv = {}, [], {}
    for names in batches:
        sub = {n: spectra[n] for n in names}
        centres, d2 = find_centres(sub, cfg)
        deriv[" + ".join(names) if len(names) < 4 else f"mean of {len(names)} spectra"] = d2
        if len(centres) < 3:
            log.append(f"{', '.join(names)}: only {len(centres)} components found; lower `prominence` or check smoothing/noise")
        gf = fit_group(sub, centres, cfg)
        groups.append(gf)
        log += [f"[{', '.join(names) if len(names) < 4 else 'global'}] {w}" for w in gf.warnings]
        tabs = _sample_tables(gf.result.params.valuesdict(), sub, len(gf.centres), cfg)
        for n, t in tabs.items():
            x, y = sub[n]
            fits[n] = SampleFit(n, x, y, scales[n], t["best"], t["comps"], t["aux"], t["base"],
                                t["table"], percentages(t["table"], cfg), t["r2"], t["rmse"])
    a = Analysis(cfg, fits, groups, deriv, _infer_meta(spectra, meta, cfg), log)
    if monte_carlo and cfg.n_monte_carlo > 0:
        run_monte_carlo(a, spectra, progress=progress)
    return a


# --------------------------------------------------------------------------- uncertainty
def _block_bootstrap(resid, block, rng):
    n = resid.size
    starts = rng.integers(0, n, size=int(np.ceil(n / block)))
    idx = (starts[:, None] + np.arange(block)[None, :]).ravel() % n
    return resid[idx[:n]]


def run_monte_carlo(analysis, spectra, progress=None):
    """Refit noise-resampled copies of each spectrum. Residuals are block-bootstrapped (~10 cm-1 blocks)
    so correlated misfit is kept, and each refit starts from randomised centres/widths so alternative
    minima are explored rather than only the neighbourhood of the best fit."""
    cfg = analysis.cfg
    rng = np.random.default_rng(cfg.seed)
    total = cfg.n_monte_carlo * len(analysis.groups)
    done = 0
    for gf in analysis.groups:
        rows = {n: [] for n in gf.names}
        for _ in range(cfg.n_monte_carlo):
            sim = {}
            for n in gf.names:
                f = analysis.fits[n]
                block = max(3, int(round(10 / np.mean(np.diff(f.x)))))
                sim[n] = (f.x, f.best + _block_bootstrap(f.y - f.best, block, rng))
            try:
                r = _fit_once(sim, gf.centres, cfg, rng=rng)
                tabs = _sample_tables(r.params.valuesdict(), sim, len(gf.centres), cfg)
                for n in gf.names:
                    rows[n].append(percentages(tabs[n]["table"], cfg))
            except Exception:
                pass
            done += 1
            if progress:
                progress(done / total)
        for n in gf.names:
            analysis.fits[n].mc = pd.DataFrame(rows[n]).fillna(0.0)
    return analysis


# --------------------------------------------------------------------------- sensitivity
def run_sensitivity(samples, cfg, grid=None, meta=None, water=None, progress=None):
    """Re-run the whole pipeline for every combination in `grid` (Monte-Carlo off).
    Returns dict(runs=long table, summary=spread per sample/structure, effects=main effect of each setting)."""
    grid = grid or DEFAULT_SENSITIVITY_GRID
    keys = list(grid)
    combos = list(itertools.product(*grid.values()))
    rows, failed = [], 0
    for r, combo in enumerate(combos):
        c = replace(cfg, n_monte_carlo=0, **dict(zip(keys, combo)))
        try:
            a = run_analysis(samples, c, meta=meta, water=water, monte_carlo=False)
            for n, f in a.fits.items():
                pct = pd.concat([f.pct, combined(f.pct, cfg)])
                rows += [dict(run=r, **dict(zip(keys, combo)), sample=n, structure=lab, percent=v) for lab, v in pct.items()]
        except Exception:
            failed += 1
        if progress:
            progress((r + 1) / len(combos))
    runs = pd.DataFrame(rows)
    if runs.empty:
        raise RuntimeError("every sensitivity run failed")
    # structures absent in a run count as 0 %
    full = runs.pivot_table(index=["run", *keys, "sample"], columns="structure", values="percent", fill_value=0.0)
    runs = full.stack().rename("percent").reset_index()
    summary = runs.groupby(["sample", "structure"]).percent.agg(median="median", min="min", max="max", sd="std")
    summary["range"] = summary["max"] - summary["min"]
    effects = {}
    for k in keys:
        m = runs.groupby(["sample", "structure", k]).percent.mean().groupby(["sample", "structure"])
        effects[k] = (m.max() - m.min()).groupby("structure").mean()
    effects = pd.DataFrame(effects)
    effects.columns.name = "setting"
    return dict(runs=runs, summary=summary.reset_index(), effects=effects.round(2).reset_index(),
                n_runs=len(combos), n_failed=failed, grid=grid)


# --------------------------------------------------------------------------- export
def _versions():
    import lmfit, scipy
    return dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__,
                scipy=scipy.__version__, lmfit=lmfit.__version__)


def export(analysis, outdir, figures=True):
    """Write CSVs, one Excel workbook with every table + settings, results.json and (optionally) PNG plots."""
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    tables = {
        "percent_long": analysis.percent_long(),
        "summary_percent": analysis.summary_wide().reset_index(),
        "group_summary": analysis.group_summary(),
        "components": analysis.components_long(),
        "fit_quality": analysis.fit_quality(),
        "metadata": analysis.meta.reset_index(),
    }
    s = analysis.sensitivity
    if s:
        tables.update(sensitivity_summary=s["summary"], sensitivity_effects=s["effects"], sensitivity_runs=s["runs"])
    for k, df in tables.items():
        df.to_csv(out / f"{k}.csv", index=False)
    settings = pd.DataFrame([(k, json.dumps(v)) for k, v in analysis.cfg.to_dict().items()], columns=["setting", "value"])
    with pd.ExcelWriter(out / "results.xlsx") as xw:
        for k, df in tables.items():
            df.to_excel(xw, sheet_name=k[:31], index=False)
        settings.to_excel(xw, sheet_name="settings", index=False)
        pd.DataFrame({"warning": analysis.warnings}).to_excel(xw, sheet_name="warnings", index=False)
    pl = analysis.percent_long()
    json.dump(dict(
        created=datetime.now().isoformat(timespec="seconds"), versions=_versions(),
        settings=analysis.cfg.to_dict(), warnings=analysis.warnings,
        samples={n: dict(R2=f.r2, percent=pl[pl["sample"] == n].set_index("structure").percent.round(3).to_dict())
                 for n, f in analysis.fits.items()},
    ), open(out / "results.json", "w"), indent=2, default=str)
    if figures:
        import matplotlib
        import matplotlib.pyplot as plt
        for n in analysis.fits:
            fig = plot_fit(analysis, n)
            fig.savefig(out / f"{n}_fit.png", dpi=300)
            plt.close(fig)
        fig = plot_groups(analysis)
        fig.savefig(out / "group_comparison.png", dpi=200)
        plt.close(fig)
        if s:
            fig = plot_sensitivity(analysis)
            fig.savefig(out / "sensitivity.png", dpi=200)
            plt.close(fig)
    return out


# --------------------------------------------------------------------------- plots (matplotlib)
def plot_fit(analysis, name):
    import matplotlib.pyplot as plt
    f, cfg = analysis.fits[name], analysis.cfg
    fig, (a0, a1, a2) = plt.subplots(3, 1, figsize=(7.2, 7.6), gridspec_kw=dict(height_ratios=[2.2, 3, 1]))
    a0.plot(f.x, f.y, "k.", ms=2.5, label="data")
    a0.plot(f.x, f.best, "r", lw=1.4, label="total fit")
    a0.plot(f.x, f.baseline, color="grey", ls="--", lw=1, label="baseline")
    for b, cur in zip(_active_aux(cfg), f.aux):
        a0.plot(f.x, cur + f.baseline, ls=":", lw=1.2, label=b["name"])
    a0.axvspan(cfg.fit_min, cfg.fit_max, color="grey", alpha=.07)
    a0.set_xlim(cfg.wide_max, cfg.wide_min); a0.set_ylabel("A (norm.)"); a0.legend(frameon=False, fontsize=7, ncol=3)
    a0.set_title(f"{name}   R$^2$={f.r2:.4f}   {len(f.table)} components   ({cfg.fit_mode} fit)", fontsize=10)

    m = (f.x >= cfg.fit_min - 25) & (f.x <= cfg.fit_max + 25)
    a1.plot(f.x[m], f.corrected[m], "k.", ms=3, label="amide I (baseline + aux removed)")
    a1.plot(f.x[m], f.comps.sum(0)[m], "r", lw=1.5, label="sum of components")
    for cur, row in zip(f.comps, f.table.itertuples()):
        a1.fill_between(f.x[m], 0, cur[m], alpha=.35)
        a1.text(row.centre, cur[m].max() * 1.03, f"{row.centre:.0f}", ha="center", fontsize=7)
    a1.set_xlim(cfg.fit_max + 25, cfg.fit_min - 25); a1.set_ylabel("A (norm.)"); a1.legend(frameon=False, fontsize=7)

    a2.plot(f.x, f.y - f.best, "grey", lw=.8); a2.axhline(0, color="k", lw=.5)
    a2.set_xlim(cfg.wide_max, cfg.wide_min); a2.set_ylabel("Residual"); a2.set_xlabel("Wavenumber (cm$^{-1}$)")
    for ax in (a0, a1, a2):
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return fig


def plot_second_derivative(analysis):
    import matplotlib.pyplot as plt
    cfg = analysis.cfg
    fig, axs = plt.subplots(len(analysis.deriv), 1, figsize=(7, 2.4 * len(analysis.deriv)), squeeze=False)
    for ax, ((label, (xi, d2)), gf) in zip(axs[:, 0], zip(analysis.deriv.items(), analysis.groups)):
        m = (xi >= cfg.fit_min - 30) & (xi <= cfg.fit_max + 30)
        ax.plot(xi[m], d2[m], "k", lw=1)
        for c in gf.centres:
            ax.axvline(c, color="tab:red", lw=.8, ls="--")
        ax.set_xlim(cfg.fit_max + 30, cfg.fit_min - 30); ax.set_ylabel("2nd deriv.")
        ax.set_title(f"{label}: " + ", ".join(f"{c:.1f}" for c in gf.centres), fontsize=8)
        ax.spines[["top", "right"]].set_visible(False)
    axs[-1, 0].set_xlabel("Wavenumber (cm$^{-1}$)")
    fig.tight_layout()
    return fig


def plot_groups(analysis):
    """Mean +/- SD across replicates per group, replicate values as dots."""
    import matplotlib.pyplot as plt
    d = analysis.percent_long()
    structs = list(dict.fromkeys(d.structure))
    groups = list(dict.fromkeys(d.group))
    fig, ax = plt.subplots(figsize=(min(12, 1.2 * len(structs) + 3), 3.8))
    w = 0.8 / len(groups)
    for k, g in enumerate(groups):
        dg = d[d.group == g]
        pos = np.arange(len(structs)) + (k - (len(groups) - 1) / 2) * w
        stats = dg.groupby("structure").percent.agg(["mean", "std"]).reindex(structs)
        ax.bar(pos, stats["mean"], w * .9, yerr=stats["std"].fillna(0), capsize=3, color=f"C{k % 10}", alpha=.6, label=g)
        for p, s in zip(pos, structs):
            v = dg[dg.structure == s].percent.to_numpy()
            ax.plot(np.full(v.size, p), v, "k.", ms=4)
    ax.set_xticks(range(len(structs)), structs, rotation=25, ha="right", fontsize=8)
    ax.set_ylabel("% of amide I"); ax.legend(frameon=False)
    ax.set_title("Group comparison: mean ± SD of replicates (dots = replicates)", fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return fig


def plot_sensitivity(analysis):
    import matplotlib.pyplot as plt
    runs = analysis.sensitivity["runs"]
    samples = list(analysis.fits)
    structs = list(dict.fromkeys(runs.structure))
    fig, ax = plt.subplots(figsize=(min(12, max(7, 1.3 * len(structs) * max(1, len(samples) / 3))), 4))
    w = 0.8 / len(samples)
    for k, n in enumerate(samples):
        d = runs[runs["sample"] == n]
        data = [d[d.structure == s].percent.to_numpy() for s in structs]
        pos = np.arange(len(structs)) + (k - (len(samples) - 1) / 2) * w
        ax.boxplot(data, positions=pos, widths=w * .9, showfliers=False, patch_artist=True,
                   boxprops=dict(facecolor=f"C{k % 10}", alpha=.5), medianprops=dict(color="k"))
        ref = analysis.fits[n].pct.reindex(structs)
        ref = ref.fillna(combined(analysis.fits[n].pct, analysis.cfg).reindex(structs))
        ax.plot(pos, ref.to_numpy(), "k_", ms=10, mew=2)
        ax.plot([], [], "s", color=f"C{k % 10}", alpha=.5, label=n)
    ax.set_xticks(range(len(structs)), structs, rotation=25, ha="right", fontsize=8)
    ax.set_ylabel("% across settings grid"); ax.legend(frameon=False, fontsize=7, ncol=min(len(samples), 6))
    ax.set_title(f"Sensitivity: {analysis.sensitivity['n_runs']} setting combinations (black bar = chosen settings)", fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------- CLI
def _main(argv=None):
    import argparse
    import glob
    ap = argparse.ArgumentParser(description="FTIR amide I secondary-structure analysis")
    ap.add_argument("files", nargs="*", help="spectra (CSV/TXT/XLSX); wildcards allowed")
    ap.add_argument("--meta", help="sample sheet with a 'file' column (+ sample, group, replicate, ...)")
    ap.add_argument("--water", help="water/buffer reference spectrum")
    ap.add_argument("--config", help="YAML settings file (see --write-config)")
    ap.add_argument("--out", default="ftir_results")
    ap.add_argument("--mode", choices=["global", "individual"], help="override fit_mode")
    ap.add_argument("--mc", type=int, help="override n_monte_carlo")
    ap.add_argument("--sensitivity", action="store_true", help="run the settings-grid sensitivity analysis")
    ap.add_argument("--demo", action="store_true", help="run on synthetic native/conjugate replicates")
    ap.add_argument("--write-config", metavar="PATH", help="write default settings to YAML and exit")
    a = ap.parse_args(argv)

    if a.write_config:
        Settings().to_yaml(a.write_config); print("wrote", a.write_config); return
    cfg = Settings.from_yaml(a.config) if a.config else Settings()
    if a.mode: cfg.fit_mode = a.mode
    if a.mc is not None: cfg.n_monte_carlo = a.mc
    paths = [p for f in a.files for p in (glob.glob(f) or [f])]
    if a.demo or not paths:
        samples, truth = make_demo_set()
        print("demo data:", ", ".join(samples))
    else:
        samples = {Path(p).stem: load_spectrum(p) for p in paths}
    meta = load_metadata(a.meta) if a.meta else None
    water = load_spectrum(a.water) if a.water else None

    an = run_analysis(samples, cfg, meta=meta, water=water,
                      progress=lambda f: print(f"\rMonte-Carlo {f:5.0%}", end="", flush=True))
    print()
    if a.sensitivity:
        an.sensitivity = run_sensitivity(samples, cfg, meta=meta, water=water,
                                         progress=lambda f: print(f"\rsensitivity {f:5.0%}", end="", flush=True))
        print()
    for w in an.warnings:
        print("WARNING", w)
    print(an.fit_quality().round(5).to_string(index=False))
    print(an.summary_wide().round(1).to_string())
    print(an.group_summary().round(2).to_string(index=False))
    print("results in", export(an, a.out).resolve())


if __name__ == "__main__":
    _main()
