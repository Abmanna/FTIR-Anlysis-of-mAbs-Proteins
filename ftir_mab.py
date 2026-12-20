"""Monoclonal-antibody (mAb) support and a PLS regression model for the amide I pipeline.

Three parts, all independent of the band-fitting engine (ftir_amide.py) so they can cross-check it:

1. MAB_LIBRARY / match_mab      metadata only (isotype, target). No spectra are bundled.
2. Spectral comparison           2nd-derivative correlation against a reference lot (the usual
                                 FTIR "higher-order structure" similarity test for biosimilars),
                                 plus simple aggregation / shape indices.
3. PLS model                     predicts % structure straight from the 2nd-derivative spectrum.
                                 Trained on synthetic spectra by default; replace or extend with real
                                 reference proteins (spectrum + known % from X-ray/DSSP) via
                                 `train_model(reference=...)`.  Synthetic-only training reproduces the
                                 band assignment of settings.yaml, it does NOT add independent knowledge.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import KFold

import ftir_amide as fa

# --------------------------------------------------------------------------- 1. library (metadata only)
# Facts: isotype/format and target of the marketed antibody. Spectra are NOT included.
MAB_LIBRARY = {
    "trastuzumab":   dict(isotype="IgG1 kappa", format="humanised", target="HER2"),
    "omalizumab":    dict(isotype="IgG1 kappa", format="humanised", target="IgE"),
    "bevacizumab":   dict(isotype="IgG1 kappa", format="humanised", target="VEGF-A"),
    "rituximab":     dict(isotype="IgG1 kappa", format="chimeric",  target="CD20"),
    "infliximab":    dict(isotype="IgG1 kappa", format="chimeric",  target="TNF-alpha"),
    "adalimumab":    dict(isotype="IgG1 kappa", format="human",     target="TNF-alpha"),
    "cetuximab":     dict(isotype="IgG1 kappa", format="chimeric",  target="EGFR"),
    "tocilizumab":   dict(isotype="IgG1 kappa", format="humanised", target="IL-6R"),
    "ustekinumab":   dict(isotype="IgG1 kappa", format="human",     target="IL-12/IL-23 p40"),
    "pembrolizumab": dict(isotype="IgG4 kappa", format="humanised", target="PD-1"),
    "nivolumab":     dict(isotype="IgG4 kappa", format="human",     target="PD-1"),
    "denosumab":     dict(isotype="IgG2 kappa", format="human",     target="RANKL"),
    "albumin":       dict(isotype="n/a (HSA)",  format="plasma/recombinant protein", target="n/a"),
}


def match_mab(sample_name):
    """Library entry whose name occurs in the sample name (case-insensitive), else None."""
    low = str(sample_name).lower()
    for k, v in MAB_LIBRARY.items():
        if k in low:
            return k, v
    return None


def library_table(names):
    rows = []
    for n in names:
        m = match_mab(n)
        rows.append(dict(sample=n, molecule=m[0] if m else "", **(m[1] if m else dict(isotype="", format="", target=""))))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- 2. features and comparison
GRID = np.arange(1600.0, 1700.5, 1.0)


def d2_features(samples, cfg):
    """2nd-derivative spectrum on a fixed 1 cm-1 grid (1600-1700), amide I amplitude normalised.
    Baseline-insensitive; same normalisation as the main pipeline."""
    spectra, _ = fa.preprocess(samples, cfg)
    out = {}
    for n, (x, y) in spectra.items():
        xi, d2 = fa.second_derivative(x, y, cfg)
        out[n] = np.interp(GRID, xi, d2)
    return pd.DataFrame(out, index=GRID).T


def compare_to_reference(samples, ref, cfg):
    """Similarity of every sample to `ref` (a key of `samples`).

    * corr_d2      Pearson r of the 2nd-derivative spectra, 1600-1700 cm-1 (1.00 = identical shape)
    * rmsd_d2      root-mean-square difference of the normalised 2nd-derivative spectra
    * area_overlap overlap of the normalised, baseline-removed amide I areas (0-1)
    The usual reading is relative: replicates of the same lot set the noise floor, and a candidate is
    judged against that spread, not against a fixed pass mark.
    """
    F = d2_features(samples, cfg)
    r = F.loc[ref].to_numpy()
    spectra, _ = fa.preprocess(samples, cfg)

    def area_norm(n):
        x, y = spectra[n]
        m = (x >= 1600) & (x <= 1700)
        xx, yy = x[m], y[m]
        yy = yy - np.interp(xx, [xx[0], xx[-1]], [yy[0], yy[-1]])
        yy = np.interp(GRID, xx, yy)
        return yy / np.trapezoid(yy, GRID)

    ra = area_norm(ref)
    rows = []
    for n in F.index:
        v = F.loc[n].to_numpy()
        a = area_norm(n)
        rows.append(dict(sample=n, reference=ref, corr_d2=float(np.corrcoef(r, v)[0, 1]),
                         rmsd_d2=float(np.sqrt(np.mean((r - v) ** 2))),
                         area_overlap=float(np.minimum(np.clip(ra, 0, None), np.clip(a, 0, None)).sum() / np.clip(ra, 0, None).sum())))
    return pd.DataFrame(rows)


def reference_group_spread(samples, ref, cfg, meta):
    """Observed pairwise spread within the selected reference sample's metadata group.

    This is descriptive context for comparability, not a validated acceptance limit. The group
    may represent replicates, lots, or another user-defined grouping, so expose that name directly.
    """
    if meta is None or ref not in meta.index or "group" not in meta:
        group = "(no group metadata)"
        members = [ref]
    else:
        group = str(meta.loc[ref, "group"])
        members = [n for n in samples if n in meta.index and str(meta.loc[n, "group"]) == group]
        if ref not in members:
            members.append(ref)
    pairs = []
    for i, a in enumerate(members):
        if len(members) < 2:
            break
        sub = {n: samples[n] for n in members}
        d = compare_to_reference(sub, a, cfg)
        for b in members[i + 1:]:
            row = d[d.sample == b].iloc[0]
            pairs.append(dict(sample_a=a, sample_b=b, corr_d2=row.corr_d2,
                              rmsd_d2=row.rmsd_d2, area_overlap=row.area_overlap))
    pairs_df = pd.DataFrame(pairs, columns=["sample_a", "sample_b", "corr_d2", "rmsd_d2", "area_overlap"])
    metrics = ["corr_d2", "rmsd_d2", "area_overlap"]
    rows = []
    for metric in metrics:
        vals = pairs_df[metric].dropna() if len(pairs_df) else pd.Series(dtype=float)
        rows.append(dict(reference_group=group, n_samples=len(members), n_pairs=len(vals), metric=metric,
                         median=float(vals.median()) if len(vals) else np.nan,
                         min=float(vals.min()) if len(vals) else np.nan,
                         max=float(vals.max()) if len(vals) else np.nan))
    return pd.DataFrame(rows), pairs_df


def shape_indices(samples, cfg):
    """Heuristic indices from the baseline-removed amide I band (use for RELATIVE comparison only).

    * peak_cm1            position of the amide I maximum (antibodies sit near 1636-1640)
    * low_freq_frac       area 1612-1627 / area 1600-1700: grows with intermolecular beta-sheet (aggregation)
    * high_freq_frac      area 1688-1700 / area 1600-1700: antiparallel beta-sheet / aggregation shoulder
    * helix_region_frac   area 1650-1660 / area 1600-1700
    """
    spectra, _ = fa.preprocess(samples, cfg)
    rows = []
    for n, (x, y) in spectra.items():
        m = (x >= 1600) & (x <= 1700)
        xx = x[m]
        yy = y[m] - np.interp(xx, [xx[0], xx[-1]], [y[m][0], y[m][-1]])
        yy = np.clip(yy, 0, None)
        tot = np.trapezoid(yy, xx) or np.nan

        def frac(lo, hi):
            s = (xx >= lo) & (xx <= hi)
            return float(np.trapezoid(yy[s], xx[s]) / tot)

        rows.append(dict(sample=n, peak_cm1=float(xx[np.argmax(yy)]), low_freq_frac=frac(1612, 1627),
                         high_freq_frac=frac(1688, 1700), helix_region_frac=frac(1650, 1660)))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- 3. PLS model
# class -> (centre, jitter) for the synthetic generator; labels must equal cfg.assignment labels
CLASSES = {
    "beta-sheet": (1632.5, 3.5),
    "Random coil": (1645.0, 2.5),
    "alpha-helix": (1655.0, 2.5),
    "beta-turn": (1672.0, 4.0),
    "beta-sheet (antiparallel, high freq.)": (1690.0, 3.0),
}


def synth_dataset(n, cfg, seed=0):
    """n synthetic Cary-630-like spectra with known composition (area %) over the 5 structural classes."""
    rng = np.random.default_rng(seed)
    labels = list(CLASSES)
    x = np.arange(cfg.wide_min - 20, cfg.wide_max + 20, 1.928)
    spectra, Y = {}, []
    for i in range(n):
        # half generic proteins, half beta-rich (antibody-like) so that region is well covered
        conc = np.array([1.0, 1.0, 1.0, 1.0, 0.35]) if i % 2 else np.array([4.0, 0.8, 0.4, 1.0, 0.5])
        frac = rng.dirichlet(conc * 2)
        side = rng.uniform(0, 0.2)                       # excluded side-chain band, relative area
        y = np.zeros_like(x)
        for f, (lab, (c, jit)) in zip(frac, CLASSES.items()):
            fw = rng.uniform(9, 18)
            y += f * np.exp(-(x - (c + rng.normal(0, jit * 0.5))) ** 2 / (2 * (fw / fa.FWHM_PER_SIGMA) ** 2)) / fw
        y += side * np.exp(-(x - rng.uniform(1612, 1620)) ** 2 / (2 * (rng.uniform(8, 14) / fa.FWHM_PER_SIGMA) ** 2)) / 11
        y /= np.ptp(y[(x >= 1600) & (x <= 1700)])
        y += rng.uniform(0.05, 0.4) * np.exp(-(x - rng.normal(1545, 4)) ** 2 / (2 * (rng.uniform(40, 60) / fa.FWHM_PER_SIGMA) ** 2))
        y += rng.uniform(0, 0.08) * np.exp(-(x - 1740) ** 2 / (2 * (30 / fa.FWHM_PER_SIGMA) ** 2))
        y += rng.normal(0, 1) * 1e-3 * (x - 1650) + rng.normal(0, 0.02)           # linear baseline
        y += rng.normal(0, rng.uniform(2e-4, 3e-3), x.size)                        # noise
        spectra[f"s{i}"] = (x, y)
        Y.append(100 * frac)
    return spectra, pd.DataFrame(Y, columns=labels, index=list(spectra))


@dataclass
class Model:
    pls: PLSRegression
    labels: list
    n_components: int
    rmsecv: pd.Series          # per class, percentage points
    source: str
    n_train: int

    def predict(self, samples, cfg):
        F = d2_features(samples, cfg)
        p = np.clip(self.pls.predict(F.to_numpy()), 0, None)
        p = 100 * p / p.sum(1, keepdims=True)
        out = pd.DataFrame(p, index=F.index, columns=self.labels)
        out["total beta-sheet"] = out[[c for c in self.labels if c.startswith("beta-sheet")]].sum(1)
        return out


def _cv_rmse(F, Y, k, folds=5, seed=0):
    err = np.zeros_like(Y)
    for tr, te in KFold(folds, shuffle=True, random_state=seed).split(F):
        err[te] = PLSRegression(k, scale=False).fit(F[tr], Y[tr]).predict(F[te]) - Y[te]
    return np.sqrt((err ** 2).mean(0))


def train_model(cfg, reference=None, n_synth=1500, seed=0, max_components=15):
    """Fit the PLS model.

    reference: optional (samples, Y) with real spectra (dict name -> (x, y)) and a DataFrame of known % for
    the same classes (columns = CLASSES keys). Real spectra are repeated so they are not drowned by the
    synthetic set. Number of PLS components is picked by 5-fold CV on the REAL data when given, otherwise
    on the synthetic data.
    """
    samples, Y = synth_dataset(n_synth, cfg, seed)
    F = d2_features(samples, cfg).to_numpy()
    Yv = Y.to_numpy()
    source = f"{n_synth} synthetic spectra"
    cv_F, cv_Y = F, Yv
    if reference is not None:
        rs, rY = reference
        rF = d2_features(rs, cfg).to_numpy()
        rYv = rY[list(CLASSES)].reindex(list(rs)).to_numpy(float)
        rep = max(1, n_synth // (10 * len(rF)))
        F, Yv = np.vstack([F] + [rF] * rep), np.vstack([Yv] + [rYv] * rep)
        cv_F, cv_Y = rF, rYv
        source += f" + {len(rF)} real reference spectra (x{rep})"
    kmax = min(max_components, cv_F.shape[0] - 2)
    scores = {k: _cv_rmse(cv_F, cv_Y, k).mean() for k in range(2, kmax + 1)}
    k = min(scores, key=scores.get)
    pls = PLSRegression(k, scale=False).fit(F, Yv)
    rm = pd.Series(_cv_rmse(cv_F, cv_Y, k), index=list(CLASSES))
    return Model(pls, list(CLASSES), k, rm, source, len(F))


def validate_on_demo(model, cfg):
    """Check on the built-in demo spectra (known composition). Same band model as the generator, so this
    tests the plumbing, not real-world accuracy."""
    samples, truth = fa.make_demo_set()
    pred = model.predict(samples, cfg)
    rows = []
    for n in samples:
        t = fa.truth_percent(truth[n], cfg)
        for lab in model.labels:
            rows.append(dict(sample=n, structure=lab, truth=float(t.get(lab, 0.0)), pls=float(pred.loc[n, lab])))
    d = pd.DataFrame(rows)
    d["abs_err"] = (d.pls - d.truth).abs()
    return d


def compare_with_fit(analysis, model):
    """PLS prediction next to the band-fitting result, per sample and structure."""
    samples = {n: (f.x, f.y * f.scale) for n, f in analysis.fits.items()}
    pred = model.predict(samples, analysis.cfg)
    pl = analysis.percent_long()
    pl = pl[pl.kind == "structure"].set_index(["sample", "structure"]).percent
    rows = []
    for n in pred.index:
        for lab in model.labels:
            fit = float(pl.get((n, lab), 0.0))
            rows.append(dict(sample=n, structure=lab, band_fit=fit, pls=float(pred.loc[n, lab]),
                             diff=float(pred.loc[n, lab]) - fit))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- 4. combined output
_MODEL_CACHE = {}


def get_model(cfg):
    """Synthetic-trained model, cached per band-window settings (training takes a few seconds)."""
    key = (cfg.wide_min, cfg.wide_max, cfg.sg_window_cm, cfg.sg_order)
    if key not in _MODEL_CACHE:
        _MODEL_CACHE[key] = train_model(cfg, n_synth=1500)
    return _MODEL_CACHE[key]


def mab_tables(analysis, ref=None, model=None):
    """All mAb/ML tables for an Analysis, as {name: DataFrame}. `ref` defaults to the first sample."""
    cfg = analysis.cfg
    samples = {n: (f.x, f.y * f.scale) for n, f in analysis.fits.items()}
    ref = ref if ref in samples else next(iter(samples))
    spread, spread_pairs = reference_group_spread(samples, ref, cfg, analysis.meta)
    model = model or get_model(cfg)
    return dict(
        library=library_table(samples),
        similarity=compare_to_reference(samples, ref, cfg),
        reference_group_spread=spread,
        reference_group_pairs=spread_pairs,
        shape_indices=shape_indices(samples, cfg),
        pls_vs_band_fit=compare_with_fit(analysis, model),
        pls_model_info=pd.DataFrame({"structure": model.labels, "RMSECV_points": model.rmsecv.to_numpy(),
                                     "n_pls_components": model.n_components, "trained_on": model.source}),
    )


def build_report(analysis, tables, title="FTIR amide I report"):
    """One self-contained HTML file: settings, group results, mAb comparison, PLS cross-check."""
    import plotly.graph_objects as go
    gs = analysis.group_summary()
    gs = gs[gs.kind == "structure"]
    fig = go.Figure()
    for g, d in gs.groupby("group", sort=False):
        fig.add_bar(x=d.structure, y=d["mean"], error_y=dict(type="data", array=d["sd"].fillna(0)), name=str(g))
    fig.update_layout(template="plotly_white", barmode="group", yaxis_title="% of amide I", height=380, margin=dict(t=30))
    cmp_ = tables["pls_vs_band_fit"]
    f2 = go.Figure()
    f2.add_scatter(x=cmp_.band_fit, y=cmp_.pls, mode="markers", text=cmp_["sample"] + " · " + cmp_.structure, name="samples")
    f2.add_scatter(x=[0, 60], y=[0, 60], mode="lines", line=dict(dash="dash", color="grey"), name="y = x")
    f2.update_layout(template="plotly_white", xaxis_title="band fit (%)", yaxis_title="PLS (%)", height=380, margin=dict(t=30))
    t = lambda df: df.round(3).to_html(index=False, border=0, classes="t")
    css = ("body{font-family:system-ui,sans-serif;max-width:1000px;margin:2em auto;color:#222}"
           ".t{border-collapse:collapse;font-size:13px}.t td,.t th{padding:3px 8px;border-bottom:1px solid #ddd;text-align:right}"
           ".note{background:#fff8e1;padding:8px 12px;border-left:4px solid #f5a623;font-size:13px}")
    mi = tables["pls_model_info"].iloc[0]
    parts = [f"<h1>{title}</h1>", f"<p>Generated {pd.Timestamp.now():%Y-%m-%d %H:%M}. Fit mode: {analysis.cfg.fit_mode}, "
             f"band shape: {analysis.cfg.shape}.</p>",
             "<h2>Secondary structure by band fitting</h2>", fig.to_html(full_html=False, include_plotlyjs="cdn"),
             t(gs), "<h2>Products (library metadata)</h2>", t(tables["library"]),
             "<h2>Reference-based comparability (2nd derivative, 1600-1700 cm-1)</h2>", t(tables["similarity"]),
             "<p class='note'>Compare candidates with the selected reference spectrum and inspect the observed pairwise spread within its metadata group. This spread is descriptive context, not a validated acceptance limit.</p>",
             t(tables["reference_group_spread"]), t(tables["reference_group_pairs"]),
             "<h2>Shape indices</h2>", t(tables["shape_indices"]),
             "<h2>Exploratory PLS diagnostic (not validated)</h2>", f"<p class='note'>This model was trained on: {mi.trained_on}. Its "
             f"{tables['pls_model_info'].RMSECV_points.mean():.1f}-point cross-validation error is measured on synthetic data and must not be "
             "read as expected accuracy on real antibodies. The synthetic model reproduces the band assignments and is not independent evidence "
             "for secondary-structure percentages.</p>",
             f2.to_html(full_html=False, include_plotlyjs=False), t(cmp_),
             "<h2>Fit quality</h2>", t(analysis.fit_quality())]
    if analysis.warnings:
        parts += ["<h2>Notes</h2><ul>" + "".join(f"<li>{w}</li>" for w in analysis.warnings) + "</ul>"]
    return f"<!doctype html><html><head><meta charset='utf-8'><title>{title}</title><style>{css}</style></head><body>{''.join(parts)}</body></html>"
