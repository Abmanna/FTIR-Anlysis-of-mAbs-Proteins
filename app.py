"""Web UI for the FTIR amide I analysis (ftir_amide.py).

    .venv\\Scripts\\python app.py        then open http://127.0.0.1:8050

Upload spectra (CSV/TXT/XLSX, several at once), optionally a sample sheet (file, group, replicate, ...)
and a water/buffer reference, adjust settings, run, inspect the fits and download everything as a ZIP.
"""
import base64
import io
import tempfile
import uuid
import zipfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")   # PNG export runs in server threads; the default Tk backend crashes there

import dash_bootstrap_components as dbc
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from dash import Dash, Input, Output, State, ctx, dash_table, dcc, html, no_update
from plotly.subplots import make_subplots

import ftir_amide as fa
import ftir_mab as mb

TABLES = {}           # token -> mAb/PLS tables (filled when the mAb tab is opened)
RESULTS = {}          # token -> Analysis (local single-user app; kept in memory)
SPECTRA = {}          # name -> (x, y); kept on the server so the browser never ships the arrays around
WATER_KEY = "__water__"
D = fa.Settings()
COLORS = ["#4C78A8", "#F58518", "#54A24B", "#E45756", "#72B7B2", "#B279A2", "#FF9DA6", "#9D755D", "#BAB0AC"]


# --------------------------------------------------------------------------- layout helpers
def num(id_, label, value, step="any", width=6):
    return dbc.Col([dbc.Label(label, html_for=id_, className="small mb-0"),
                    dbc.Input(id=id_, type="number", value=value, step=step, size="sm")], width=width, className="mb-2")


def upload(id_, text, multiple=False):
    return dcc.Upload(id=id_, multiple=multiple, children=html.Div(text, className="small"),
                      className="border border-secondary-subtle rounded text-center p-2 mb-2",
                      style={"borderStyle": "dashed", "cursor": "pointer"})


def table(df, page_size=15):
    df = df.copy()
    for c in df.select_dtypes("number").columns:
        df[c] = df[c].round(3)
    return dash_table.DataTable(df.to_dict("records"), [{"name": str(c), "id": str(c)} for c in df.columns],
                                page_size=page_size, sort_action="native", filter_action="native",
                                style_table={"overflowX": "auto"},
                                style_cell={"fontSize": 12, "fontFamily": "system-ui", "padding": "4px"},
                                style_header={"fontWeight": "600"})


settings_panel = dbc.Accordion(start_collapsed=True, always_open=True, children=[
    dbc.AccordionItem(title="Fit model", children=dbc.Row([
        dbc.Col([dbc.Label("Fit mode", className="small mb-0"),
                 dbc.RadioItems(id="fit_mode", value=D.fit_mode, inline=True, className="small",
                                options=[{"label": "global", "value": "global"}, {"label": "individual", "value": "individual"}])], width=12, className="mb-2"),
        dbc.Col([dbc.Label("Band shape", className="small mb-0"),
                 dbc.Select(id="shape", value=D.shape, size="sm",
                            options=[{"label": "Gaussian", "value": "gaussian"}, {"label": "pseudo-Voigt", "value": "pseudovoigt"}])], width=6, className="mb-2"),
        num("baseline_order", "Baseline order", D.baseline_order, 1),
        num("center_tol", "Centre tolerance", D.center_tol),
        num("min_area_pct", "Prune below (%)", D.min_area_pct),
        num("fwhm_min", "FWHM min", D.fwhm_min),
        num("fwhm_max", "FWHM max", D.fwhm_max),
    ])),
    dbc.AccordionItem(title="Windows (cm⁻¹)", children=dbc.Row([
        num("wide_min", "Fit window from", D.wide_min), num("wide_max", "to", D.wide_max),
        num("fit_min", "Amide I from", D.fit_min), num("fit_max", "to", D.fit_max),
        dbc.Col([dbc.Label("Y values", className="small mb-0"),
                 dbc.Select(id="y_mode", value=D.y_mode, size="sm", options=[
                     {"label": "auto-detect", "value": "auto"}, {"label": "absorbance", "value": "absorbance"},
                     {"label": "%T", "value": "transmittance"}])], width=12),
    ])),
    dbc.AccordionItem(title="Component search", children=dbc.Row([
        num("sg_window_cm", "SG window (cm⁻¹)", D.sg_window_cm),
        num("prominence", "Prominence", D.prominence),
        num("max_components", "Max components", D.max_components, 1),
        num("gap_fill_cm", "Gap fill (cm⁻¹, 0=off)", D.gap_fill_cm),
        dbc.Col([dbc.Label("Manual centres (optional)", className="small mb-0"),
                 dbc.Input(id="manual_centres", placeholder="e.g. 1618, 1631, 1645, 1656, 1672, 1688", size="sm")], width=12),
    ])),
    dbc.AccordionItem(title="Uncertainty", children=dbc.Row([
        num("n_monte_carlo", "Monte-Carlo refits", 50, 1),
        dbc.Col(dbc.Checkbox(id="do_sens", label="Sensitivity analysis (48 runs, ~1–2 min)", value=False,
                             className="small mt-4"), width=6),
    ])),
])

sidebar = dbc.Card(dbc.CardBody([
    html.H6("1 · Data", className="fw-semibold"),
    upload("up_spectra", ["Drop spectra here or ", html.A("browse"), html.Br(), "(CSV / TXT / XLSX, several at once)"], True),
    upload("up_meta", ["Sample sheet (optional): ", html.A("file, group, replicate, …")]),
    upload("up_water", ["Water / buffer reference (optional)"]),
    dbc.ButtonGroup([dbc.Button("Load demo data", id="btn_demo", size="sm", outline=True, color="secondary"),
                     dbc.Button("Clear", id="btn_clear", size="sm", outline=True, color="secondary")], className="mb-2"),
    dcc.Loading(html.Div(id="file_list", className="small text-body-secondary mb-3"), type="dot"),
    html.H6("2 · Settings", className="fw-semibold"),
    settings_panel,
    dbc.Button("Run analysis", id="btn_run", color="primary", className="w-100 mt-3", disabled=True),
    dcc.Loading(html.Div(id="status", className="mt-2 small"), type="dot"),
]), className="shadow-sm")

tabs = dbc.Tabs(id="tabs", active_tab="t_fit", children=[
    dbc.Tab(label="Fits", tab_id="t_fit", children=[
        dbc.Select(id="sample", className="my-2", style={"maxWidth": 320}),
        dcc.Graph(id="g_fit", style={"height": 720}, config={"toImageButtonOptions": {"format": "svg"}})]),
    dbc.Tab(label="Results", tab_id="t_res", children=html.Div(id="res_body", className="mt-2")),
    dbc.Tab(label="2nd derivative", tab_id="t_d2", children=dcc.Graph(id="g_d2", style={"height": 420})),
    dbc.Tab(label="mAb comparability", tab_id="t_mab", children=[
        dbc.Select(id="mab_ref", className="my-2", style={"maxWidth": 320}),
        dcc.Loading(html.Div(id="mab_body"), type="dot")]),
    dbc.Tab(label="Sensitivity", tab_id="t_sens", children=html.Div(id="sens_body", className="mt-2")),
    dbc.Tab(label="Log", tab_id="t_log", children=html.Div(id="log_body", className="mt-2 small")),
])

app = Dash(__name__, external_stylesheets=[dbc.themes.FLATLY], title="FTIR amide I")
app.layout = dbc.Container(fluid=True, className="py-3", children=[
    dcc.Store(id="s_spectra", data={}), dcc.Store(id="s_meta"), dcc.Store(id="s_water"), dcc.Store(id="s_token"),
    dcc.Download(id="download"),
    dbc.Row([dbc.Col(html.H4("FTIR amide I secondary structure", className="mb-0"), width="auto"),
             dbc.Col(dbc.Button("Download results (ZIP)", id="btn_dl", color="success", size="sm", disabled=True),
                     width="auto", className="ms-auto")], className="mb-3 align-items-center"),
    dbc.Row([dbc.Col(sidebar, lg=3, className="mb-3"), dbc.Col(tabs, lg=9)]),
])


# --------------------------------------------------------------------------- data callbacks
def _decode(contents):
    return base64.b64decode(contents.split(",", 1)[1])


def _summary(x):
    return [len(x), float(x.min()), float(x.max())]


@app.callback(Output("s_spectra", "data"), Output("status", "children", allow_duplicate=True),
              Input("up_spectra", "contents"), Input("btn_demo", "n_clicks"), Input("btn_clear", "n_clicks"),
              State("up_spectra", "filename"), State("s_spectra", "data"), prevent_initial_call=True)
def add_spectra(contents, _demo, _clear, names, store):
    """Spectra stay on the server (SPECTRA); the browser only gets {name: [points, min, max]}."""
    if ctx.triggered_id == "btn_clear":
        return {}, ""
    if ctx.triggered_id == "btn_demo":
        samples, _ = fa.make_demo_set()
        SPECTRA.update(samples)
        return {n: _summary(x) for n, (x, y) in samples.items()}, ""
    store, errors = dict(store or {}), []
    for c, n in zip(contents or [], names or []):
        try:
            x, y = fa.load_spectrum(_decode(c), name=n)
            SPECTRA[Path(n).stem] = (x, y)
            store[Path(n).stem] = _summary(x)
        except Exception as e:
            errors.append(f"{n}: {e}")
    return store, dbc.Alert(html.Ul([html.Li(e) for e in errors]), color="warning", className="small p-2") if errors else ""


@app.callback(Output("s_meta", "data"), Input("up_meta", "contents"), State("up_meta", "filename"), prevent_initial_call=True)
def add_meta(contents, name):
    return fa.load_metadata(_decode(contents), name=name).reset_index().to_dict("records")


@app.callback(Output("s_water", "data"), Input("up_water", "contents"), State("up_water", "filename"), prevent_initial_call=True)
def add_water(contents, name):
    SPECTRA[WATER_KEY] = fa.load_spectrum(_decode(contents), name=name)
    return name


@app.callback(Output("file_list", "children"), Output("btn_run", "disabled"),
              Input("s_spectra", "data"), Input("s_meta", "data"), Input("s_water", "data"))
def show_files(spectra, meta, water):
    if not spectra:
        return "No spectra loaded.", True
    items = [html.Li(f"{n}  ({p} pts, {lo:.0f}–{hi:.0f} cm⁻¹)") for n, (p, lo, hi) in spectra.items()]
    extra = []
    if meta:
        extra.append(html.Div(f"Sample sheet: {len(meta)} rows"))
    if water:
        extra.append(html.Div(f"Water reference: {water}"))
    return [html.Div(f"{len(spectra)} spectra loaded", className="fw-semibold"), html.Ul(items, className="mb-1 ps-3"), *extra], False


# --------------------------------------------------------------------------- run
SETTING_IDS = ["fit_mode", "shape", "baseline_order", "center_tol", "min_area_pct", "fwhm_min", "fwhm_max",
               "wide_min", "wide_max", "fit_min", "fit_max", "y_mode", "sg_window_cm", "prominence",
               "max_components", "gap_fill_cm", "manual_centres", "n_monte_carlo"]


@app.callback(Output("s_token", "data"), Output("status", "children"), Output("sample", "options"), Output("sample", "value"),
              Output("btn_dl", "disabled"),
              Input("btn_run", "n_clicks"), State("s_spectra", "data"), State("s_meta", "data"), State("s_water", "data"),
              State("do_sens", "value"), *[State(i, "value") for i in SETTING_IDS], prevent_initial_call=True)
def run(_n, spectra, meta, water, do_sens, *values):
    if not spectra:
        return no_update, dbc.Alert("Load spectra or the demo data first.", color="warning", className="small p-2"), no_update, no_update, no_update
    s = dict(zip(SETTING_IDS, values))
    try:
        s["manual_centres"] = [float(v) for v in str(s["manual_centres"] or "").replace(";", ",").split(",") if v.strip()] or None
        s["gap_fill_cm"] = s["gap_fill_cm"] or None
        for k in ("baseline_order", "max_components", "n_monte_carlo"):
            s[k] = int(s[k] or 0)
        cfg = fa.Settings(**{k: v for k, v in s.items() if v is not None or k in ("manual_centres", "gap_fill_cm")})
        missing = [n for n in spectra if n not in SPECTRA]
        if missing:
            raise ValueError(f"server no longer has {', '.join(missing)}; press Clear and load the files again")
        samples = {n: SPECTRA[n] for n in spectra}
        meta_df = pd.DataFrame(meta).set_index("file") if meta else None
        water_xy = SPECTRA.get(WATER_KEY) if water else None
        an = fa.run_analysis(samples, cfg, meta=meta_df, water=water_xy)
        if do_sens:
            an.sensitivity = fa.run_sensitivity(samples, cfg, meta=meta_df, water=water_xy)
    except Exception as e:
        return no_update, dbc.Alert(f"Analysis failed: {e}", color="danger", className="small p-2"), no_update, no_update, no_update
    token = uuid.uuid4().hex
    RESULTS.clear()
    TABLES.clear()
    RESULTS[token] = an
    names = list(an.fits)
    msg = f"Done: {len(names)} spectra, {len(an.groups[0].centres)} components"
    if an.warnings:
        msg += f", {len(an.warnings)} notes (see Log)"
    return token, dbc.Alert(msg, color="success", className="small p-2"), [{"label": n, "value": n} for n in names], names[0], False


# --------------------------------------------------------------------------- figures
def fit_figure(an, name):
    f, cfg = an.fits[name], an.cfg
    fig = make_subplots(rows=3, cols=1, row_heights=[.32, .5, .18], vertical_spacing=.07,
                        subplot_titles=("Whole window: data, fit, baseline and auxiliary bands",
                                        "Amide I with baseline and auxiliary bands removed", "Residual"))
    fig.add_trace(go.Scatter(x=f.x, y=f.y, mode="markers", marker=dict(size=4, color="#222"), name="data"), 1, 1)
    fig.add_trace(go.Scatter(x=f.x, y=f.best, line=dict(color="#d62728", width=2), name="total fit"), 1, 1)
    fig.add_trace(go.Scatter(x=f.x, y=f.baseline, line=dict(color="grey", dash="dash"), name="baseline"), 1, 1)
    for b, cur in zip(fa._active_aux(cfg), f.aux):
        fig.add_trace(go.Scatter(x=f.x, y=cur + f.baseline, line=dict(dash="dot"), name=b["name"]), 1, 1)
    m = (f.x >= cfg.fit_min - 25) & (f.x <= cfg.fit_max + 25)
    fig.add_trace(go.Scatter(x=f.x[m], y=f.corrected[m], mode="markers", marker=dict(size=5, color="#222"),
                             name="amide I", showlegend=False), 2, 1)
    for k, (cur, row) in enumerate(zip(f.comps, f.table.itertuples())):
        c = COLORS[k % len(COLORS)]
        fig.add_trace(go.Scatter(x=f.x[m], y=cur[m], fill="tozeroy", line=dict(color=c, width=1), opacity=.6,
                                 name=f"{row.centre:.1f} · {row.assignment} · {row.area_pct:.1f} %",
                                 hovertemplate=f"{row.centre:.1f} cm⁻¹, FWHM {row.fwhm:.1f}<br>{row.assignment}<extra></extra>"), 2, 1)
    fig.add_trace(go.Scatter(x=f.x[m], y=f.comps.sum(0)[m], line=dict(color="#d62728", width=2), name="sum", showlegend=False), 2, 1)
    fig.add_trace(go.Scatter(x=f.x, y=f.y - f.best, line=dict(color="grey", width=1), showlegend=False, name="residual"), 3, 1)
    for r in (1, 3):
        fig.update_xaxes(range=[cfg.wide_max, cfg.wide_min], row=r, col=1)
    fig.update_xaxes(range=[cfg.fit_max + 25, cfg.fit_min - 25], row=2, col=1)
    fig.update_xaxes(title_text="Wavenumber (cm⁻¹)", row=3, col=1)
    fig.update_layout(template="plotly_white", margin=dict(l=50, r=10, t=60, b=40),
                      title=f"{name} · R² = {f.r2:.4f} · {cfg.fit_mode} fit", legend=dict(font=dict(size=11)))
    return fig


@app.callback(Output("g_fit", "figure"), Input("sample", "value"), State("s_token", "data"))
def show_fit(name, token):
    an = RESULTS.get(token)
    if not an or name not in an.fits:
        return go.Figure(layout=dict(template="plotly_white", annotations=[dict(text="Run an analysis to see the fits", showarrow=False)]))
    return fit_figure(an, name)


@app.callback(Output("g_d2", "figure"), Input("s_token", "data"))
def show_d2(token):
    an = RESULTS.get(token)
    fig = go.Figure(layout=dict(template="plotly_white", xaxis_title="Wavenumber (cm⁻¹)", yaxis_title="2nd derivative"))
    if not an:
        return fig
    cfg = an.cfg
    for (label, (xi, d2)), gf in zip(an.deriv.items(), an.groups):
        m = (xi >= cfg.fit_min - 30) & (xi <= cfg.fit_max + 30)
        fig.add_trace(go.Scatter(x=xi[m], y=d2[m], name=label))
        for c in gf.centres:
            fig.add_vline(x=c, line=dict(color="#d62728", dash="dash", width=1))
    fig.update_xaxes(autorange="reversed")
    return fig


@app.callback(Output("res_body", "children"), Input("s_token", "data"))
def show_results(token):
    an = RESULTS.get(token)
    if not an:
        return html.P("Run an analysis first.", className="text-body-secondary")
    gs = an.group_summary()
    fig = go.Figure()
    for k, (g, d) in enumerate(gs.groupby("group", sort=False)):
        fig.add_bar(x=d.structure, y=d["mean"], error_y=dict(type="data", array=d["sd"].fillna(0)), name=str(g),
                    marker_color=COLORS[k % len(COLORS)])
    pl = an.percent_long()
    for k, g in enumerate(pl.group.unique()):
        d = pl[pl.group == g]
        fig.add_scatter(x=d.structure, y=d.percent, mode="markers", marker=dict(color="#222", size=5), showlegend=False,
                        offsetgroup=str(g), hovertext=d["sample"])
    fig.update_layout(template="plotly_white", barmode="group", scattermode="group", yaxis_title="% of amide I", height=380,
                      title="Mean ± SD of replicates per group (dots = replicates)", margin=dict(t=50, b=40))
    cols = [c for c in ["sample", "group", "structure", "percent", "sd_mc", "ci95_lo", "ci95_hi"] if c in pl]
    return [dcc.Graph(figure=fig),
            html.H6("Groups", className="mt-3"), table(gs),
            html.H6("Per sample", className="mt-3"), table(pl[cols]),
            html.H6("Components", className="mt-3"), table(an.components_long()),
            html.H6("Fit quality", className="mt-3"), table(an.fit_quality())]


@app.callback(Output("mab_ref", "options"), Output("mab_ref", "value"), Input("s_token", "data"))
def mab_refs(token):
    an = RESULTS.get(token)
    if not an:
        return [], None
    names = list(an.fits)
    return [{"label": f"reference: {n}", "value": n} for n in names], names[0]


@app.callback(Output("mab_body", "children"), Input("mab_ref", "value"), State("s_token", "data"))
def show_mab(ref, token):
    an = RESULTS.get(token)
    if not an or not ref:
        return html.P("Run an analysis first.", className="text-body-secondary")
    t = mb.mab_tables(an, ref)
    TABLES[token] = t
    sim = t["similarity"]
    f1 = go.Figure(go.Bar(x=sim["sample"], y=sim.corr_d2, marker_color=COLORS[0]))
    f1.update_layout(template="plotly_white", height=300, yaxis_title="2nd-derivative r vs " + ref,
                     yaxis_range=[max(0, sim.corr_d2.min() - 0.05), 1.005], margin=dict(t=30))
    c = t["pls_vs_band_fit"]
    f2 = go.Figure()
    f2.add_scatter(x=c.band_fit, y=c.pls, mode="markers", text=c["sample"] + " · " + c.structure, name="samples")
    f2.add_scatter(x=[0, 60], y=[0, 60], mode="lines", line=dict(dash="dash", color="grey"), name="y = x")
    f2.update_layout(template="plotly_white", height=340, xaxis_title="band fit (%)", yaxis_title="PLS (%)", margin=dict(t=30))
    info = t["pls_model_info"]
    spread = t["reference_group_spread"]
    spread_pairs = t["reference_group_pairs"]
    group_name = str(spread.reference_group.iloc[0]) if len(spread) else "(unknown)"
    n_group = int(spread.n_samples.iloc[0]) if len(spread) else 1
    if len(spread_pairs):
        spread_view = table(spread)
        pairs_view = [html.H6("Observed reference-group pairs", className="mt-2"), table(spread_pairs)]
    else:
        spread_view = dbc.Alert(
            f"The selected reference group '{group_name}' has only {n_group} spectrum. Add replicate spectra to estimate its observed spread.",
            color="warning", className="small p-2")
        pairs_view = []
    return [html.H6("Reference-based comparability", className="mt-2"),
            html.P("Use the selected spectrum as the comparator. The table shows its relative spectral similarity to every sample; "
                   "the reference-group spread summarizes observed pairwise variation among samples assigned to the same metadata group. "
                   "It is descriptive context, not a validated pass/fail threshold.", className="small text-body-secondary"),
            html.H6("Similarity to selected reference", className="mt-2"), dcc.Graph(figure=f1), table(sim),
            html.H6(f"Observed spread within reference group: {group_name}", className="mt-3"), spread_view, *pairs_view,
            html.H6("Products (library metadata only; no spectra are bundled)", className="mt-4"), table(t["library"]),
            html.H6("Shape indices (relative use only)", className="mt-3"), table(t["shape_indices"]),
            dbc.Accordion(start_collapsed=True, children=[dbc.AccordionItem(title="Exploratory PLS diagnostic (not validated)", children=[
                dbc.Alert(f"This PLS model was trained on {info.trained_on.iloc[0]}. Its {info.RMSECV_points.mean():.1f}-point "
                          "cross-validation error is measured on synthetic data and is not an accuracy estimate for real antibodies. "
                          "The synthetic model reproduces the band assignments and does not independently validate the fitted percentages.",
                          color="warning", className="small p-2"),
                dcc.Graph(figure=f2), table(c), table(info)
            ])])]


@app.callback(Output("sens_body", "children"), Input("s_token", "data"))
def show_sens(token):
    an = RESULTS.get(token)
    if not an or not an.sensitivity:
        return html.P("Tick 'Sensitivity analysis' under Settings → Uncertainty and run again.", className="text-body-secondary")
    s = an.sensitivity
    fig = go.Figure()
    for k, n in enumerate(an.fits):
        d = s["runs"][s["runs"]["sample"] == n]
        fig.add_box(x=d.structure, y=d.percent, name=n, marker_color=COLORS[k % len(COLORS)], boxpoints=False)
    fig.update_layout(template="plotly_white", boxmode="group", height=420, yaxis_title="% across settings",
                      title=f"{s['n_runs']} setting combinations ({s['n_failed']} failed)", margin=dict(t=50))
    return [dcc.Graph(figure=fig),
            html.H6("Main effect of each setting (mean range, percentage points)", className="mt-3"), table(s["effects"]),
            html.H6("Spread per sample", className="mt-3"), table(s["summary"])]


@app.callback(Output("log_body", "children"), Input("s_token", "data"))
def show_log(token):
    an = RESULTS.get(token)
    if not an:
        return ""
    if not an.warnings:
        return dbc.Alert("No warnings.", color="success", className="p-2")
    return html.Ul([html.Li(w) for w in an.warnings])


@app.callback(Output("download", "data"), Input("btn_dl", "n_clicks"), State("s_token", "data"), prevent_initial_call=True)
def download(_n, token):
    an = RESULTS.get(token)
    if not an:
        return no_update
    with tempfile.TemporaryDirectory() as tmp:
        fa.export(an, tmp)
        tabs_ = TABLES.get(token) or mb.mab_tables(an)
        for k, df in tabs_.items():
            df.to_csv(Path(tmp) / f"mab_{k}.csv", index=False)
        (Path(tmp) / "report.html").write_text(mb.build_report(an, tabs_), encoding="utf8")
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
            for p in Path(tmp).iterdir():
                z.write(p, p.name)
    return dcc.send_bytes(buf.getvalue(), "ftir_results.zip")


if __name__ == "__main__":
    app.run(debug=False, port=8050)
