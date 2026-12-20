# FTIR amide I secondary-structure analysis (Agilent Cary 630)

| File | What it is |
|---|---|
| `ftir_amide.py` | Analysis engine + command line. Everything below calls it. |
| `app.py` | Web app: upload, settings, interactive plots, ZIP download. |
| `FTIR_amideI_advanced.ipynb` | Step-by-step notebook with explanations and a reporting checklist. |
| `FTIR_Cary630_amideI_SpectraFit.ipynb` | Original notebook (unchanged). |
| `settings.yaml` | All settings with defaults: copy, edit, pass with `--config`. |
| `samples_template.csv` | Sample sheet: `file` column + group, replicate and any other metadata. |

## Run

```powershell
# web app -> http://127.0.0.1:8050
.venv\Scripts\python app.py

# batch: every CSV in a folder, with sample sheet, settings and sensitivity analysis
.venv\Scripts\python ftir_amide.py data\*.csv --meta samples.csv --config settings.yaml --sensitivity --out results

# demo (synthetic native vs conjugate replicates with known composition)
.venv\Scripts\python ftir_amide.py --demo
```

## Method

1. **Wide-window fit (1480–1800 cm⁻¹).** The polynomial baseline, amide II and the ester C=O band are fitted together with the amide I components, so their tails cannot bend the amide I baseline.
2. **Components** are seeded from minima of the 2nd derivative. Bands that collapse (area < `min_area_pct` or width pinned at `fwhm_min`) are removed and the fit is repeated. Where neighbouring centres are more than `gap_fill_cm` apart, one extra band is tried and kept only if BIC improves by more than `bic_threshold`.
3. **Global fit** (`fit_mode: global`): band centres and widths are shared by all spectra. Only the amplitudes, baseline and auxiliary bands vary per spectrum.
4. **Uncertainty:** Monte-Carlo refits with block-bootstrapped residuals and randomised starting points (SD and 95 % interval). Bands whose areas are strongly anti-correlated are flagged, and combined values (e.g. *helix + coil*) are reported.
5. **Sensitivity:** the whole pipeline is re-run over a grid of settings (baseline order, window, SG window, centre tolerance, band shape). The output gives the spread per result and the main effect of each setting.
6. **Output:** `results.xlsx` (one sheet per table + settings + warnings), CSVs, `results.json` (with package versions) and PNG plots.

On the built-in demo, the global fit recovers the true composition within 0.6 percentage points for every structure (mean error 0.24). Fitting each spectrum separately gives a mean error of 2.1 points, with one replicate off by 18.

## mAb comparability (`ftir_mab.py`, "mAb comparability" tab)

- **Library:** isotype/target metadata for trastuzumab, omalizumab, bevacizumab, rituximab, infliximab, adalimumab, cetuximab, tocilizumab, ustekinumab, pembrolizumab, nivolumab, denosumab and albumin. Samples are matched by name (e.g. `trastuzumab_lot3.csv`). No spectra are bundled.
- **Reference comparison:** 2nd-derivative correlation, RMSD and area overlap of every sample against a chosen reference spectrum. The app also reports observed pairwise spread among samples with the same metadata `group`; this is descriptive context, not a validated acceptance limit. Add replicate spectra to characterize normal preparation and measurement variation.
- **Shape indices:** relative peak position and low/high-frequency area fractions for screening trends only.
- **Exploratory PLS:** the default model is trained on synthetic spectra. Its synthetic cross-validation error is not an accuracy estimate for real antibodies and does not independently validate the fitted percentages. For research validation, train with real reference proteins and known structure: `ftir_mab.train_model(cfg, reference=(samples, known_percent_df))`; evaluate by holding out whole proteins or antibodies, not repeat scans.
- **Intended use:** the mAb tab supports reference-based spectral comparison. It does not establish product acceptance criteria or validated absolute secondary-structure content.
- **Report:** the ZIP download now also contains `report.html` and `mab_*.csv`.
