# FTIR_Cary630_amideI_SpectraFit.ipynb — cell-by-cell guide

Notebook that estimates **protein secondary structure (% α-helix, β-sheet, turn, random coil)** from an ATR-FTIR spectrum recorded on an **Agilent Cary 630**, by deconvolving the **amide I band (≈1600–1700 cm⁻¹)**.

## 1. The science in 60 seconds

- The protein backbone C=O stretch (amide I) absorbs around 1600–1700 cm⁻¹. Its exact position depends on hydrogen bonding, so it depends on secondary structure:

| Wavenumber (cm⁻¹) | Typical assignment |
|---|---|
| 1600–1625 | Side chains / aggregated strands |
| 1625–1640 | β-sheet |
| 1640–1650 | Random coil |
| 1650–1660 | α-helix |
| 1660–1685 | β-turn |
| 1685–1700 | β-sheet (antiparallel, high-frequency) |

- In a real spectrum these bands overlap into one broad hump. The notebook **unmixes** it:
  1. find hidden peaks with the **second derivative**,
  2. fit one **Gaussian** per hidden peak,
  3. **integrate each Gaussian's area**,
  4. group areas by assignment → **% of total area = % of that structure**.
- Results are **semi-quantitative**. Compare relative changes (e.g. native vs conjugated) using identical settings and replicates.

## 2. Pipeline

```
Cary 630 CSV → (water subtraction) → crop + linear baseline → 2nd-derivative peak finding
→ constrained Gaussian fit (lmfit) → % structure → Monte-Carlo SD → SpectraFit cross-check → export
```

## 3. How to run

1. Run the install/imports cell (Cell 2).
2. Edit the settings cell (Cell 4). Most important: `FILES`.
3. *Run all*.
4. With `FILES = []` the notebook uses synthetic demo data, so you can see the output before using real data.

Outputs go to `ftir_results/`:

| File | Content |
|---|---|
| `<sample>_fit.png` | Data, fit, components, residual (300 dpi) |
| `<sample>_components.csv` | Per-band centre, FWHM, area, assignment |
| `<sample>_percent.csv` | % per structure (+ Monte-Carlo SD) |
| `summary_percent.csv` | All samples side by side |
| `results.json` | Percentages and R² per sample |
| `spectrafit_crosscheck.csv` | lmfit vs SpectraFit comparison |

---

## 4. Cell-by-cell explanation

(Numbering follows the notebook's cell index: 0 = title cell.)

### Cell 0 — Title (markdown)
Describes the pipeline, how to use the notebook, and the warning that percentages are semi-quantitative.

### Cell 1 — Section header "1. Install and imports"

### Cell 2 — Install and imports (code)
- `_pip(...)` is a helper that runs `pip install -q` for the current Python interpreter (`sys.executable`), so packages land in the right environment. `check=False` means a failed install does not crash the cell.
- First `try/except`: if `lmfit, scipy, pandas, matplotlib` cannot be imported, install them.
- Second `try/except`: if `spectrafit` is missing, install `SpectraFit[jupyter]`. It is only needed for the cross-check in Section 9.
- Imports:
  - `numpy`, `pandas`: arrays and tables.
  - `matplotlib.pyplot`: plots.
  - `savgol_filter`: Savitzky–Golay smoothing/differentiation.
  - `find_peaks`: peak detection.
  - `CubicSpline`: interpolation onto a fine grid.
  - `lmfit` (`Parameters`, `Model`, `GaussianModel`, `PseudoVoigtModel`): constrained curve fitting.
  - `Path`, `json`, `warnings`: file paths, output, silencing warnings.
- `trapz = getattr(np, "trapezoid", None) or np.trapz`: NumPy 2.x renamed `trapz` to `trapezoid`. This line works with both. It is used to integrate band areas.
- `warnings.filterwarnings("ignore")` hides warning noise.
- `plt.rcParams.update(...)`: sets figure resolution to 110 dpi and removes the top and right plot borders.
- Prints `ready`.

### Cell 3 — Section header "2. Settings (edit this cell only)"

### Cell 4 — Settings (code)
Every tunable parameter lives here.

**Input**
| Variable | Meaning |
|---|---|
| `FILES` | List of CSV file names, e.g. `["native.csv","conjugate.csv"]`. `[]` = demo data. |
| `UPLOAD` | `True` in Google Colab opens a file-picker. |
| `Y_MODE` | `"absorbance"` or `"transmittance"`. %T is converted to absorbance. |
| `WATER_REF` | Optional file with the buffer/water spectrum. It is scaled and subtracted to remove water. |

**Region and baseline**
| Variable | Meaning |
|---|---|
| `X_MIN, X_MAX` = 1580, 1720 | Crop window used for baseline and fit. |
| `FIT_MIN, FIT_MAX` = 1600, 1700 | The amide I window: only bands centred here are searched and counted in the percentages. |
| `BASE_EDGE` = 6.0 | Width (cm⁻¹) at each end of the window averaged to anchor the linear baseline. |

**Peak finding (second derivative)**
| Variable | Meaning |
|---|---|
| `SG_WINDOW_CM` = 11 | Savitzky–Golay smoothing window in cm⁻¹. Bigger = smoother, but may merge peaks. |
| `SG_ORDER` = 4 | Polynomial order of the SG filter. |
| `PROMINENCE` = 0.04 | A 2nd-derivative minimum must be at least 4 % of the strongest one to count. Lower = more bands. |
| `MAX_COMPONENTS` = 8 | Upper limit of fitted bands. |
| `MANUAL_CENTRES` | Optional fixed list of band centres. Recommended once you know your protein, and use the same list for every sample being compared. |
| `MIN_SEPARATION` = 5 | Minimum distance between two detected bands (cm⁻¹). |

**Fit constraints**
| Variable | Meaning |
|---|---|
| `SHAPE` | `"gaussian"` (recommended) or `"pseudovoigt"`. |
| `CENTER_TOL` = 4 | Each band centre may move at most ±4 cm⁻¹ from its 2nd-derivative position. |
| `FWHM_MIN, FWHM_MAX` = 7, 26 | Allowed band width (full width at half maximum, cm⁻¹). Keeps bands physically sensible. |
| `N_MONTE_CARLO` = 150 | Number of noise-resampled refits for uncertainty (0 = skip). |
| `SEED` = 0 | Random seed for reproducibility. |

**Assignment**
- `ASSIGNMENT`: list of `(low, high, label)`. A band belongs to the label whose range contains its centre (upper bound exclusive; the last is 1700.01 so 1700 is included). Edit it to match the literature you cite.
- `EXCLUDE_FROM_PERCENT`: labels left out of the percentage calculation. Default excludes side chains/aggregated strands (they are not backbone secondary structure). `[]` includes everything.
- `OUTDIR`: output folder `ftir_results`, created if missing.

### Cell 5 — Section header "3. Loader and demo data"

### Cell 6 — Loader and demo data (code)
- **`load_spectrum(path)`**
  - Reads the file with `sep=None, engine="python"`, so the delimiter (comma, tab, semicolon) is auto-detected. `header=None` and `dtype=str` read everything as text.
  - Replaces decimal commas with dots, then converts to numbers. Non-numeric cells (header lines) become NaN.
  - Drops empty columns and any rows with NaN. This removes header lines automatically.
  - Requires ≥ 2 numeric columns, else raises an error.
  - Takes column 1 as wavenumber `x` and column 2 as signal `y`. Checks that `x` is within 100–10000 (looks like cm⁻¹).
  - Sorts by `x` and returns `(x, y)`.
- **`to_absorbance(y, mode)`**: for transmittance, clips to ≥ 1e-6 (avoids log of 0) and applies A = 2 − log₁₀(%T). Otherwise returns `y` unchanged.
- **`make_demo(seed)`**: creates a synthetic spectrum.
  - x from 650–4000 cm⁻¹ in steps of 1.928 (like the Cary 630).
  - Six Gaussians at 1618, 1631, 1645, 1656, 1672, 1688 cm⁻¹ with set widths and heights.
  - Adds a broad amide II-like bump (1550), a small ester-like bump (1740), and a sloping baseline.
  - Adds random noise.
  - Computes the **true area %** of each component (width × height, normalised) and returns it, so you can check the fit against the truth.
- **Main block:** if `UPLOAD`, uses Colab's file upload. Loads each file in `FILES` into the `samples` dict (key = file name without extension). If nothing was loaded, uses the demo as `"DEMO"` and prints the true composition. Finally prints each sample's point count and range.

### Cell 7 — Section header "4. Pre-processing"

### Cell 8 — Pre-processing (code)
- **`subtract_water(x, y, wx, wy, lo=1900, hi=2300)`**
  - Water has a combination band near 2125 cm⁻¹ where protein does not absorb.
  - Interpolates the water spectrum onto the sample's x-axis.
  - Does a least-squares fit of `sample ≈ k × water + offset` in 1900–2300 cm⁻¹.
  - Subtracts `k × water` from the sample and returns the corrected spectrum and `k`.
- **`preprocess(x, y)`**
  - Crops to `X_MIN`–`X_MAX`.
  - Takes the points within `BASE_EDGE` of each end of the window.
  - Fits a straight line through those end points (`np.polyfit`, degree 1) and subtracts it. The result is a baseline-corrected spectrum.
- **Main block:** if `WATER_REF` is set, loads it and converts it to absorbance. For each sample: convert to absorbance, optionally subtract water (prints `k`), then crop + baseline. Results are stored in `proc[name] = (x, y_baseline_corrected)`.
- **Plot:** overlays all processed spectra with x-axis reversed (IR convention) and shades the fit window grey.

### Cell 9 — Section header "5. Second derivative and component guesses"
Explains the idea: minima of the 2nd derivative mark hidden bands. They provide the starting centres and the number of components, so you do not choose it by hand.

### Cell 10 — Second derivative and component guesses (code)
- **`second_derivative(xc, yb)`**
  - Interpolates the spectrum with a cubic spline onto a fine 0.5 cm⁻¹ grid (the instrument resolution is coarser, about 2 cm⁻¹).
  - Converts the SG window from cm⁻¹ to points (`SG_WINDOW_CM/0.5`) and forces it odd with `| 1` (the filter needs an odd window).
  - Applies `savgol_filter(..., deriv=2)`, which smooths and differentiates in a single step.
  - Returns the grid and the second derivative.
- **`find_components(xc, yb)`**
  - If `MANUAL_CENTRES` is set, returns them (sorted).
  - Otherwise restricts to `FIT_MIN`–`FIT_MAX` and **negates** the derivative (absorption peaks are minima of the 2nd derivative, so −d² gives peaks).
  - Runs `find_peaks` with a minimum prominence (`PROMINENCE × max`) and a minimum distance (`MIN_SEPARATION` converted to points).
  - Keeps the `MAX_COMPONENTS` most prominent peaks and returns their positions, sorted.
- **Main block:** for each sample, finds centres, stores them in `centres`, and plots the 2nd derivative with red dashed lines at the detected centres. The title lists the centres. Prints a **warning** if fewer than 3 components were found (lower `PROMINENCE` or check smoothing/noise).

### Cell 11 — Section header "6. Constrained fit"

### Cell 12 — Constrained fit (code)
- **`assign(c)`**: returns the label from `ASSIGNMENT` whose range contains centre `c`, else `"Unassigned"`.
- **`build_params(xc, yb, cents)`**: builds lmfit `Parameters`, one set per band, with prefix `c0_`, `c1_`, …
  - `center`: starts at the 2nd-derivative position, restricted to ±`CENTER_TOL`.
  - `sigma`: starts at FWHM = 12 cm⁻¹ (σ = FWHM/2.3548), bounded by `FWHM_MIN`/`FWHM_MAX` converted to σ.
  - `amplitude` (= band **area** in lmfit's Gaussian): starts at (height at that centre, at least 5 % of the maximum) × 12 × 1.0645 (area of a Gaussian = height × FWHM × 1.0645). Bounded between 0 and a large limit, so **no negative bands**.
  - For pseudo-Voigt only: `fraction` (Gaussian/Lorentzian mix) fixed at 0.3.
- **`build_model(n)`**: sums `n` Gaussian (or pseudo-Voigt) models with distinct prefixes into one composite model.
- **`component_table(result, cents, xc)`**: for each band, evaluates its curve on the x grid. Records centre, FWHM (= 2.3548 σ) and **area** (trapezoid integral). Adds the assignment column. Returns the table and the stacked curves.
- **`percentages(t)`**
  - Keeps bands whose centre is within `FIT_MIN`–`FIT_MAX` and whose assignment is not excluded.
  - Sums areas per assignment label.
  - Divides by the total and multiplies by 100 → **% secondary structure**.
- **Main loop:** for each sample, builds the model and parameters and runs `mod.fit(..., method="least_squares")` (a bounded solver). Stores the result, table, curves and percentages in `fits[name]`. Prints **R²**, reduced χ², and the number of components.

### Cell 13 — Section header "7. Uncertainty (Monte-Carlo noise resampling)"

### Cell 14 — Monte-Carlo (code)
- **`monte_carlo(n, N)`**
  - Returns `None` if `N ≤ 0`.
  - Takes the fit's residual standard deviation `sd` as the noise level.
  - Repeats `N` times:
    1. creates a synthetic spectrum = best fit + Gaussian noise of SD `sd`,
    2. refits it starting from the best-fit parameters,
    3. recomputes the percentages.
  - Failed refits are skipped (`try/except`).
  - Returns a table of percentages (one row per trial; missing structures filled with 0).
- **Main loop:** stores the result in `fits[n]["mc"]` and prints how many refits succeeded.
- **Meaning:** the SD reflects only **fit/noise uncertainty**. It does not include sample preparation or ATR pressing variability, so you still need replicate measurements.

### Cell 15 — Section header "8. Results: plots and percentage table"

### Cell 16 — Results (code)
For each sample:
- **Figure** (two panels sharing the x-axis, 4:1 height ratio):
  - top: data (black dots), total fit (red), each component as a shaded area labelled with its centre;
  - bottom: residual (data − fit). A flat random residual means a good fit.
  - Saved to `<name>_fit.png` at 300 dpi.
- Saves/displays the **component table** (`<name>_components.csv`).
- Builds the **percentage table**, adds `SD_MC` from the Monte-Carlo results, rounds, displays and saves it (`<name>_percent.csv`).
- Adds rows to `summary_rows`.

After the loop:
- `summary` combined table, pivoted to a **wide table** (rows = structure, columns = sample), saved as `summary_percent.csv`.
- Writes `results.json` with percentages and R² per sample.

### Cell 17 — Section header "9. Cross-check with SpectraFit"
Fits the same data with the independent SpectraFit package. If the percentages agree within a few %, the result is not an artefact of one fitting implementation.

### Cell 18 — SpectraFit cross-check (code)
- Imports `SpectraFitNotebook`.
- For each sample:
  - builds a DataFrame (`Wavenumber`, `Absorbance`);
  - builds a SpectraFit model: a list of Gaussians with the **same starting centres, same centre tolerance, same FWHM limits and the same amplitude bounds** (amplitude = area, as in lmfit);
  - runs `solver_model(...)` without plots or metrics;
  - gets the fitted component curves (`return_df_fit`, columns starting with `gaussian_`);
  - for each curve, takes the centre as the x of its maximum and the area as the trapezoid integral;
  - applies the same `assign` and `percentages` functions as Section 8, so the numbers are directly comparable.
- Builds a side-by-side table (`lmfit_%` vs `SpectraFit_%`), displays it and saves `spectrafit_crosscheck.csv`.

### Cell 19 — Reporting checklist and caveats (markdown)
- **Replicates:** at least 3 independent measurements; report mean ± SD.
- **ATR pressure/contact** must be the same between samples (percentages are area ratios, so overall intensity cancels).
- **Water:** clean H₂O subtraction (or D₂O / dried film) matters more than fit settings. Check for a flat region near 1850–2000 cm⁻¹.
- **Side-chain bands** (~1600–1620) are excluded by default.
- **Non-uniqueness:** several fits can look equally good. Keep settings fixed across samples and validate against CD or a reference protein.
- Change `ASSIGNMENT` to the band map you cite.

---

## 5. Common problems

| Symptom | Fix |
|---|---|
| "need two numeric columns" | File is not a 2-column wavenumber/signal CSV. |
| "does not look like wavenumber" | Columns swapped, or wrong units. |
| Warning "only N components found" | Lower `PROMINENCE`, reduce `SG_WINDOW_CM`, or set `MANUAL_CENTRES`. |
| Bands piled at a limit (e.g. FWHM = 7 or 26) | Constraints too tight, or too many/few bands. |
| Very different results between samples | Different auto-detected centres. Use the same `MANUAL_CENTRES` for all. |
| Water remains near 1640 | Provide `WATER_REF`, or measure as a dried film/in D₂O. |
| lmfit and SpectraFit disagree a lot | Fit is poorly determined. Revisit the component count and constraints. |
