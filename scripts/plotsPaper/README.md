# Plots for paper

Standalone plotting scripts for EDC Gamma analysis, EDC vs V_G, and moire band structure. Most require only numpy + matplotlib; `plot_edc_vs_Vk.py` reads the K sweep HDF5 and requires the project `.venv`.

Run plotting commands from `scripts/plotsPaper/` unless noted. Figures go to
`figures/`; exported plot data goes to `data/`.

The folder `scripts/plotsPaper/fig2_plot/` contains the data used for Fig. 2,
generated from `Data/plot_bilayer_moire/`. Its `phi175/` and `phi180/` folders
contain the pow=1 intensity files from the `n_shells=2` runs and `bands_KpGK.txt` and `bands_KpMK.txt` exports from a separate `n_shells=0` run with matching phase
and interlayer parameters. The band file contains k plus bands 27 through 20.

## Dataset reference

| ID | Sample | Twist | Best Vg | Best phiG | w1p | w1d | L2 |
|----|--------|:-----:|:-------:|:---------:|------|------|----:|
| 4Dsm8a | S11 | 2.8° | 10.5 meV | 176° | -1.220 | +0.460 | 0.12 meV |
| 4Dsm8b | S11_m25 | 2.5° | 12.5 meV | 176° | -1.190 | +0.445 | 0.68 meV |
| 4Dsm8c | S11_p31 | 3.1° | 8.5 meV | 176° | -1.185 | +0.445 | 0.67 meV |
| S3_2a | S3 | 1.8° | 11.5 meV | 175° | -1.200 | +0.455 | — |

Fixed interlayer: w2p = -0.1694 eV, w2d = +0.0215 eV (from Step 2).

S11 experimental EDC positions: -1.1599, -1.2531, -1.8200 eV.
S3 experimental EDC positions: -0.69484, -0.77307, -1.35 eV.

Filters applied: L1 < 26 meV, L2 < 10 meV, a2/a1 >= 0.

## Exporting data (requires tmdmoire + `.venv`)

The data `.npz` files in `data/` are produced by the `scripts/export_*.py` scripts. Each script now accepts `--sample`, `--w1p/--w1d/--w2p/--w2d`, `--phiG`, and `--Vg` CLI arguments. Defaults are the S11 values, so existing usage is unchanged.

```bash
# ── In the repo root ──────────────────────────────────────────────────────────

source .venv/bin/activate

# Step 1: Export EDC Gamma data (reads Data/edc_gamma_{id}/combined.h5)
python scripts/export_edc_gamma_data.py --id S3_2a --sample S3 --vg 0.0115 --phig 175

# Step 2: Export bands and Gamma EDC profiles at phiG = 180 degrees
python scripts/export_moire_bands.py --sample S11 --Vg 10.5 --phiG 180
python scripts/export_moire_bands.py --sample S3 --Vg 11.5 --Vg-high 23 --phiG 180 \
    --w1p -1.2 --w1d 0.455 --w2p -0.1694 --w2d 0.0215

# Same S11 interlayer couplings, recalculated at phiG = 180 degrees
python scripts/export_moire_bands.py --sample S11 --Vg 10.5 --phiG 180 \
    --w1p -1.220 --w1d 0.460 --w2p -0.1694 --w2d 0.0215
```

Each `export_moire_bands.py` run saves **three matched band datasets and three
Gamma-point EDC intensity profiles** in one `.npz`: at V_G = 0, the `--Vg`
value, and `--Vg-high` (21 meV by default). For each potential, the band eigenvalues/weights
and EDC profile come from the same Hamiltonian parameters and phase; the EDC
uses the Gamma-only setup (V_K = 0). The EDC data includes the broadened
intensity, four-Lorentzian fit, and fitted peak centers. The plot command
produces three band panels and three matching EDC panels. Phase-specific
filenames keep results for different phi_G values separate.

The three potential-indexed sets are stored as:

| V_G | Band data | EDC profile and fit |
|---:|---|---|
| 0 meV | `evals_0`, `weights_0` | `energy_list_0`, `weight_list_0`, `fit_4L_curve_0`, `fit_4L_centers_0` |
| 10.5 meV | `evals_1`, `weights_1` | `energy_list_1`, `weight_list_1`, `fit_4L_curve_1`, `fit_4L_centers_1` |
| 21 meV by default, or `--Vg-high` | `evals_2`, `weights_2` | `energy_list_2`, `weight_list_2`, `fit_4L_curve_2`, `fit_4L_centers_2` |

```bash
# Step 3: Export EDC vs V_G
python scripts/export_edc_vs_V.py --sample S11 --phiG 180 \
    --w1p -1.220 --w1d 0.460 --w2p -0.1694 --w2d 0.0215

# S11 twist-angle endpoints for the error bars (2.8° ± 0.2°)
python scripts/export_edc_vs_V.py --sample S11_m26 --phiG 180 \
    --w1p -1.220 --w1d 0.460 --w2p -0.1694 --w2d 0.0215
python scripts/export_edc_vs_V.py --sample S11_p30 --phiG 180 \
    --w1p -1.220 --w1d 0.460 --w2p -0.1694 --w2d 0.0215

# S3 twist-angle endpoints for the error bars (1.8° ± 0.3°)
python scripts/export_edc_vs_V.py --sample S3_m15 --phiG 180 \
    --w1p -1.200 --w1d 0.455 --w2p -0.1694 --w2d 0.0215
python scripts/export_edc_vs_V.py --sample S3_p21 --phiG 180 \
    --w1p -1.200 --w1d 0.455 --w2p -0.1694 --w2d 0.0215

python scripts/export_edc_vs_V.py --sample S3 --w1p -1.2 --w1d 0.455 --phiG 175

# S3 EDC-vs-V_G at phiG = 180 degrees
python scripts/export_edc_vs_V.py --sample S3 --phiG 180 \
    --w1p -1.200 --w1d 0.455 --w2p -0.1694 --w2d 0.0215
```

This is a separate observable: `export_edc_vs_V.py` sweeps V_G from 1 to 20 meV
and exports one TVB-to-side-band distance per V_G, rather than the three full
EDC intensity profiles saved by `export_moire_bands.py`.
For S11 and S3, the plotter auto-loads the matching twist endpoint exports
(`S11_m26`/`S11_p30` or `S3_m16`/`S3_p20`) and draws an asymmetric error bar
at each V_G spanning the endpoint values around the central curve. Endpoint
exports must use the same V_G grid, couplings, and phase as the central export.

## EDC peak separation vs V_K

`plot_edc_vs_Vk.py` reads the central and twist-endpoint K sweep HDF5 files,
selects a fixed phiK slice and Vk range, computes the fitted TVB-to-moire peak
separation for each Vk, saves the selected data to `data/`, and plots it
against Vk with the ARPES separation and ±0.2° twist uncertainty. It plots the
fitted peak separation, not the full EDC intensity map:

```bash
# From the repository root, after combining the K sweep
.venv/bin/python scripts/plotsPaper/plot_edc_vs_Vk.py \
    --id S11_k_2 --sample S11 --phi-k 120 --vk-min 1 --vk-max 20
```

By default, the NPZ and PNG are saved under `scripts/plotsPaper/data/` and
`scripts/plotsPaper/figures/`, respectively.

```bash
# Step 4: Export LDOS
python scripts/export_ldos.py --sample S11 --Vg 0.0105 --phiG 175 \
    --w1p -1.22 --w1d 0.46 --w2p -0.1694 --w2d 0.0215
python scripts/export_ldos.py --sample S3 --Vg 0.0115 --phiG 175 --w1p -1.2 --w1d 0.455 \
    --e-min -0.85 --e-max -0.55

# S11 K-centered LDOS; use the same Gamma/interlayer settings as the reference
# The K-point TVB is at about -0.894 eV; the upper bound leaves room for broadening.
for phik in 106 120 -120; do
  python scripts/export_ldos.py --sample S11 --center K --Vg 0.0105 --phiG 175 \
      --Vk 0.0077 --phiK "$phik" --w1p -1.22 --w1d 0.46 \
      --w2p -0.1694 --w2d 0.0215 --e-min -1.17 --e-max -0.80
done

# Step 5: Export bilayer bands (n_shells=0, no moire)
python scripts/export_bilayer_bands.py --sample S3
```

## Quick start — plotting

```bash
# S11 — 4Dsm8a (S11, 2.8 deg)
python plot_distance_heatmaps.py  data/edc_gamma_4Dsm8a_Vg_10.5meV_phiG_176deg.npz
python plot_distance_w_heatmap.py data/edc_gamma_4Dsm8a_Vg_10.5meV_phiG_176deg.npz
python plot_edc_profile.py        data/edc_gamma_4Dsm8a_Vg_10.5meV_phiG_176deg.npz

# S11 — 4Dsm8b (S11_m25, 2.5 deg)
python plot_distance_heatmaps.py  data/edc_gamma_4Dsm8b_Vg_12.5meV_phiG_176deg.npz
python plot_distance_w_heatmap.py data/edc_gamma_4Dsm8b_Vg_12.5meV_phiG_176deg.npz
python plot_edc_profile.py        data/edc_gamma_4Dsm8b_Vg_12.5meV_phiG_176deg.npz

# S11 — 4Dsm8c (S11_p31, 3.1 deg)
python plot_distance_heatmaps.py  data/edc_gamma_4Dsm8c_Vg_8.5meV_phiG_176deg.npz
python plot_distance_w_heatmap.py data/edc_gamma_4Dsm8c_Vg_8.5meV_phiG_176deg.npz
python plot_edc_profile.py        data/edc_gamma_4Dsm8c_Vg_8.5meV_phiG_176deg.npz

# S3 — S3_2a (S3, 1.8 deg)
python plot_distance_heatmaps.py  data/edc_gamma_S3_2a_S3_Vg_11.5meV_phiG_175deg.npz
python plot_distance_w_heatmap.py data/edc_gamma_S3_2a_S3_Vg_11.5meV_phiG_175deg.npz
python plot_edc_profile.py        data/edc_gamma_S3_2a_S3_Vg_11.5meV_phiG_175deg.npz

# EDC vs V and moire bands (moire plot command also saves all exported Gamma EDC profiles)
python plot_edc_vs_V.py data/edc_vs_V_S11_n20_Vg1-20_phiG180.npz # S11 with 2.6°–3.0° twist error bars
python plot_edc_vs_V.py data/edc_vs_V_S3_n20_Vg1-20.npz    # S3
python plot_edc_vs_V.py data/edc_vs_V_S3_n20_Vg1-20_phiG180.npz # S3 with 1.6°–2.0° twist error bars
# Outputs edc_vs_V_S11_phiG180.png
python plot_moire_bands.py data/moire_bands_S11_k301_n2_Vg0_10.5_21_phiG180.npz # S11: phiG=180
python plot_moire_bands.py data/moire_bands_S3_k301_n2_Vg0_11.5_23_phiG180.npz # S3: phiG=180
# Outputs the matching bands and Gamma EDC profile figures for each sample

# LDOS
python plot_ldos.py data/ldos_export.npz --output ldos_S11_n2_k10_10.5meV_175deg.png
python plot_ldos.py data/ldos_S3_n2_k10_11.5meV_175deg.npz \
    --output ldos_S3_n2_k10_11.5meV_175deg.png
python plot_ldos.py data/ldos_S11_n2_k10_K_10.5meV_175deg_7.7meV_106deg.npz \
    --e-min -1.17 --e-max -0.80 --output ldos_S11_K_Vk7.7meV_phiK106deg_E-1.17_-0.80.png
python plot_ldos.py data/ldos_S11_n2_k10_K_10.5meV_175deg_7.7meV_120deg.npz \
    --e-min -1.17 --e-max -0.80 --output ldos_S11_K_Vk7.7meV_phiK120deg_E-1.17_-0.80.png
python plot_ldos.py data/ldos_S11_n2_k10_K_10.5meV_175deg_7.7meV_-120deg.npz \
    --e-min -1.17 --e-max -0.80 --output ldos_S11_K_Vk7.7meV_phiK-120deg_E-1.17_-0.80.png
```

The plotter can crop broader LDOS exports to -1.17–-0.80 eV.
`phiK=-120°` is equivalent to `240°` modulo 360° for this Hamiltonian.

`--center K` shifts the full mini-Brillouin-zone k-grid to the WSe2 monolayer
K point; it does not select only the exact K momentum. Use `--k-pts 1` for a
single-K-point spectral density.

## Distance metrics in heatmaps

Each grid point in the EDC sweep produces a 3-Lorentzian fit with peak centers c1, c2, c3 (in eV). The heatmaps show, for each (Vg, phiG) cell, the minimum distance (over w1p, w1d) among points passing the cutoffs.

**L1 distance** — absolute position error of fitted peaks vs experiment:

```
dist = |c1 - E1_exp| + |c2 - E2_exp| + |c3 - E3_exp|
```

Example for 4Dsm8a at Vg=10.5 meV, phiG=176°:
```
|c1 - (-1.1599)| + |c2 - (-1.2531)| + |c3 - (-1.8200)|
= |-1.1594 + 1.1599| + |-1.2527 + 1.2531| + |-1.8195 + 1.8200|
= 0.0005 + 0.0004 + 0.0005 = 1.35 meV
```

S3 example (Vg=11.5 meV, phiG=175°):
```
|c1 - (-0.69484)| + |c2 - (-0.77307)| + |c3 - (-1.35)|
= |-0.6903 + 0.69484| + |-0.7678 + 0.77307| + |-1.3453 + 1.35|
= 0.0045 + 0.0053 + 0.0047 = 14.5 meV
```

**L2 distance** — error in peak separations (insensitive to global energy shifts):

```
dist_sep = ||c1 - c2| - |E1_exp - E2_exp|| + ||c1 - c3| - |E1_exp - E3_exp||
```

4Dsm8a example:
```
|0.0933 - 0.0932| + |0.6601 - 0.6601|
= 0.0001 + 0.0000 = 0.12 meV
```

Experimental separations:
- S11: |E1 - E2| = 93.2 meV, |E1 - E3| = 660.1 meV
- S3:  |E1 - E2| = 78.23 meV, |E1 - E3| = 655.16 meV

## Plots

### Distance heatmaps over Vg/phiG

```bash
python plot_distance_heatmaps.py <data.npz> [--output-dir ./figures]
# -> figures/distance_heatmap_{run_id}.png
```

1x2 panels: L1 and L2 distance over (Vg, phiG). Vg range 0-20 meV with dashed lines every 2 meV, vertical refs at 60/180/300 deg. Red star at global best.

### Distance heatmap over w1p/w1d

```bash
python plot_distance_w_heatmap.py <data.npz> [--output-dir ./figures]
# -> figures/distance_w_heatmap_{run_id}.png
```

1x2 panels: L1 and L2 distance over (w1p, w1d). Red star at global best.

### Combined 155–205 degree Gamma heatmaps

The twist-angle supplemental plot uses these combined runs with L1 < 10 meV,
L2 < 10 meV, and `a2/a1 >= 0`. Export the S3 heatmap data in the same `.npz`
format as the S11 exports:

```bash
python scripts/export_edc_gamma_data.py --id S3_2a_155_205 --sample S3 \
    --l1-cutoff 0.010 --cutoff 0.010 --ratio-cutoff 0 \
    --output scripts/plotsPaper/data/edc_gamma_S3_2a_155_205_L1_10meV.npz
python plot_distance_heatmaps.py data/edc_gamma_4Dsm8a_155_205_L1_10meV.npz
python plot_distance_w_heatmap.py data/edc_gamma_4Dsm8a_155_205_L1_10meV.npz
python plot_distance_heatmaps.py data/edc_gamma_S3_2a_155_205_L1_10meV.npz
python plot_distance_w_heatmap.py data/edc_gamma_S3_2a_155_205_L1_10meV.npz
```

### EDC intensity profile

```bash
python plot_edc_profile.py <data.npz> [--output-dir ./figures]
# -> figures/edc_profile_4L_{run_id}.png
```

EDC intensity curve + 4-Lorentzian total fit + experimental ARPES reference lines. Requires `.npz` with EDC profile data.
The moire-band export includes a profile at V_G = 21 meV; `plot_moire_bands.py` saves this companion EDC figure automatically.

### EDC TVB-side band distance vs V_G

```bash
python plot_edc_vs_V.py <data.npz> [--output-dir ./figures]
# -> figures/edc_vs_V.png
```

TVB-side band distance (meV) vs V_G (meV). Black markers + red dashed line at ARPES distance.

### Moire bands around Gamma

```bash
python plot_moire_bands.py <data.npz> [--output-dir ./figures]
# -> figures/moire_bands_gamma.png
# -> figures/edc_profile_4L_<run_id>.png when the data includes an EDC profile
```

Three panels: TVB bands along k in [-0.4, 0.4] A^-1 for V_G = 0, 10.5, and 21 meV. Thin gray lines + weight-proportional blue circles. Y-axis auto-scales from the data (works for both S11 and S3).
When the input `.npz` includes the 21 meV profile, the same command also writes `edc_profile_4L_<run_id>.png`.

### Twist-angle uncertainty figure

`plot_moire_geometry.py` builds `figures/SM_twist_angle.pdf` from the combined
155–205° Gamma runs for S11 (2.6°, 2.8°, 3.0°) and S3 (1.5°, 1.8°, 2.1°).
In this figure, the right-axis angle is labeled \(\eta\) and uses the convention
\(\eta_{\mathrm{figure}}=60^\circ-\eta_{\mathrm{original}}\), where
\(\eta_{\mathrm{original}}\) is the value from the geometry formula (the
convention used in the other manuscript). The curve, sample markers, and
horizontal guides all use this transformed value; the plotted symbol remains
\(\eta\).
Export S11 heatmaps with an L1 cutoff of 10 meV and S3 heatmaps with an L1
cutoff of 20 meV. Both rows use an L2 cutoff of 10 meV and the plotted quantity
is the minimum L2 separation distance. From the repository root:

```bash
python scripts/export_edc_gamma_data.py --id 4Dsm8a_155_205 --sample S11 \
    --l1-cutoff 0.010 --cutoff 0.010 --ratio-cutoff 0 \
    --output scripts/plotsPaper/data/edc_gamma_4Dsm8a_155_205_L1_10meV.npz
python scripts/export_edc_gamma_data.py --id 4Dsm8d_155_205 --sample S11_m26 \
    --l1-cutoff 0.010 --cutoff 0.010 --ratio-cutoff 0 \
    --output scripts/plotsPaper/data/edc_gamma_4Dsm8d_155_205_L1_10meV.npz
python scripts/export_edc_gamma_data.py --id 4Dsm8e_155_205 --sample S11_p30 \
    --l1-cutoff 0.010 --cutoff 0.010 --ratio-cutoff 0 \
    --output scripts/plotsPaper/data/edc_gamma_4Dsm8e_155_205_L1_10meV.npz
python scripts/export_edc_gamma_data.py --id S3_2b_155_205 --sample S3_m15 \
    --l1-cutoff 0.020 --cutoff 0.010 --ratio-cutoff 0 \
    --output scripts/plotsPaper/data/edc_gamma_S3_2b_155_205_L1_20meV.npz
python scripts/export_edc_gamma_data.py --id S3_2a_155_205 --sample S3 \
    --l1-cutoff 0.020 --cutoff 0.010 --ratio-cutoff 0 \
    --output scripts/plotsPaper/data/edc_gamma_S3_2a_155_205_L1_20meV.npz
python scripts/export_edc_gamma_data.py --id S3_2c_155_205 --sample S3_p21 \
    --l1-cutoff 0.020 --cutoff 0.010 --ratio-cutoff 0 \
    --output scripts/plotsPaper/data/edc_gamma_S3_2c_155_205_L1_20meV.npz
python scripts/plotsPaper/plot_moire_geometry.py
```

### LDOS in real space

```bash
python plot_ldos.py <data.npz> [--output-dir ./figures]
# -> figures/ldos.png
```

pcolormesh of LDOS(r, E) along the a1+a2 moire diagonal. Energy on x-axis, position on y-axis (inverted) with stacking site labels (W/W, Se/W, W/S, W/W). Hot colormap, "low"/"high" colorbar, title with all Hamiltonian parameters.
