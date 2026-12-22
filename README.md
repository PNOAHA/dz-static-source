# When does the static-source assumption fail? Identifiability of source drift versus mixing change in detrital-zircon unmixing via time-varying Wasserstein dictionaries

Lujia Pan · [ORCID 0009-0004-2103-0193](https://orcid.org/0009-0004-2103-0193)  
School of Mathematical Sciences, Hebei Normal University  
Target journal *Geochronology* · Version 1.0.1 · 22 December 2026

## Figure 1 in the manuscript

Use `figures/fig01_revised.pdf` for Figure 1 and `figures/fig02.pdf` through `figures/fig06.pdf` for Figures 2 to 6. Version 1.0.1 adds the revised schematic, its plotting script and a PNG of the earlier figure for the comparison of the two designs. The synthetic data and fitted results are unchanged.

In a fresh writable copy of the archive, run the following command from the archive root with NumPy, SciPy, Matplotlib and Pillow (tested with Pillow 13.0.0 and the versions below).

```sh
python -B code/fig01_revised/make_fig01_v5.py
```

The script writes `fig01_v5.pdf` beside itself. Compare this file with `figures/fig01_revised.pdf`. It also writes `fig01_v5_after.png`, `fig01b_v5_zoom.png` and `fig01_before_vs_after.png`. Leave the supplied `fig01_v4_before.png` beside the script for the last step. The script runs its own text layout checks. The optional `layout_check` module is not distributed or required.

## Reproduce the analysis from saved fits

Use Python 3.12 in a writable copy of this directory. The tested versions were Python 3.12.16, NumPy 2.5.4, Matplotlib 3.11.2 and SciPy 1.18.1. The two commands below require NumPy and Matplotlib. SciPy is also used by the original generators. No accelerator or PyTorch installation is needed to check the stored results and draw the figures.

Run these commands from the directory containing this file. The second command reproduces the original six figures from v1.0.0, including the earlier Figure 1 in `figures/fig01.pdf`. Use the separate command above for the revised Figure 1.

```sh
python -B code/verify_from_npz.py
python -B code/make_figures_v3.py
```

Both commands check the distributed files against `SHA256SUMS.txt`. To check the package separately on a system with shasum, run `shasum -a 256 -c SHA256SUMS.txt`. This manifest covers the release files except itself. It was created for this distribution.

The scripts leave archived outputs intact and write to `reproduced/`.

- `verification_summary.json` lists source files, NPZ keys, settings, per-run results, summary checks and seed intersections. Each check has a reported reference, a recomputed value and the files used. The design checks use constants read from the source code.
- `REPORT_VERIFICATION_NPZ_ZH.md` gives the itemised comparison in Chinese. Status values are 一致 (agreement), 末位舍入差异 (last-digit difference), 不一致 (disagreement) and 无法从 npz 重算 (insufficient stored information).
- `realization_values_fig345.csv` gives 252 plotted values with seeds, replicate indices, settings and relative paths. Figure 5a reuses 72 sections from Figure 3.
- `figures/` contains six vector PDFs and six 300 dpi PNGs. The first two figures are analytic schematics. Figures 3 to 6 use unrounded results. A fixed random seed controls only horizontal displacement of overlapping points.

## Files and experimental design

`code/` contains 11 original Python modules and the two reproduction scripts at its top level. `code/fig01_revised/` contains the new script and its comparison input. `figures/` contains the six original reference PDFs and the revised Figure 1. `data/battery1/` contains 574 NPZ files (568 individual records and six cached summaries), 12 logs, seven text reports, seven original PNG figures, the original run instructions (`README_RUN.md`) and all 11 original Python files. This directory mirrors the complete run tree. The same 11 modules are also in `code/` for convenient execution. Individual records store selected fit outputs. The archive does not contain per-grain draws, horizon-level fitted vectors or all restart trajectories. The generator and seed rules describe how to recreate the synthetic sections.

| Directory | NPZ files | Role |
| --- | ---: | --- |
| out_battery2 | 217 | Displacement, zero drift and sampling comparisons |
| out_anchor | 49 | Four matched optimisation conditions |
| out_final | 73 | Five additional trends and the 12-restart check |
| out_rep | 113 | Earlier two-restart comparison |
| out_mixdrift | 50 | Single-seed trend by displacement grid |
| out_canary | 50 | Overlap by displacement grid |
| out_calib | 6 | Step calibration |
| out_diag | 16 | Penalty, convergence and mixing diagnostics |

The analysis reads each individual record once per run and checks the cached arrays separately. The common 40-horizon, 300-grain benchmark enters each sampling analysis once. Equation 7 uses the two stored absolute errors. Equation 8 uses the estimated displacement with its sign. Figure 3 uses blue points for mt = 0 and orange points for mt = 0.15. The dark symbols and error bars show pooled means and their SEs. Figure 4 combines anchors C and D with five additional trends. The green diamond and the earlier series show summaries only. Each mean SE uses the sample SD divided by the square root of the sample count. Marginal SEs are combined in quadrature for independent contrasts. Paired changes in Table S1 use matched seeds.

## Interpretation of the checks

A completed run reports differences as well as agreements. The main gain and recovery series and the three equivalence intervals match at the reported precision. In the early grid (Table S3), the stored column means round to -0.005, +0.045, +0.106, +0.136, +0.342, +0.509 and +0.402. Five entries differ from the supplied supplement. The endpoint difference is +0.406 at three decimals. Using the two-decimal cell values printed in `mix.log` before averaging reproduces all seven entries in Table S3 and the endpoint difference of +0.409. Combining the two column SEs in quadrature with those printed values gives 0.090 and 4.6 SE at the reported precision. The historical calculation was not documented, so the main checks retain full precision. The Table 5 ratio at 300 grains is 4.644939 before rounding. Rounding the median first gives 4.65 at two decimals. Section S7 also records an earlier horizon contrast with different rounding. See the JSON for individual comparisons. The historical reports and logs contain working interpretations in Chinese and include interrupted attempts. Use the numerical records for reanalysis.

## Optional regeneration of the fits

The original programs require PyTorch with CUDA for GPU work, plus NumPy, SciPy and Matplotlib. The recorded reference environment used Python 3.12, PyTorch 2.4.1 and CUDA 12.4. Exact job environments are unknown. Use a separate compatible environment for training. GPU refitting can take many hours and may give slightly different results. Run from a fresh working directory so resume logic cannot skip existing results. The following example assumes four visible GPUs.

```sh
mkdir refit
cd refit
python -B ../code/phase_canary.py --preset canary --world 4 --out out_canary
python -B ../code/drift_bias_mp.py --world 4
python -B ../code/step_calib.py --world 4
python -B ../code/phase_mixdrift.py --preset canary --world 4 --out out_mixdrift
python -B ../code/mt_replicates.py --world 4
python -B ../code/anchor_test.py --world 4
python -B ../code/final_curve.py --world 4
python -B ../code/battery2.py --axis delta --world 4
python -B ../code/battery2.py --axis n --world 4
python -B ../code/battery2.py --axis floor --world 4
python -B ../code/analyze_b2.py --out out_battery2
```

`tvw_common.py` supplies the shared numerical routines. `drift_bias_diag.py` is the serial diagnostic alternative. The original scripts, logs, run instructions, text reports, NPZ files and PNG figures are byte-for-byte copies. Historical commands, environment details and tracebacks have been preserved. Use the relative paths above for a new run.

## Citation and licences

Use `CITATION.cff` for the software citation. The code is distributed under the MIT License. Data, reports, logs and figures are distributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See `LICENSE` for attribution and terms.
