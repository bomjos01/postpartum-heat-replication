# Heat exposure and postpartum care under climate change in the United States

Yoonjung Ahn and Joseph Bommarito

This repository contains the analysis code and data descriptor for the US postpartum heat study. Readers can inspect the variables, code lists, model specifications and projection methods without access to the underlying health records.

## Repository guide

| Folder | What you'll find |
| --- | --- |
| [code/](code/) | Scripts for [cohort construction](code/cohort/), [weather and geography](code/weather/), [statistical models](code/models/), [projections](code/projections/), and [manuscript figures](code/figures/). |
| [docs/](docs/) | Definitions, source tables, coding rules, and a blank Excel workbook showing how the records are structured. |
| [outputs/](outputs/) | A [guide to generated files](outputs/README.md) for Figures 1–5 and Table 1. The scripts write results here when run locally. |

- [Data descriptor and table guide](docs/data_descriptor.md)
- [Variable dictionary (CSV)](docs/variable_dictionary.csv)
- [Blank Excel template](docs/blank_data_template.xlsx)

The Excel file has field names in row 1 and zero observations. Tabs document the study-used columns in the licensed inputs, the constructed analysis tables, the model terms and the figure and projection schemas. Each dictionary entry identifies its worksheet, field, type, definition and source. The model-terms and climate archive tabs describe in-memory variables and arrays.

## Data access

HealthVerity supplies the licensed claims. Researchers seeking access should contact HealthVerity or their institution’s licensed data administrator about an independent agreement. The authors cannot redistribute these records. The study’s input and result directories are excluded from version control except for named analysis scripts. Run the code in an environment approved for the underlying records.

Create the input folders below in your local copy. Public inputs used by the study are available separately.

| Input | Source and expected location in an analysis copy |
| --- | --- |
| Annual tract-level PRISM weather, 1988–2024 | National Neighborhood Data Archive, [ICPSR project E230941](https://www.openicpsr.org/openicpsr/project/230941). Place the annual files in `data/weather/` using the filenames in `build_zip3_daily_prism.py`. |
| Geographic weights | Obtain the March 2023 TRACT-ZIP and ZIP-TRACT workbooks from [HUD–USPS](https://www.huduser.gov/portal/datasets/usps_crosswalk.html) and place them under `data/geography/`. The Census scripts download tract housing counts, internal points and tract relationships. Supply the [2020 Census state boundaries](https://www2.census.gov/geo/tiger/GENZ2020/shp/cb_2020_us_state_20m.zip) as `data/geography/cb_2020_us_state_20m.zip` for the maps. |
| Climate scenarios | The two download scripts request NASA NEX-GDDP-CMIP6 historical and future daily maximum temperatures. [NASA dataset](https://www.nccs.nasa.gov/services/data-collections/land-based-products/nex-gddp-cmip6) |
| Delivery population margins | Prepare `data/natality/nvss_state_payer_annual_2021_2024.csv` from the [KFF state birth payer tabulation](https://www.kff.org/state-health-policy-data/state-indicator/births-by-source-of-payment-for-delivery/). Use the columns in the **Births by state** worksheet, with annual counts for every state and DC. The target builder obtains the national factors from the [CDC natality public-use files](https://ftp.cdc.gov/pub/Health_Statistics/NCHS/Datasets/DVS/natality/) if the factor file is absent. |

## Running the analysis

Use Python 3.12. From the repository root, install the packages with `python -m pip install -r requirements.txt`. The scripts use large intermediate files, including DuckDB databases and Parquet tables. Provision local storage and memory for the licensed extract and climate archives. Some CDC archives require a Deflate64-capable `unzip` program on PATH.

Run the following commands from the repository root in Bash.

**1. Build the delivery cohort and assign weather.** Supply the five original pipe-delimited HealthVerity tables with column headers in `data/claims/`. Start with a fresh local analysis directory when source data or cohort definitions change. Several scripts reuse cached tables and files.

```bash
python code/cohort/extract_claims.py
python code/cohort/extract_exclusions.py
python code/cohort/build_cohort.py
python code/weather/build_census_tract_inputs.py
python code/weather/build_tract_conversions.py
python code/weather/build_tract_zip3_weights.py --quarter 032023
python code/weather/build_zip3_daily_prism.py --years 1988 2024
python code/cohort/build_postpartum_exposure.py
python code/cohort/build_outcomes.py
python code/cohort/build_covariates.py
```

**2. Fit the postpartum models and make Figures 1 and 2.** The initial delivery fit writes the 60-day analysis table. The payer-specific runs labeled `warm` and daily specification `A` produce the submitted estimates.

```bash
python code/models/fit_individual_ed60.py
for endpoint in ed_visit complication; do
  python code/models/fit_individual_ed60_payer.py warm "$endpoint"
  for horizon in 0 3 7; do
    python code/models/fit_individual_day.py "$endpoint" A "$horizon"
  done
done
python code/models/summarize_postpartum_models.py
python code/figures/make_fig1_exposure_60day.py
python code/figures/make_figure2_acute_care.py
```

**3. Make the attendance and diagnosis figures.** Figure 3 uses the continuous ΔT specification. Figure 4 uses the cache-only mental diagnosis definition, including F32/F33 for depression and F41 for anxiety.

```bash
python code/cohort/build_attendance_panel.py
python code/models/fit_attendance.py
python code/models/fit_attendance_lag03.py
python code/figures/make_attendance_delta_t_by_window.py
python code/figures/build_physical_counts.py
python code/figures/build_mental_counts.py --cache-only
python code/figures/make_figure4.py
```

**4. Construct the population-weighted projections for Figure 5 and Table 1.** Run the historic/period climate summaries before the annual downloads. The population-weighted scripts compare their unweighted calculations with both sets of intermediate results.

```bash
python code/projections/download_nex_gddp.py
python code/projections/build_projections.py
python code/projections/download_nex_gddp_annual.py
python code/projections/build_projections_annual.py
python code/projections/build_birth_targets.py
python code/projections/build_weighted_projections.py
python code/figures/make_population_weighted_figure.py
```

The Table 1 estimates, including the paired Medicaid scenario gap for 2026–2075, are written to `outputs/projections/cumulative.csv`. The similarly named `ncc_table1.csv` is an earlier descriptive table.

**Extended-window sensitivity analyses.** For the postpartum models, rerun the daily endpoint commands with horizons 10, 15 and 20 in place of 0, 3 and 7. For attendance, `python code/models/fit_extended_attendance.py` fits the five cumulative windows on the common 20-lag sample. This release adds the latter driver from the documented robustness specification. Its estimates have not been rerun against the licensed data in preparing this release.
