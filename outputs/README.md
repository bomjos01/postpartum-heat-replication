# Analysis outputs

The scripts create the following files under `outputs/` when run in the order given in the [analysis instructions](../README.md#running-the-analysis). The public folder contains this guide only. Generated files can contain sensitive information and stay in the local analysis environment.

| Manuscript item | Path relative to `outputs/` | Contents |
| --- | --- | --- |
| Figure 1 | `figures/figure_1_exposure/` | Exposure maps, the monthly exposure summary, and the figure and caption. |
| Figure 2 | `figures/figure_2_acute_care/` | Two layouts of the postpartum acute-care estimates. The underlying estimates are in `ncc_results.csv`. |
| Figure 3 | `figures/figure_3_attendance/` | Medical attendance across the same-day, 0–3-day and 0–7-day temperature windows. |
| Figure 4 | `figures/figure_4_diagnoses/` | Recorded physical and mental diagnosis counts, standardized rates, and the figure by insurance group. |
| Figure 5 | `figures/figure_5_projections/Figure_5_population_weighted.png` | Population-weighted projections of postpartum heat exposure and acute care. |
| Table 1 | `projections/cumulative.csv` | Cumulative projected acute-care episodes under the Medicaid scenarios, 2026–2075. |

## Other files produced during the analysis

| Location | Contents |
| --- | --- |
| `cohort/` | Claims and postpartum DuckDB databases, delivery keys, and cohort audit files. |
| `weather/` | Observed daily weather aggregated to three-digit ZIP codes. |
| `climate_models/` | Downloaded climate-model temperature quantiles for the period projections. |
| `attendance/` | Enrollment, visit-day, and panel files for the attendance models. |
| `projections/` | Population-weighted exposure and acute-care tables. The `targets/` subfolder holds natality calibration margins. The `period/` and `annual/` subfolders hold the intermediate climate projections. |
| Directly under `outputs/` | Delivery-level and daily analysis tables, regression results, and model summaries shared by the figure and projection scripts. |

See the [data descriptor](../docs/data_descriptor.md) for the observation level, definitions and coding of the documented tables.
