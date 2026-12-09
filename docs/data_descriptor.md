# Data descriptor

## Reading the template

Open [the blank workbook](blank_data_template.xlsx) to see which fields belong together. Each worksheet contains a single header row. Filter [the variable dictionary](variable_dictionary.csv) by worksheet for definitions, units, coding, observation level and the originating file or script. Text identifiers such as ZIP3 and Census tract GEOIDs retain leading zeros. Blank values in the original data denote missing or inapplicable information unless the construction rule specifies otherwise. The column lists for the raw diagnosis, procedure and geographic sources cover the fields used by the analysis. In the climate archive layouts, a header can represent an array within a file.

## Cohort and linkage

The source tables cover medical encounters, diagnoses, procedures, enrollment and patient characteristics. The encrypted person key links records across tables. Encounter IDs link diagnosis and procedure lines to visits. Hospital claims with overlapping stays or stays on consecutive days are merged. Delivery signals during the stay identify candidates. The construction excludes specified non-delivery pregnancy codes, implausible ages and lengths of stay, and repeated delivery signals within 180 days of an accepted signal. The cohort builder assigns a delivery ID to each retained hospitalization. A person may contribute more than one delivery.

A delivery must have a single usable residential ZIP3 at discharge, a linked climate series, and continuous medical coverage from admission through day 90. The intermediate primary cohort can include mixed coverage. The submitted postpartum comparison selects commercial or managed Medicaid alone at discharge, in May–August 2021–2024, in the contiguous states and DC. The 90-day eligibility window allows complete observation of the 60-day endpoints and their forward windows. Each delivery's ZIP3 is held fixed for its postpartum follow-up. The separate attendance analysis uses time-varying residential and medical coverage intervals in the broader sample of women with a qualifying delivery.

## Measures in the manuscript

| Analysis | Unit and construction |
| --- | --- |
| Figure 1. Heat exposure | Historical Q95 is the ZIP3-specific 95th percentile of May–September daily maximum temperatures in 1988–2017. An extreme-heat day strictly exceeds Q95. Figure 1b maps ZIP3s with at least 11 deliveries. The monthly summary uses the full eligible cohort. |
| Figure 2. Acute care | An ED event meets the encounter-setting or facility-revenue definition. A complication requires a qualifying diagnosis at an ED or inpatient encounter. Same-day duplicates collapse. An inpatient admission on the day after an ED event for the same acute outcome is treated as part of that episode. The six complication groups and code prefixes are in the [outcome codebook](../code/cohort/outcome_codebook.py). |
| Figure 2. Exposure and timing | Daily ΔT is Tmax minus Q95, including negative values. Day 0 in the figure denotes the index temperature day in postpartum days 1–60. Future windows count any event in t+1 through t+3 or t+7, even when they extend to postpartum day 63 or 67. The delivery-level model uses mean ΔT and any event during days 1–60. Relative effects equal 100 times the absolute coefficient divided by the corresponding payer baseline. |
| Figure 3. Attendance | One count per woman, calendar date and type of care, during May–September 2021–2024. A ZIP3/date/payer cell contains enrolled women and women with a visit in each category. The model uses visit-days per 1,000 enrolled woman-days and weights cells by enrollment. Days 0–3 and 0–7 sum current and lagged temperature coefficients. Attendance ED is identified from the visit setting, while the postpartum ED endpoint also uses facility revenue codes. |
| Figure 4. Recorded diagnoses | Count each delivery once per diagnosis group during the inpatient delivery stay and separately in postpartum days 1–60. Hypertension combines chronic and pregnancy-related hypertension. Diabetes combines pregestational and gestational diabetes. The physical summary counts any of hypertension, diabetes, obesity, anemia or asthma. Mental groups use F32/F33, F41, and F10–F16/F18–F19 prefixes. Standardization uses the pooled age-by-discharge-year distribution. |
| Figure 5 and Table 1. Warming scenarios | Monthly quantile delta mapping applies modeled annual changes in Tmax to observed ZIP3/day temperatures. The climate-model historical reference is 1995–2014. The extreme-heat threshold retains the separate 1988–2017 reference period. Each climate model has equal weight within its emissions pathway. Population calibration uses state/month/payer and month/payer/age margins for May–August hospital deliveries. |
| Medicaid planning benchmark | The estimated scenario uses the Medicaid absolute slope. The benchmark multiplies the commercial slope by the weighted Medicaid-to-commercial baseline risk ratio, then applies the same Medicaid exposure trajectory. Table 1 sums additional episodes over 2026–2075 at fixed annual volume. Its scenario-gap point estimate subtracts scenario medians. Its interval uses paired differences from the same model and coefficient trajectories. |

## Worksheet index

| Worksheet | One row represents | Source |
| --- | --- | --- |
| Patient | Person by recorded residence/observation interval | data/claims/patient.csv • extract_claims.py, build_outcomes.py |
| Enrollment | Person by benefit/coverage interval | data/claims/enrollment.csv • build_outcomes.py |
| Visit | Encounter | data/claims/visit.csv • extract_claims.py, build_attendance_panel.py |
| Diagnosis | Diagnosis line; study-used columns | data/claims/diagnosis.csv • extract_claims.py, build_outcomes.py, build_covariates.py |
| Procedure | Procedure line; study-used columns | data/claims/procedure.csv • extract_claims.py, build_outcomes.py |
| Cohort eligibility | Delivery before final enrollment and payer exclusions | delivery_covariates • build_outcomes.py |
| Delivery covariates | Continuously enrolled delivery in the intermediate primary cohort; apply warm-season and payer filters for the paper | analysis_covariates • build_covariates.py |
| Outcome events | Delivery by day after discharge and event label; only positive events have rows | outcome_events • build_outcomes.py |
| Historical thresholds | Residential ZIP3 | zip3_thresholds.csv • build_postpartum_exposure.py |
| ZIP3 daily climate | ZIP3 by calendar date | prism_zip3_daily_YEAR.parquet • build_zip3_daily_prism.py |
| Preliminary exposure | Delivery with linked climate in the 90-day construction step | delivery_exposure.parquet • build_postpartum_exposure.py |
| Delivery 60 days | Delivery with climate coverage, before sample filters in the regression | individual_ed60.parquet • fit_individual_ed60.py |
| Daily outcome cells | ZIP3 × day × payer × age group × race/ethnicity, separately for each endpoint and horizon | individual_day_*_cells.parquet • fit_individual_day.py |
| Attendance cells | ZIP3 × date × insurance group with medical coverage | attendance/panel.parquet • build_attendance_panel.py |
| Diagnosis counts | Period × diagnosis × ZIP3 × payer × discharge year × age group | physical_counts.csv / mental_counts_cache_only.csv • build_physical_counts.py, build_mental_counts.py |
| Standardized diagnoses | Period × diagnosis group × payer | figure4_diagnosis_rates.csv • make_figure4.py |
| Model terms | Selected calculated regressors and outcomes in memory; fields occur in different models | fit_individual_day.py, fit_individual_ed60_payer.py, fit_attendance.py, build_weighted_projections.py |
| Postpartum effects | Outcome × horizon × exposure × cluster unit × contrast | ncc_results.csv • summarize_postpartum_models.py |
| Attendance effects | Care setting × model × cluster unit × contrast | attendance_results.csv / lag03_attendance_results.csv • fit_attendance.py, fit_attendance_lag03.py |
| Figure 1 ZIP3 exposure | ZIP3 meeting the figure's disclosure threshold | map_b_source_data.csv • make_fig1_exposure_60day.py |
| Figure 1 threshold map | ZIP3 in the threshold map | map_a_source_data.csv • make_fig1_exposure_60day.py |
| Figure 1 month | Discharge month across study years | exposure_by_month_60day.csv • make_fig1_exposure_60day.py |
| Tract weights | 2020 tract × ZIP3 | tract_zip3_weights_032023.csv • build_tract_zip3_weights.py |
| Tract conversion | Older tract × 2020 tract | tract{90,00,10}_to_tract20.csv • build_tract_conversions.py |
| Tract housing | 2020 tract | census2020_tract_housing.csv • build_census_tract_inputs.py |
| Tract centroid | 2020 tract | census2020_tract_centroids.csv • build_census_tract_inputs.py |
| Births by state | State × calendar year; public natality input | nvss_state_payer_annual_2021_2024.csv • build_birth_targets.py |
| National birth factors | Year × month × payer × age group; public natality input | nvss_national_delivery_factors.csv • build_birth_targets.py |
| Geographic targets | State × month × payer | targets.csv • build_birth_targets.py |
| Age targets | Month × payer × maternal age group | age_targets.csv • build_birth_targets.py |
| Climate model exposure | Year × pathway × climate model × payer | outputs/projections/exposure_by_model.csv • build_weighted_projections.py |
| Exposure summary | Pathway × future year × payer | outputs/projections/exposure_summary.csv • build_weighted_projections.py |
| Observed exposure | Payer group, including pooled all | outputs/projections/observed_exposure.csv • build_weighted_projections.py |
| Annual projected care | Outcome × pathway × projection year × payer × projection rule | outputs/projections/acute_care.csv • build_weighted_projections.py |
| Cumulative projected care | Outcome × pathway × Medicaid projection rule for 2026–2075 (Table 1) | outputs/projections/cumulative.csv • build_weighted_projections.py |
| Projected map | ZIP3 × pathway × climate period | outputs/projections/zip3_map.csv • build_weighted_projections.py |
| ED flags | ED encounter matched to a delivery and postpartum day | ed_visits • build_outcomes.py |
| Acute diagnosis events | Delivery × day × setting × acute diagnosis grouping | acute_dx_events • build_outcomes.py |
| Code map | Study outcome, group and diagnosis prefix | code_map • outcome_codebook.py, build_outcomes.py |
| Coverage spans | Person by continuous medical-coverage span | medical_spans • build_outcomes.py |
| Attendance intervals | Person by payer and ZIP3 interval | attendance/intervals.parquet • build_attendance_panel.py |
| Attendance visit days | Person × calendar day × type of care | attendance/visit_days.parquet • build_attendance_panel.py |
| Annual climate archive | One NPZ archive per model, pathway and year; array-valued fields shown as headers | download_nex_gddp_annual.py |
| Period climate archive | One NPZ archive per model, experiment and climatology period; arrays shown as headers | download_nex_gddp.py |
| Calibration cells | State × month × payer × age group after iterative proportional fitting; selected fields | build_weighted_projections.py • rake_age and project |
| Tract PRISM | 2020-vintage tract × date within an annual input file; study-used fields | nanda_PRISM_daily_Tract_YEAR_01P.csv • build_zip3_daily_prism.py |
| HUD tract to ZIP | Tract × ZIP pair; study-used fields | TRACT-ZIP_032023.xlsx • build_tract_zip3_weights.py |
| HUD ZIP to tract | ZIP × tract pair; reverse crosswalk check, study-used fields | ZIP-TRACT_032023.xlsx • build_tract_zip3_weights.py |
