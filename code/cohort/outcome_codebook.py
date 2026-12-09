"""Outcome code definitions for the Aim 1 postpartum heat analysis (draft for clinical review).

All diagnosis codes are ICD-10-CM without the decimal point and match as prefixes
(e.g., "O72" matches O72.0–O72.3). Procedure codes are CPT/HCPCS and match exactly.

Outcomes (each measured per postpartum day, days 1–90 after delivery discharge):
  ed_visit        All-cause ED visit: visit location HOSPITAL EMERGENCY ROOM.
  complication    ED visit or inpatient admission with a qualifying diagnosis in any position, in one
                  of six prespecified groups. Puerperium-specific O-codes are used where they exist so
                  that chronic conditions carried on the claim do not count as new complications.
  routine_care    Non-ED, non-inpatient encounter with a postpartum-care code, adapted from the HEDIS
                  Postpartum Care (PPC) measure value sets and CMS Quality Measure 336.
  any_outpatient  Secondary: any office/clinic, telehealth or FQHC visit (overall health-care contact).
  heat_related    Secondary, ED or inpatient: heat illness; dehydration and fluid/electrolyte
                  disorders; acute kidney injury.

Run as a script to write outputs/outcome_codebook.csv (the Supplementary code table).
"""
import csv
from pathlib import Path

# ---- Postpartum complications requiring emergency or inpatient care -------------------
COMPLICATIONS = {
    "hypertensive": {
        # Pre-existing hypertension complicating the puerperium (5th character 3)
        "O1003": "Pre-existing essential hypertension complicating the puerperium",
        "O1013": "Pre-existing hypertensive heart disease complicating the puerperium",
        "O1023": "Pre-existing hypertensive chronic kidney disease complicating the puerperium",
        "O1033": "Pre-existing hypertensive heart and chronic kidney disease complicating the puerperium",
        "O1043": "Pre-existing secondary hypertension complicating the puerperium",
        "O1093": "Unspecified pre-existing hypertension complicating the puerperium",
        "O115": "Pre-existing hypertension with pre-eclampsia, complicating the puerperium",
        "O135": "Gestational hypertension, complicating the puerperium",
        "O1405": "Mild to moderate pre-eclampsia, complicating the puerperium",
        "O1415": "Severe pre-eclampsia, complicating the puerperium",
        "O1425": "HELLP syndrome, complicating the puerperium",
        "O1495": "Unspecified pre-eclampsia, complicating the puerperium",
        "O152": "Eclampsia complicating the puerperium",
        "O159": "Eclampsia, unspecified as to time period",
        "O165": "Unspecified maternal hypertension, complicating the puerperium",
        "I16": "Hypertensive crisis",
    },
    "hemorrhagic": {
        "O72": "Postpartum hemorrhage (third-stage, immediate, delayed/secondary, coagulation defects)",
        "O902": "Hematoma of obstetric wound",
    },
    "infectious": {
        "O85": "Puerperal sepsis",
        "O861": "Other infection of genital tract following delivery (incl. endometritis)",
        "O862": "Urinary tract infection following delivery",
        "O863": "Other genitourinary tract infection following delivery",
        "O864": "Pyrexia of unknown origin following delivery",
        "O868": "Other specified puerperal infections",
        "O91": "Infections of breast associated with pregnancy, the puerperium and lactation",
        "A40": "Streptococcal sepsis",
        "A41": "Other sepsis",
        "R652": "Severe sepsis",
    },
    "wound": {
        "O860": "Infection of obstetric surgical wound",
        "O900": "Disruption of cesarean delivery wound",
        "O901": "Disruption of perineal obstetric wound",
        "T813": "Disruption of wound, not elsewhere classified",
        "T814": "Infection following a procedure",
    },
    "venous_thromboembolic": {
        "O871": "Deep phlebothrombosis in the puerperium",
        "O873": "Cerebral venous thrombosis in the puerperium",
        "O882": "Obstetric thromboembolism",
        "I26": "Pulmonary embolism",
        "I801": "Phlebitis and thrombophlebitis of femoral vein",
        "I802": "Phlebitis and thrombophlebitis of other deep vessels of lower extremities",
        "I824": "Acute embolism and thrombosis of deep veins of lower extremity",
    },
    "acute_cardiovascular": {
        "O903": "Peripartum cardiomyopathy",
        "I21": "Acute myocardial infarction",
        "I22": "Subsequent myocardial infarction",
        "I2542": "Coronary artery dissection",
        "I46": "Cardiac arrest",
        "I50": "Heart failure",
        "I60": "Nontraumatic subarachnoid hemorrhage",
        "I61": "Nontraumatic intracerebral hemorrhage",
        "I62": "Other nontraumatic intracranial hemorrhage",
        "I63": "Cerebral infarction",
        "G45": "Transient cerebral ischemic attacks",
        "I710": "Dissection of aorta",
    },
}

# ---- Secondary, heat-specific conditions (ED or inpatient) ----------------------------
HEAT_RELATED = {
    "heat_illness": {
        "T67": "Effects of heat and light",
        "X30": "Exposure to excessive natural heat",
    },
    "dehydration_fluid_electrolyte": {
        "E86": "Volume depletion (dehydration, hypovolemia)",
        "E87": "Other disorders of fluid, electrolyte and acid-base balance",
    },
    "acute_kidney_injury": {
        "N17": "Acute kidney failure",
        "O904": "Postpartum acute kidney failure",
    },
}

# ---- Routine postpartum care (non-ED, non-inpatient) ----------------------------------
ROUTINE_DX = {
    "Z392": "Encounter for routine postpartum follow-up",
    "Z391": "Encounter for care and examination of lactating mother",
    "Z01411": "Encounter for gynecological examination with abnormal findings",
    "Z01419": "Encounter for gynecological examination without abnormal findings",
    "Z0142": "Encounter for cervical smear to confirm findings of recent normal smear",
    "Z30430": "Encounter for insertion of intrauterine contraceptive device",
}
ROUTINE_PX = {
    "59430": "Postpartum care only (separate procedure)",
    "0503F": "Postpartum care visit (CPT II)",
    "99501": "Home visit for postnatal assessment and follow-up care",
    "57170": "Diaphragm or cervical cap fitting",
    "58300": "Insertion of intrauterine device",
    "G0101": "Cervical or vaginal cancer screening; pelvic and clinical breast examination",
    **{c: "Cervical or vaginal cytopathology" for c in
       ["88141", "88142", "88143", "88147", "88148", "88150", "88152", "88153", "88164", "88165",
        "88166", "88167", "88174", "88175", "G0123", "G0124", "G0141", "G0143", "G0144", "G0145",
        "G0147", "G0148", "P3000", "P3001", "Q0091"]},
}

# ---- Settings ---------------------------------------------------------------------------
ED_LOCATION = "HOSPITAL EMERGENCY ROOM"
INPATIENT = ("HOSPITAL", "Y")                   # location_of_care, inpatient_ind
OUTPATIENT_CONTACT = ("OFFICE/CLINIC", "TELEHEALTH", "FQHC")
ED_REVENUE_CODES = ["0450", "0451", "0452", "0456", "0459", "0981"]   # validation of ED flag

# Obstetric delivery CPT codes, by whether the professional fee bundles postpartum care.
# Bundled codes are billed on the delivery date, so they show who was paid for postpartum care,
# not whether or when the postpartum visit happened.
OB_POSTPARTUM_BUNDLED = ["59400", "59410", "59510", "59515", "59610", "59614", "59618", "59622"]
OB_DELIVERY_ONLY = ["59409", "59514", "59612", "59620"]

# Delivery mode from delivery-hospitalization procedure and diagnosis codes
CESAREAN_CODES = ["59510", "59514", "59515", "59618", "59620", "59622", "10D00Z0", "10D00Z1", "10D00Z2", "O82"]
VAGINAL_CODES = ["59400", "59409", "59410", "59610", "59612", "59614", "10D07Z3", "10D07Z4", "10D07Z5",
                 "10D07Z6", "10D07Z7", "10D07Z8", "10E0XZZ", "O80"]
PLURAL_BIRTH_PREFIXES = ["Z372", "Z373", "Z374", "Z375", "Z376", "Z377"]

# Pre-delivery health conditions (ICD-10-CM prefixes), recorded from 12 months before estimated pregnancy
# start (or the start of available data) through delivery discharge. Draft for clinical review.
PREDELIVERY_CONDITIONS = {
    "chronic_hypertension": ["I10", "I11", "I12", "I13", "I15", "O10"],
    "hypertensive_disorder_pregnancy": ["O11", "O13", "O14", "O15", "O16"],
    "pregestational_diabetes": ["E10", "E11", "E13", "O240", "O241", "O243", "O248"],
    "gestational_diabetes": ["O244"],
    "obesity": ["E66", "O9921", "Z683", "Z684"],
    "chronic_heart_disease": ["I05", "I06", "I07", "I08", "I09", "I20", "I25", "I27", "I34", "I35", "I42",
                              "I43", "I50", "O994"],
    "chronic_kidney_disease": ["N18"],
    "asthma": ["J45"],
    "depression_anxiety": ["F32", "F33", "F41", "O9934"],
    "substance_use": ["F10", "F11", "F12", "F13", "F14", "F15", "F16", "F18", "F19", "O9932"],
    "anemia": ["D50", "D51", "D52", "D53", "D55", "D56", "D57", "D58", "D59", "D60", "D61", "D62", "D63",
               "D64", "O990"],
}

# Gestational age at delivery (for estimating conception and enrollment lookback)
GESTATIONAL_AGE_PREFIX = "Z3A"


def diagnosis_prefixes():
    """Every diagnosis prefix the extraction needs, with its outcome and group."""
    rows = [("complication", g, c, d) for g, codes in COMPLICATIONS.items() for c, d in codes.items()]
    rows += [("heat_related", g, c, d) for g, codes in HEAT_RELATED.items() for c, d in codes.items()]
    rows += [("routine_care", "postpartum_care", c, d) for c, d in ROUTINE_DX.items()]
    return rows


def main():
    out = Path(__file__).resolve().parents[2] / "outputs" / "outcome_codebook.csv"
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["outcome", "group", "code_system", "code", "match", "description"])
        for outcome, group, code, desc in diagnosis_prefixes():
            w.writerow([outcome, group, "ICD-10-CM", code, "prefix", desc])
        for code, desc in ROUTINE_PX.items():
            w.writerow(["routine_care", "postpartum_care", "CPT/HCPCS", code, "exact", desc])
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
