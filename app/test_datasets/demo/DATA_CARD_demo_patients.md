# Data Card — Demo Patient Datasets

*Synthetic single-patient prediction-ready CSVs for demonstrating the MLOmics Prediction tab.*

---

## What Are These Files?

These 2 CSV files are **ready-to-upload** prediction files. Unlike the lab conversion files (in `convertion/`), these do NOT need the Data Converter tab. You upload them directly into the **Prediction** tab.

Each file represents one fictional patient with a complete 4-modality multi-omics profile — all features already named, prefixed, and normalised in the exact format the models expect.

---

## The Two Patients

### 1. Sarah Mitchell — Breast Cancer (Luminal B)

| Field | Value |
|---|---|
| File | `demo_patient_sarah_mitchell_BRCA.csv` |
| Sample ID | PT-2026-BRCA-0047 |
| Age/Sex | 47 years old, Female |
| Diagnosis | Invasive ductal carcinoma, right breast |
| Clinical info | ER+, PR+, HER2-, Ki-67 28% (high), BRCA1/2 wild-type |
| Cancer type | GS-BRCA |
| Ground truth | Luminal B |
| File shape | 1 row x 15,367 columns (sample_id + 15,366 features) |

**Why Luminal B?** It is hormone-receptor positive like Luminal A but proliferates faster, so chemotherapy is more often considered alongside hormone therapy. Represents 19.7% of the BRCA dataset.

### 2. Robert Okonkwo — Colon Cancer (MSI)

| Field | Value |
|---|---|
| File | `demo_patient_robert_okonkwo_COAD.csv` |
| Sample ID | PT-2026-COAD-0062 |
| Age/Sex | 62 years old, Male |
| Diagnosis | Colon adenocarcinoma, ascending colon |
| Clinical info | Microsatellite instability-high, mismatch-repair deficient |
| Cancer type | GS-COAD |
| Ground truth | MSI |
| File shape | 1 row x 15,201 columns (sample_id + 15,200 features) |

**Why MSI?** Microsatellite-unstable colon cancers carry many mutations and draw a strong immune response, and MSI status changes treatment decisions (checkpoint inhibitors are relevant). Represents 18.5% of the COAD dataset.

---

## File Format

Both files share the same structure:

```csv
sample_id,mrna_C1orf210,mrna_GPBP1L1,...,mirna_hsa.let.7a.1,...,methy_WDR46,...,cnv_IVNS1ABP,...
PT-2026-BRCA-0047,0.4521,-1.2034,...,-0.631,...,2.534,...,0.649,...
```

- **Row 1:** Header with `sample_id` followed by all feature names with modality prefixes
- **Row 2:** The patient's values (z-score normalised, typically between -4.5 and +4.5)
- **Feature prefixes:** `mrna_`, `mirna_`, `methy_`, `cnv_` identify which modality each feature belongs to
- **Feature order:** mRNA (5000) → miRNA (366 BRCA / 200 COAD) → Methylation (5000) → CNV (5000)

---

## How These Were Generated

**Script:** `scripts/create_demo_patients.py`

**Method:**
1. Loaded the training data for the target subtype class from the best CV fold
2. Computed per-feature mean and standard deviation for that class
3. Sampled one patient: `value = Normal(class_mean, class_std)` per feature
4. Clipped values to [-4.5, 4.5] to avoid physiologically implausible extremes
5. Assembled into a single-row DataFrame with all 4 modalities concatenated
6. Added `sample_id` as the first column
7. Saved as CSV ready for direct upload

**Seed:** Fixed in the script, so the profiles are reproducible.

---

## Expected Prediction Results

Measured with the checked-in model artifacts.

### Sarah Mitchell (BRCA, Luminal B)

| Model | Prediction | Confidence |
|---|---|---|
| XGBoost | Luminal B | 97.5% |
| Intermediate Fusion | Luminal B | 87.0% |
| Pathway-Aware Fusion | Luminal B | 93.9% |

### Robert Okonkwo (COAD, MSI)

| Model | Prediction | Confidence |
|---|---|---|
| XGBoost | MSI | 79.8% |
| Intermediate Fusion | MSI | 99.7% |
| Pathway-Aware Fusion | MSI | 100.0% |

**Note:** These profiles are sampled from training-class statistics, so high confidence is expected and says nothing about accuracy on new patients.

---

## Difference From Lab Conversion Files

| Aspect | Demo Patients (this folder) | Lab Files (`convertion/`) |
|---|---|---|
| Upload destination | Prediction tab directly | Data Converter tab first |
| Number of files | 1 per patient | 4 per patient (one per modality) |
| Feature names | Prefixed (`mrna_ESR1`) | Raw (`ESR1`) |
| miRNA format | Training format (`hsa.mir.21`) | Lab format (`hsa-miR-21`) |
| Ready to predict? | Yes, immediately | No, needs conversion first |
| Purpose | Quick demo of prediction | Demo of full hospital-to-prediction workflow |

---

## Limitations

1. **Synthetic, not real** — generated from class statistics, not actual tumour biopsies
2. **No inter-feature correlations** — features sampled independently (real tumours have complex co-expression networks)
3. **Self-consistency test** — high confidence expected because data comes from the training distribution
4. **Not clinically validated** — these are academic demonstration files only

---

## How to Use

1. Open the MLOmics Streamlit app
2. Go to the **Prediction** tab
3. Select the correct Cancer Type (GS-BRCA for Sarah, GS-COAD for Robert)
4. Upload the CSV file
5. Try all 3 models and compare predictions

---

*Created: 2026-05-11 | Location: `app/test_datasets/demo/`*
