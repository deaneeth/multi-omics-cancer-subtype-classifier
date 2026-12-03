app/test_datasets/test/ — real TCGA patients (from create_test_datasets.py)

  ┌────────────────────────────────┬──────────────────────────────────────────────────────────────────────────────────┐
  │              File              │                                    What it is                                    │
  ├────────────────────────────────┼──────────────────────────────────────────────────────────────────────────────────┤
  │ test_brca_batch.csv            │ 20 real TCGA validation-fold patients, 4 per subtype, sample_id column first             │
  ├────────────────────────────────┼──────────────────────────────────────────────────────────────────────────────────┤
  │ test_brca_single_<Subtype>.csv │ Single highest-confidence TCGA patient per subtype                               │
  ├────────────────────────────────┼──────────────────────────────────────────────────────────────────────────────────┤
  │ test_brca_metadata.csv         │ True labels, XGBoost prediction, confidence, clinical description — don't upload │
  ├────────────────────────────────┼──────────────────────────────────────────────────────────────────────────────────┤
  │ (same for COAD)                │                                                                                  │
  └────────────────────────────────┴──────────────────────────────────────────────────────────────────────────────────┘

REAL TCGA PATIENTS (use these for demo/presentation)
  test_brca_batch.csv          20 rows — real TCGA patients, 4 per BRCA subtype
  test_brca_single_*.csv       1 row each — highest-confidence patient per subtype (5 files)
  test_brca_metadata.csv       reference: true label vs prediction — don't upload

  test_coad_batch.csv          12 rows — real TCGA patients
  test_coad_single_*.csv       1 row each (3 files — POLE has only 4 patients in the whole dataset)
  test_coad_metadata.csv       reference only

Which models have not seen these patients
  BRCA files come from fold 3, the best fold of all three demo models, so none of them trained on these patients.
  COAD files come from fold 0, the best XGBoost fold. The two deep COAD models come from folds 3 and 1 and did train on them,
  so their confidence on these files is not evidence of accuracy. Use the cross-validation metrics for that.
