# EEGMultiDisorder_Benchmark

This repository provides the code and experimental pipeline used in the EMBC 2026 paper:

**“How Reliably Can EEG Screen Neurological Disorders? A Multi-Disorder Clinical Benchmark.”**

The study evaluates EEG-based screening performance across multiple neurological disorder categories using routine clinical EEG data, standardized feature representations, and classical machine learning models.

---

## Repository Contents

- `heedb-all-disorder-all-algo.ipynb`  
  Main experimental notebook implementing the full benchmarking pipeline, including preprocessing, feature extraction, model training, evaluation, and result generation.

- `features.py`  
  Feature extraction module defining time-domain, frequency-domain, and distributional EEG features used in the study.

- `README.md`  
  Repository documentation.

---

## Methodological Overview

The pipeline implemented in this repository follows four main stages:

1. **EEG Preprocessing and Montage Standardization**  
   Raw EEG recordings are transformed into a standardized longitudinal bipolar montage consistent with clinical interpretation practice.

2. **Temporal Segmentation and Feature Extraction**  
   Signals are segmented into fixed-duration, non-overlapping windows. Multi-domain, interpretable features are extracted, capturing temporal statistics, spectral power distributions, and distributional characteristics.

3. **Feature Aggregation and Classification**  
   Window-level features are aggregated into fixed-length recording-level representations. A broad set of classical machine learning models is evaluated under identical feature representations and patient-wise data splits.

4. **Screening-Oriented Evaluation**  
   Disorder-specific decision thresholds are calibrated to prioritize sensitivity, enabling analysis of accuracy–recall trade-offs and performance stability under severe class imbalance.

---

## Dataset

Experiments are conducted using routine clinical EEG recordings from the **Harvard Electroencephalography Database (HEEDB)**.  
Due to data use agreements, the raw EEG data are **not included** in this repository.

Users interested in reproducing the experiments must obtain authorized access to HEEDB and adapt data-loading paths accordingly.

---

## Experimental Design

- Patient-wise train, validation, and test splits  
- Nine neurological disorder categories evaluated as independent binary screening tasks  
- Identical feature representations across all classifiers  
- Hyperparameter selection via cross-validation on training data only  

The focus of the study is **disorder-resolved screening reliability**, not algorithmic novelty.

---

## Requirements

The code is implemented in Python and relies on standard scientific and machine learning libraries, including:

- NumPy  
- SciPy  
- scikit-learn  
- XGBoost / LightGBM (for boosting-based models)  

Exact package versions can be inferred from the notebook environment.

---

## Reproducibility Notes

- Results depend on access to the original clinical EEG dataset and associated diagnostic labels.
- Performance metrics reported in the paper correspond to the fixed experimental protocol implemented in the notebook.
- The repository is intended to support transparency and methodological clarity rather than turnkey execution without data access.

---

## Citation

If you use this code or build upon this work, please cite the corresponding EMBC 2026 paper.

---

## Disclaimer

This repository is provided for research and reproducibility purposes only.  
It is **not intended for clinical use or diagnostic decision-making**.
