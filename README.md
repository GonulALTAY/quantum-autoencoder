# Quantum Autoencoders for Network Anomaly Detection — Statistical Analysis

**Gönül Altay and Ecir Uğur Küçüksille**

This repository provides the statistical analysis stage of the published study:

> Altay, G., & Küçüksille, E. U. (2026). Quantum Autoencoders for Network Anomaly Detection: A Comparative Benchmark with Classical Methods. *Electronics*, 15(19), 4506.

[Published article and DOI](https://doi.org/10.3390/electronics15194506) · [Publisher's full text](https://www.mdpi.com/2079-9292/15/19/4506)

## Scope

The study compares a trash-qubit quantum autoencoder with seven primary classical anomaly detection models, under controlled experimental settings. The reported experiments include five random seeds and six conditions per seed (training-size and feature-budget combinations). Two additional classical methods, DeepSVDD and Elliptic Envelope, are examined separately.

This repository shares **only** the paired Bayesian statistical post-processing code. It does not contain the model-training pipeline, quantum-circuit implementations, classical model training, anomaly-score generation, finite-shot/noise experiment scripts, threshold-grid pipeline, raw datasets, fitted model weights or private experiment notebooks.

The paper's methods and results remain available through the published article. This is a partial release of the statistical analysis, not a full end-to-end reproduction package.

## Analysis scripts

| Script | Purpose |
| --- | --- |
| [qae_vs_classical_bayesian_paired_8model.py](statistics/qae_vs_classical_bayesian_paired_8model.py) | Main eight-model comparison: QAE vs CAE, COPOD, ECOD, HBOS, IF, LOF and OCSVM. Uses paired seed-level differences, a Student-t posterior for the mean difference and a Beta-binomial model of seed-wise wins. |
| [qae_vs_additional_baselines_bayesian_paired_v1.py](statistics/qae_vs_additional_baselines_bayesian_paired_v1.py) | Separate post-processing comparison of QAE with DeepSVDD and Elliptic Envelope using the same seed-level mean-difference model. |

The scripts compare F1, area under the precision–recall curve (AUPRC) and area under the ROC curve (AUROC). Six matched conditions are first averaged within each seed. The five independent seeds, rather than the 30 individual condition rows, are the units of paired analysis.

The primary analysis uses a normal likelihood for the paired differences with reference prior proportional to 1/variance, yielding a Student-t posterior for their mean. It reports a 95% credible interval and posterior probabilities of positive and negative mean differences. An independent Beta(1,1) prior is used for the seed-win probability; exact ties are excluded from that model. The region of practical equivalence (ROPE) is intentionally unspecified in the original main analysis. The scripts' zero-variance handling is a numerical convention and should not be interpreted as applying the ordinary nondegenerate Student-t formula.

## Setup

Install the analysis dependencies in a Python environment:

```bash
python -m pip install -r requirements.txt
```

The two input tables must be the **original, SHA-256-verified** benchmark result files:

- `qae_final_30_quantile99.csv` — 30 QAE condition rows.
- `classical_final_270_quantile99.csv` — 270 condition rows from nine classical methods; scripts select the relevant primary or supplementary comparison models.

Both require the fields `model`, `seed`, `train_size`, `feature_budget`, `test_f1`, `test_auprc`, and `test_auroc` (additional original fields may also exist). These tables contain precomputed benchmark metrics, not raw network traffic.

Place the original files in a local `data/` directory, or supply paths as command-line arguments. The files are not included in this partial release.

```bash
python statistics/qae_vs_classical_bayesian_paired_8model.py \
  --qae-csv data/qae_final_30_quantile99.csv \
  --classical-csv data/classical_final_270_quantile99.csv \
  --output-dir outputs/main_bayesian

python statistics/qae_vs_additional_baselines_bayesian_paired_v1.py \
  --qae-csv data/qae_final_30_quantile99.csv \
  --classical-csv data/classical_final_270_quantile99.csv \
  --output-dir outputs/additional_bayesian
```

The scripts retain the original input hash checks, matched-condition checks, seed counts, result calculations, report generation and audit metadata. Output directories must not already exist; an existing analysis is not silently overwritten.

## Independent statistical function tests

```bash
python -m unittest discover -s tests -v
```

These tests use synthetic differences only. They compare posterior intervals and probabilities against SciPy distributions and check sign symmetry, the Beta-binomial posterior, ROPE probability consistency, invalid inputs and the original constant-value convention. They do **not** validate the published performance metrics or rerun the model training.

The portable version removes machine-specific Colab paths, accepts input/output paths at the command line and isolates script execution in a main function. The original statistical calculations and locked hashes are unchanged. Complete reproduction requires the original verified input files and has not been attempted for this release.

## Request access to additional research materials

The corresponding author's contact information is available in the [article](https://www.mdpi.com/2079-9292/15/19/4506). Researchers may request access to additional materials by describing their affiliation, research purpose and the specific files needed. Access is subject to approval and the applicable permissions.

The article states that the code is to be released under an open-source licence and archived on Zenodo. This statistics-only repository should therefore be regarded as a partial release; the status of the complete release and archive will be provided separately.

## Citation

Please cite the published article when referring to the analysis or experimental results.
