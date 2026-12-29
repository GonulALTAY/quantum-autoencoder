from pathlib import Path
import argparse
import hashlib
import json
import os
import uuid

import numpy as np
import pandas as pd
from scipy.stats import t as student_t


# ============================================================
# 1. KİLİTLİ GİRDİLER
# ============================================================

EXPECTED_QAE_SHA256 = (
    "e6a0b7c6d890f47ca816d47e17450a68"
    "c252d73f8fc5e916f906b4e8c4f5839a"
)

EXPECTED_CLASSICAL_SHA256 = (
    "a2b392f15e280e06ea9d844e09eb16ce"
    "04c8b1a33d1d47f098ec03403be9b5fb"
)



# Ana 8-model benchmark DEĞİŞTİRİLMEZ.
# Bu script yalnız ek-baseline duyarlılık analizi içindir.
SUPPLEMENTARY_COMPARATORS = [
    "DeepSVDD",
    "EE",
]

RAW_CLASSICAL_MODEL_ORDER = [
    "CAE",
    "COPOD",
    "DeepSVDD",
    "ECOD",
    "EE",
    "HBOS",
    "IF",
    "LOF",
    "OCSVM",
]

PRIMARY_METRICS = {
    "test_f1": "F1",
    "test_auprc": "AUPRC",
    "test_auroc": "AUROC",
}

N_SEEDS = 5
CONDITIONS_PER_SEED = 6
CREDIBLE_LEVEL = 0.95
ZERO_TOLERANCE = 1e-15

# Mevcut makaledeki Ek Tablo S1/S2 betimsel sonuçlarıyla
# çapraz doğrulama için 4 ondalık beklenen değerler.
EXPECTED_4DP = {
    ("DeepSVDD", "F1"): {
        "qae_mean": 0.7576,
        "comparator_mean": 0.7164,
        "mean_delta": 0.0412,
        "qae_better": 5,
        "comparator_better": 0,
    },
    ("DeepSVDD", "AUPRC"): {
        "qae_mean": 0.6128,
        "comparator_mean": 0.5499,
        "mean_delta": 0.0630,
        "qae_better": 4,
        "comparator_better": 1,
    },
    ("DeepSVDD", "AUROC"): {
        "qae_mean": 0.6408,
        "comparator_mean": 0.4943,
        "mean_delta": 0.1465,
        "qae_better": 5,
        "comparator_better": 0,
    },
    ("EE", "F1"): {
        "qae_mean": 0.7576,
        "comparator_mean": 0.8089,
        "mean_delta": -0.0513,
        "qae_better": 0,
        "comparator_better": 5,
    },
    ("EE", "AUPRC"): {
        "qae_mean": 0.6128,
        "comparator_mean": 0.5980,
        "mean_delta": 0.0148,
        "qae_better": 3,
        "comparator_better": 2,
    },
    ("EE", "AUROC"): {
        "qae_mean": 0.6408,
        "comparator_mean": 0.6417,
        "mean_delta": -0.0009,
        "qae_better": 3,
        "comparator_better": 2,
    },
}


# ============================================================
# 2. YARDIMCI FONKSİYONLAR
# ============================================================

def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def mean_sd(values):
    values = np.asarray(values, dtype=np.float64)
    return (
        float(np.mean(values)),
        float(np.std(values, ddof=1)),
    )


def posterior_mean_difference_normal_reference(
    differences,
    credible_level=0.95,
):
    """
    Makaledeki ana Bayesian paired analizle AYNI model:

        d_s = QAE_s - comparator_s
        d_s ~ Normal(mu, sigma^2)
        p(mu, sigma^2) ∝ 1 / sigma^2

    Sonuç:
        mu | d ~ Student-t(
            df=n-1,
            loc=sample_mean,
            scale=sample_sd/sqrt(n)
        )

    ROPE kullanılmaz.
    """
    d = np.asarray(differences, dtype=np.float64)

    if d.ndim != 1:
        raise ValueError("Paired farklar tek boyutlu olmalı.")

    if len(d) < 2:
        raise ValueError("En az iki paired fark gerekli.")

    if not np.isfinite(d).all():
        raise ValueError("Paired farklarda NaN/Inf var.")

    n = int(len(d))
    sample_mean = float(np.mean(d))
    sample_sd = float(np.std(d, ddof=1))
    df = n - 1
    alpha = (1.0 - credible_level) / 2.0

    if sample_sd <= ZERO_TOLERANCE:
        ci_low = sample_mean
        ci_high = sample_mean
        posterior_scale = 0.0

        if sample_mean > ZERO_TOLERANCE:
            p_mu_gt_0 = 1.0
            p_mu_lt_0 = 0.0
        elif sample_mean < -ZERO_TOLERANCE:
            p_mu_gt_0 = 0.0
            p_mu_lt_0 = 1.0
        else:
            p_mu_gt_0 = 0.5
            p_mu_lt_0 = 0.5
    else:
        posterior_scale = float(sample_sd / np.sqrt(n))

        ci_low = float(
            student_t.ppf(
                alpha,
                df=df,
                loc=sample_mean,
                scale=posterior_scale,
            )
        )

        ci_high = float(
            student_t.ppf(
                1.0 - alpha,
                df=df,
                loc=sample_mean,
                scale=posterior_scale,
            )
        )

        p_mu_lt_0 = float(
            student_t.cdf(
                0.0,
                df=df,
                loc=sample_mean,
                scale=posterior_scale,
            )
        )
        p_mu_gt_0 = float(1.0 - p_mu_lt_0)

    return {
        "posterior_model": (
            "normal_paired_differences_reference_prior"
        ),
        "posterior_df": int(df),
        "posterior_location_mean_difference": sample_mean,
        "posterior_scale": posterior_scale,
        "credible_level": float(credible_level),
        "credible_interval_low": ci_low,
        "credible_interval_high": ci_high,
        "posterior_probability_mean_difference_gt_0": (
            p_mu_gt_0
        ),
        "posterior_probability_mean_difference_lt_0": (
            p_mu_lt_0
        ),
    }


def format_probability(value):
    return f"{float(value):.4f}"


def format_ci(low, high):
    return f"[{float(low):.4f}, {float(high):.4f}]"


def markdown_table(frame):
    columns = [
        str(column).replace("|", "\\|")
        for column in frame.columns
    ]

    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join(["---"] * len(columns)) + " |",
    ]

    for row in frame.itertuples(index=False, name=None):
        values = [
            str(value).replace("|", "\\|")
            for value in row
        ]
        lines.append("| " + " | ".join(values) + " |")

    return "\n".join(lines) + "\n"


def assert_round4(actual, expected, label):
    if round(float(actual), 4) != round(float(expected), 4):
        raise AssertionError(
            f"{label}: 4 ondalık kontrol başarısız. "
            f"Beklenen={expected:.4f}, bulunan={actual:.10f}"
        )


# ============================================================
# 3. GİRDİLERİ ÇÖZ VE ARTEFAKT KİLİDİNİ DOĞRULA
# ============================================================

def main():
    """Run the published-study statistical analysis on locked result files."""
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Paired Bayesian analysis of precomputed QAE benchmark metrics.")
    parser.add_argument("--qae-csv", type=Path, default=root / "data" / "qae_final_30_quantile99.csv")
    parser.add_argument("--classical-csv", type=Path, default=root / "data" / "classical_final_270_quantile99.csv")
    parser.add_argument("--output-dir", type=Path, default=root / "outputs" / "additional_bayesian")
    args = parser.parse_args()
    QAE_PATH = args.qae_csv.resolve()
    CLASSICAL_PATH = args.classical_csv.resolve()
    OUTPUT_DIR = args.output_dir.resolve()

    print("QAE_VS_ADDITIONAL_BASELINES_BAYESIAN=START")



    qae_hash = sha256_file(QAE_PATH)
    classical_hash = sha256_file(CLASSICAL_PATH)

    if qae_hash != EXPECTED_QAE_SHA256:
        raise RuntimeError(
            "QAE final artefakt SHA-256 uyuşmuyor.\n"
            f"Beklenen: {EXPECTED_QAE_SHA256}\n"
            f"Bulunan : {qae_hash}"
        )

    if classical_hash != EXPECTED_CLASSICAL_SHA256:
        raise RuntimeError(
            "Klasik final artefakt SHA-256 uyuşmuyor.\n"
            f"Beklenen: {EXPECTED_CLASSICAL_SHA256}\n"
            f"Bulunan : {classical_hash}"
        )

    print("QAE_ARTIFACT_LOCK: PASS")
    print("CLASSICAL_ARTIFACT_LOCK: PASS")


    # ============================================================
    # 4. VERİYİ OKU — ANA BENCHMARKA DOKUNMA
    # ============================================================

    qae = pd.read_csv(
        QAE_PATH,
        float_precision="round_trip",
        low_memory=False,
    )

    classical_raw = pd.read_csv(
        CLASSICAL_PATH,
        float_precision="round_trip",
        low_memory=False,
    )

    required_columns = {
        "model",
        "seed",
        "train_size",
        "feature_budget",
        *PRIMARY_METRICS.keys(),
    }

    for frame_name, frame in [
        ("QAE", qae),
        ("CLASSICAL", classical_raw),
    ]:
        missing = required_columns - set(frame.columns)
        if missing:
            raise AssertionError(
                f"{frame_name} eksik sütunlar: {sorted(missing)}"
            )

    assert len(qae) == 30
    assert len(classical_raw) == 270

    assert set(qae["model"].astype(str)) == {"QAE"}

    raw_models = set(classical_raw["model"].astype(str))
    assert raw_models == set(RAW_CLASSICAL_MODEL_ORDER), (
        "Kilitli klasik kaynak model kümesi beklenenden farklı. "
        f"Bulunan={sorted(raw_models)}"
    )

    supplementary = (
        classical_raw.loc[
            classical_raw["model"].astype(str).isin(
                SUPPLEMENTARY_COMPARATORS
            )
        ]
        .copy()
        .reset_index(drop=True)
    )

    assert len(supplementary) == (
        len(SUPPLEMENTARY_COMPARATORS) * 30
    )

    assert set(
        supplementary["model"].astype(str)
    ) == set(SUPPLEMENTARY_COMPARATORS)

    print(
        "SUPPLEMENTARY_FILTER: PASS | comparators=",
        SUPPLEMENTARY_COMPARATORS,
    )


    # ============================================================
    # 5. KOŞUL EŞLEŞMESİ
    # ============================================================

    condition_columns = [
        "seed",
        "train_size",
        "feature_budget",
    ]

    qae_conditions = (
        qae[condition_columns]
        .drop_duplicates()
        .sort_values(condition_columns)
        .reset_index(drop=True)
    )

    assert len(qae_conditions) == 30

    assert (
        qae.groupby("seed")
        .size()
        .eq(CONDITIONS_PER_SEED)
        .all()
    )

    for comparator in SUPPLEMENTARY_COMPARATORS:
        frame = supplementary.loc[
            supplementary["model"].astype(str) == comparator
        ]

        assert len(frame) == 30

        assert (
            frame.groupby("seed")
            .size()
            .eq(CONDITIONS_PER_SEED)
            .all()
        )

        comparator_conditions = (
            frame[condition_columns]
            .drop_duplicates()
            .sort_values(condition_columns)
            .reset_index(drop=True)
        )

        if not comparator_conditions.equals(qae_conditions):
            raise RuntimeError(
                f"Koşul eşleşmesi başarısız: {comparator}"
            )

    print("CONDITION_PAIRING: PASS")
    print("Conditions per model:", 30)
    print("Conditions per seed:", CONDITIONS_PER_SEED)
    print("Independent seeds:", N_SEEDS)


    # ============================================================
    # 6. SEED-DÜZEYİ ORTALAMALAR
    # ============================================================

    metric_columns = list(PRIMARY_METRICS.keys())

    qae_seed = (
        qae.groupby(
            ["model", "seed"],
            as_index=False,
        )[metric_columns]
        .mean()
    )

    supplementary_seed = (
        supplementary.groupby(
            ["model", "seed"],
            as_index=False,
        )[metric_columns]
        .mean()
    )

    assert len(qae_seed) == N_SEEDS
    assert len(supplementary_seed) == (
        len(SUPPLEMENTARY_COMPARATORS) * N_SEEDS
    )

    assert set(qae_seed["seed"].astype(int)) == {0, 1, 2, 3, 4}

    for comparator in SUPPLEMENTARY_COMPARATORS:
        comp_seed = supplementary_seed.loc[
            supplementary_seed["model"].astype(str) == comparator
        ]
        assert len(comp_seed) == N_SEEDS
        assert set(comp_seed["seed"].astype(int)) == {0, 1, 2, 3, 4}

    print("SEED_LEVEL_AGGREGATION: PASS")


    # ============================================================
    # 7. BAYESIAN PAIRED ANALYSIS
    # ============================================================

    result_rows = []
    seed_difference_rows = []

    for metric_column, metric_label in PRIMARY_METRICS.items():
        qae_metric = (
            qae_seed.loc[
                qae_seed["model"].astype(str) == "QAE",
                ["seed", metric_column],
            ]
            .rename(columns={metric_column: "qae_value"})
        )

        for comparator in SUPPLEMENTARY_COMPARATORS:
            comparator_metric = (
                supplementary_seed.loc[
                    supplementary_seed["model"].astype(str)
                    == comparator,
                    ["seed", metric_column],
                ]
                .rename(
                    columns={
                        metric_column: "comparator_value"
                    }
                )
            )

            paired = (
                qae_metric.merge(
                    comparator_metric,
                    on="seed",
                    how="inner",
                    validate="one_to_one",
                )
                .sort_values("seed")
                .reset_index(drop=True)
            )

            assert len(paired) == N_SEEDS

            paired["difference_qae_minus_comparator"] = (
                paired["qae_value"]
                - paired["comparator_value"]
            )

            qae_values = paired[
                "qae_value"
            ].to_numpy(dtype=np.float64)

            comparator_values = paired[
                "comparator_value"
            ].to_numpy(dtype=np.float64)

            differences = paired[
                "difference_qae_minus_comparator"
            ].to_numpy(dtype=np.float64)

            qae_mean, qae_sd = mean_sd(qae_values)
            comparator_mean, comparator_sd = mean_sd(
                comparator_values
            )

            mean_delta = float(np.mean(differences))
            median_delta = float(np.median(differences))
            sd_delta = float(np.std(differences, ddof=1))

            qae_better = int(
                np.sum(differences > ZERO_TOLERANCE)
            )
            comparator_better = int(
                np.sum(differences < -ZERO_TOLERANCE)
            )
            ties = int(
                N_SEEDS - qae_better - comparator_better
            )

            posterior = (
                posterior_mean_difference_normal_reference(
                    differences=differences,
                    credible_level=CREDIBLE_LEVEL,
                )
            )

            expected = EXPECTED_4DP[
                (comparator, metric_label)
            ]

            assert_round4(
                qae_mean,
                expected["qae_mean"],
                f"{comparator}-{metric_label}-QAE mean",
            )
            assert_round4(
                comparator_mean,
                expected["comparator_mean"],
                f"{comparator}-{metric_label}-comparator mean",
            )
            assert_round4(
                mean_delta,
                expected["mean_delta"],
                f"{comparator}-{metric_label}-mean delta",
            )

            if qae_better != expected["qae_better"]:
                raise AssertionError(
                    f"{comparator}-{metric_label}: "
                    f"QAE better seed count beklenen="
                    f"{expected['qae_better']}, bulunan={qae_better}"
                )

            if (
                comparator_better
                != expected["comparator_better"]
            ):
                raise AssertionError(
                    f"{comparator}-{metric_label}: "
                    f"Comparator better seed count beklenen="
                    f"{expected['comparator_better']}, "
                    f"bulunan={comparator_better}"
                )

            result_rows.append({
                "metric": metric_label,
                "metric_column": metric_column,
                "comparison": f"QAE vs {comparator}",
                "comparator": comparator,
                "independent_unit": "seed",
                "n_seeds": N_SEEDS,
                "conditions_averaged_within_seed": (
                    CONDITIONS_PER_SEED
                ),
                "qae_mean": qae_mean,
                "qae_sd": qae_sd,
                "comparator_mean": comparator_mean,
                "comparator_sd": comparator_sd,
                "paired_mean_difference": mean_delta,
                "paired_median_difference": median_delta,
                "paired_sd_difference": sd_delta,
                "minimum_paired_difference": float(
                    np.min(differences)
                ),
                "maximum_paired_difference": float(
                    np.max(differences)
                ),
                "qae_better_seed_count": qae_better,
                "comparator_better_seed_count": (
                    comparator_better
                ),
                "tie_seed_count": ties,
                **posterior,
            })

            for row in paired.itertuples(index=False):
                seed_difference_rows.append({
                    "metric": metric_label,
                    "comparison": f"QAE vs {comparator}",
                    "comparator": comparator,
                    "seed": int(row.seed),
                    "qae_value": float(row.qae_value),
                    "comparator_value": float(
                        row.comparator_value
                    ),
                    "difference_qae_minus_comparator": float(
                        row.difference_qae_minus_comparator
                    ),
                })


    bayesian_results = pd.DataFrame(result_rows)
    seed_differences = pd.DataFrame(seed_difference_rows)

    expected_comparison_count = (
        len(PRIMARY_METRICS)
        * len(SUPPLEMENTARY_COMPARATORS)
    )

    assert len(bayesian_results) == expected_comparison_count

    assert len(seed_differences) == (
        expected_comparison_count * N_SEEDS
    )

    print("BAYESIAN_PAIRED_ANALYSIS: PASS")
    print(
        "Supplementary Bayesian comparisons:",
        len(bayesian_results),
    )


    # ============================================================
    # 8. EK TABLO S2 İÇİN FORMATLANMIŞ TABLO
    # ============================================================

    display_rows = []

    for row in bayesian_results.itertuples(index=False):
        display_rows.append({
            "Comparator": row.comparator,
            "Metric": row.metric,
            "QAE Mean": f"{row.qae_mean:.4f}",
            "Comparator Mean": (
                f"{row.comparator_mean:.4f}"
            ),
            "Mean Δ (QAE−Comparator)": (
                f"{row.paired_mean_difference:+.4f}"
            ),
            "Median Δ": (
                f"{row.paired_median_difference:+.4f}"
            ),
            "95% CrI": format_ci(
                row.credible_interval_low,
                row.credible_interval_high,
            ),
            "P(μ > 0 | data)": format_probability(
                row.posterior_probability_mean_difference_gt_0
            ),
            "P(μ < 0 | data)": format_probability(
                row.posterior_probability_mean_difference_lt_0
            ),
            "Seed Direction QAE / Comparator": (
                f"{row.qae_better_seed_count} / "
                f"{row.comparator_better_seed_count}"
            ),
        })

    bayesian_display = pd.DataFrame(display_rows)


    # ============================================================
    # 9. ATOMİK ÇIKTI
    # ============================================================

    if OUTPUT_DIR.exists():
        raise FileExistsError(
            "Çıktı klasörü zaten mevcut; üzerine yazılmadı:\n"
            f"{OUTPUT_DIR}"
        )

    OUTPUT_DIR.parent.mkdir(parents=True, exist_ok=True)

    staging_dir = OUTPUT_DIR.parent / (
        ".manuscript_bayesian_additional_baselines_v1."
        f"staging_{uuid.uuid4().hex}"
    )

    staging_dir.mkdir(
        parents=False,
        exist_ok=False,
    )

    output_frames = {
        "qae_vs_additional_bayesian_numeric.csv":
            bayesian_results,
        "qae_vs_additional_seed_differences.csv":
            seed_differences,
        "table_s2_bayesian_formatted.csv":
            bayesian_display,
    }

    for filename, frame in output_frames.items():
        frame.to_csv(
            staging_dir / filename,
            index=False,
            float_format="%.17g",
        )

    (
        staging_dir
        / "table_s2_bayesian_formatted.md"
    ).write_text(
        markdown_table(bayesian_display),
        encoding="utf-8",
    )

    notes = f"""QAE VS ADDITIONAL BASELINES BAYESIAN PAIRED ANALYSIS

Purpose
- Supplementary sensitivity analysis only.
- The main QAE + 7 classical = 8-model benchmark is NOT changed.
- Comparators analysed here: {", ".join(SUPPLEMENTARY_COMPARATORS)}.

Independent unit
- Seed, n={N_SEEDS}.
- Each seed-level metric is the arithmetic mean of the
  {CONDITIONS_PER_SEED} train-size x feature-budget conditions.

Bayesian paired model
- d_s = QAE_s - comparator_s.
- d_s ~ Normal(mu, sigma^2).
- Reference prior: p(mu, sigma^2) proportional to 1/sigma^2.
- Posterior for mu is Student-t with df=n-1,
  location=sample mean difference,
  scale=sample SD difference/sqrt(n).
- Reported: 95% CrI, P(mu>0), P(mu<0).
- Positive delta favours QAE.
- No ROPE was defined.
- No frequentist pairwise test was added.

Audit
- Locked source hashes are verified.
- All 30 conditions per model are matched exactly.
- Six conditions are averaged within each of five independent seeds.
- Existing 4-decimal S1/S2 means, mean deltas and seed directions
  are re-checked before Bayesian output is written.
"""

    (
        staging_dir
        / "additional_bayesian_analysis_notes.txt"
    ).write_text(
        notes,
        encoding="utf-8",
    )

    pre_audit_hashes = {
        path.name: sha256_file(path)
        for path in staging_dir.iterdir()
        if path.is_file()
    }

    audit = {
        "status": "PASS",
        "artifact_type": (
            "qae_vs_additional_baselines_bayesian_paired_v1"
        ),
        "source_qae_path": str(QAE_PATH),
        "source_qae_sha256": qae_hash,
        "source_classical_path": str(CLASSICAL_PATH),
        "source_classical_sha256": classical_hash,
        "main_benchmark_changed": False,
        "supplementary_comparators": (
            SUPPLEMENTARY_COMPARATORS
        ),
        "independent_unit": "seed",
        "independent_seed_count": N_SEEDS,
        "conditions_averaged_within_seed": (
            CONDITIONS_PER_SEED
        ),
        "metrics": list(PRIMARY_METRICS.values()),
        "bayesian_comparison_count": int(
            len(bayesian_results)
        ),
        "paired_mean_model": (
            "Normal paired differences with reference prior "
            "p(mu,sigma^2) proportional to 1/sigma^2; "
            "Student-t posterior for mu"
        ),
        "credible_level": CREDIBLE_LEVEL,
        "rope_defined": False,
        "existing_descriptive_results_crosscheck": (
            "PASS"
        ),
        "output_file_sha256": pre_audit_hashes,
    }

    with (
        staging_dir
        / "additional_bayesian_pairwise_audit.json"
    ).open(
        "w",
        encoding="utf-8",
    ) as handle:
        json.dump(
            audit,
            handle,
            indent=2,
            ensure_ascii=False,
        )

    os.replace(
        staging_dir,
        OUTPUT_DIR,
    )


    # ============================================================
    # 10. SON DOĞRULAMA VE EKRAN ÇIKTISI
    # ============================================================

    saved_audit_path = (
        OUTPUT_DIR
        / "additional_bayesian_pairwise_audit.json"
    )

    with saved_audit_path.open(
        "r",
        encoding="utf-8",
    ) as handle:
        saved_audit = json.load(handle)

    assert saved_audit["status"] == "PASS"
    assert saved_audit["main_benchmark_changed"] is False
    assert (
        saved_audit["bayesian_comparison_count"]
        == expected_comparison_count
    )

    for filename, expected_hash in (
        saved_audit["output_file_sha256"].items()
    ):
        actual_hash = sha256_file(
            OUTPUT_DIR / filename
        )

        if actual_hash != expected_hash:
            raise RuntimeError(
                "Çıktı hash uyuşmazlığı: "
                f"{filename}"
            )

    print("\nSUPPLEMENTARY BAYESIAN RESULTS")
    print(
        bayesian_display.to_string(
            index=False
        )
    )

    print("\nSUMMARY")
    print("Status: PASS")
    print("Main benchmark changed: NO")
    print("Independent unit: seed")
    print("Seeds:", N_SEEDS)
    print(
        "Conditions averaged per seed:",
        CONDITIONS_PER_SEED,
    )
    print(
        "Supplementary comparators:",
        SUPPLEMENTARY_COMPARATORS,
    )
    print(
        "Bayesian paired comparisons:",
        len(bayesian_results),
    )
    print("Output:", OUTPUT_DIR)
    print("QAE_VS_ADDITIONAL_BASELINES_BAYESIAN=PASS")


if __name__ == "__main__":
    main()
