from pathlib import Path
import argparse
import hashlib
import json
import os
import shutil
import uuid

import numpy as np
import pandas as pd
from scipy.stats import beta as beta_dist
from scipy.stats import t as student_t


# ============================================================
# 1. KİLİTLİ GİRDİLER VE ANA BENCHMARK
# ============================================================

EXPECTED_QAE_SHA256 = (
    "e6a0b7c6d890f47ca816d47e17450a68"
    "c252d73f8fc5e916f906b4e8c4f5839a"
)

EXPECTED_CLASSICAL_SHA256 = (
    "a2b392f15e280e06ea9d844e09eb16ce"
    "04c8b1a33d1d47f098ec03403be9b5fb"
)



MODEL_ORDER = [
    "QAE",
    "CAE",
    "COPOD",
    "ECOD",
    "HBOS",
    "IF",
    "LOF",
    "OCSVM",
]

CLASSICAL_MODEL_ORDER = [
    "CAE",
    "COPOD",
    "ECOD",
    "HBOS",
    "IF",
    "LOF",
    "OCSVM",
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

EXCLUDED_FROM_MAIN_BENCHMARK = [
    "DeepSVDD",
    "EE",
]

PRIMARY_METRICS = {
    "test_f1": "F1",
    "test_auprc": "AUPRC",
    "test_auroc": "AUROC",
}

N_SEEDS = 5
CONDITIONS_PER_SEED = 6
N_MODELS = 8
N_CLASSICAL_MODELS = 7

# Bayesian yön modeli:
# theta = yeni bağımsız bir seed'de QAE'nin karşılaştırıcıyı geçme olasılığı.
# Uniform Beta(1,1) prior kullanılır.
DIRECTION_PRIOR_ALPHA = 1.0
DIRECTION_PRIOR_BETA = 1.0

# Pratik eşdeğerlik (ROPE) sınırları burada BİLEREK tanımlanmamıştır.
# Bilimsel olarak gerekçelendirilmiş bir sınır seçerseniz örn. F1: 0.01
# şeklinde değer girin. None iken ROPE olasılıkları hesaplanmaz.
ROPE_BY_METRIC = {
    "F1": None,
    "AUPRC": None,
    "AUROC": None,
}

CREDIBLE_LEVEL = 0.95
ZERO_TOLERANCE = 1e-15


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
    rope=None,
):
    """
    Paired farklar:
        d_s = QAE_s - comparator_s

    Likelihood:
        d_s ~ Normal(mu, sigma^2)

    Reference/matching prior:
        p(mu, sigma^2) ∝ 1 / sigma^2

    Bu durumda:
        mu | d ~ Student-t(
            df=n-1,
            loc=sample_mean,
            scale=sample_sd/sqrt(n)
        )

    Dönen olasılıklar:
        P(mu > 0 | data)  : ortalama farkın QAE lehine olma olasılığı
        P(mu < 0 | data)  : ortalama farkın klasik model lehine olma olasılığı

    rope verilirse ayrıca:
        P(mu < -rope)
        P(|mu| <= rope)
        P(mu > rope)
    hesaplanır.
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
        p_qae_better = float(sample_mean > 0.0)
        p_classical_better = float(sample_mean < 0.0)

        if abs(sample_mean) <= ZERO_TOLERANCE:
            p_qae_better = 0.5
            p_classical_better = 0.5

        posterior_scale = 0.0
    else:
        posterior_scale = float(
            sample_sd / np.sqrt(n)
        )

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

        p_classical_better = float(
            student_t.cdf(
                0.0,
                df=df,
                loc=sample_mean,
                scale=posterior_scale,
            )
        )
        p_qae_better = float(
            1.0 - p_classical_better
        )

    result = {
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
            p_qae_better
        ),
        "posterior_probability_mean_difference_lt_0": (
            p_classical_better
        ),
    }

    if rope is None:
        result.update({
            "rope_half_width": np.nan,
            "posterior_probability_classical_better_than_rope": np.nan,
            "posterior_probability_practical_equivalence": np.nan,
            "posterior_probability_qae_better_than_rope": np.nan,
        })
        return result

    rope = float(rope)

    if rope < 0.0:
        raise ValueError("ROPE half-width negatif olamaz.")

    if sample_sd <= ZERO_TOLERANCE:
        p_left = float(sample_mean < -rope)
        p_rope = float(
            (-rope <= sample_mean)
            and (sample_mean <= rope)
        )
        p_right = float(sample_mean > rope)
    else:
        cdf_left = float(
            student_t.cdf(
                -rope,
                df=df,
                loc=sample_mean,
                scale=posterior_scale,
            )
        )
        cdf_right = float(
            student_t.cdf(
                rope,
                df=df,
                loc=sample_mean,
                scale=posterior_scale,
            )
        )

        p_left = cdf_left
        p_rope = cdf_right - cdf_left
        p_right = 1.0 - cdf_right

    result.update({
        "rope_half_width": rope,
        "posterior_probability_classical_better_than_rope": p_left,
        "posterior_probability_practical_equivalence": p_rope,
        "posterior_probability_qae_better_than_rope": p_right,
    })

    return result


def posterior_direction_beta_binomial(
    qae_better,
    comparator_better,
    ties,
    credible_level=0.95,
):
    """
    Yön modeli:
        theta = yeni bağımsız bir seed'de QAE'nin kazanma olasılığı.

    Prior:
        theta ~ Beta(alpha0, beta0)

    Exact ties bu modele dahil edilmez.
    Mevcut deneyde ties=0 olsa da kod genel tutulmuştur.
    """
    qae_better = int(qae_better)
    comparator_better = int(comparator_better)
    ties = int(ties)

    non_ties = qae_better + comparator_better

    if non_ties <= 0:
        return {
            "direction_prior_alpha": DIRECTION_PRIOR_ALPHA,
            "direction_prior_beta": DIRECTION_PRIOR_BETA,
            "direction_non_tie_seed_count": 0,
            "direction_tie_seed_count": ties,
            "direction_posterior_alpha": np.nan,
            "direction_posterior_beta": np.nan,
            "posterior_mean_seed_win_probability": np.nan,
            "seed_win_probability_credible_low": np.nan,
            "seed_win_probability_credible_high": np.nan,
            "posterior_probability_seed_win_rate_gt_0_5": np.nan,
            "posterior_probability_seed_win_rate_lt_0_5": np.nan,
        }

    a_post = float(
        DIRECTION_PRIOR_ALPHA + qae_better
    )
    b_post = float(
        DIRECTION_PRIOR_BETA + comparator_better
    )

    alpha = (1.0 - credible_level) / 2.0

    posterior_mean = float(
        a_post / (a_post + b_post)
    )

    ci_low = float(
        beta_dist.ppf(
            alpha,
            a_post,
            b_post,
        )
    )
    ci_high = float(
        beta_dist.ppf(
            1.0 - alpha,
            a_post,
            b_post,
        )
    )

    p_gt_half = float(
        1.0 - beta_dist.cdf(
            0.5,
            a_post,
            b_post,
        )
    )
    p_lt_half = float(
        beta_dist.cdf(
            0.5,
            a_post,
            b_post,
        )
    )

    return {
        "direction_prior_alpha": DIRECTION_PRIOR_ALPHA,
        "direction_prior_beta": DIRECTION_PRIOR_BETA,
        "direction_non_tie_seed_count": int(non_ties),
        "direction_tie_seed_count": int(ties),
        "direction_posterior_alpha": a_post,
        "direction_posterior_beta": b_post,
        "posterior_mean_seed_win_probability": posterior_mean,
        "seed_win_probability_credible_low": ci_low,
        "seed_win_probability_credible_high": ci_high,
        "posterior_probability_seed_win_rate_gt_0_5": p_gt_half,
        "posterior_probability_seed_win_rate_lt_0_5": p_lt_half,
    }


def format_probability(value):
    if pd.isna(value):
        return ""
    return f"{float(value):.4f}"


def format_ci(low, high):
    if pd.isna(low) or pd.isna(high):
        return ""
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
        lines.append(
            "| " + " | ".join(values) + " |"
        )

    return "\n".join(lines) + "\n"


# ============================================================
# 3. GİRDİLERİ ÇÖZ VE ARTEFAKT KİLİDİNİ DOĞRULA
# ============================================================

def main():
    """Run the published-study statistical analysis on locked result files."""
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Paired Bayesian analysis of precomputed QAE benchmark metrics.")
    parser.add_argument("--qae-csv", type=Path, default=root / "data" / "qae_final_30_quantile99.csv")
    parser.add_argument("--classical-csv", type=Path, default=root / "data" / "classical_final_270_quantile99.csv")
    parser.add_argument("--output-dir", type=Path, default=root / "outputs" / "main_bayesian")
    args = parser.parse_args()
    QAE_PATH = args.qae_csv.resolve()
    CLASSICAL_PATH = args.classical_csv.resolve()
    OUTPUT_DIR = args.output_dir.resolve()

    print("QAE_VS_CLASSICAL_BAYESIAN_PAIRED=START")



    print("QAE input:", QAE_PATH)
    print("Classical input:", CLASSICAL_PATH)
    print("Output:", OUTPUT_DIR)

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
    # 4. VERİYİ OKU VE 8-MODEL ANA BENCHMARKI KUR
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
                f"{frame_name} eksik sütunlar: "
                f"{sorted(missing)}"
            )

    assert len(qae) == 30
    assert len(classical_raw) == 270

    assert set(
        qae["model"].astype(str)
    ) == {"QAE"}

    raw_models = set(
        classical_raw["model"].astype(str)
    )

    assert raw_models == set(
        RAW_CLASSICAL_MODEL_ORDER
    ), (
        "Kilitli klasik kaynak model kümesi beklenenden farklı. "
        f"Bulunan={sorted(raw_models)}"
    )

    classical = (
        classical_raw.loc[
            classical_raw["model"].astype(str).isin(
                CLASSICAL_MODEL_ORDER
            )
        ]
        .copy()
        .reset_index(drop=True)
    )

    assert len(classical) == 210

    assert set(
        classical["model"].astype(str)
    ) == set(CLASSICAL_MODEL_ORDER)

    print(
        "MAIN_BENCHMARK_FILTER: PASS | "
        "QAE + 7 classical = 8 models"
    )
    print(
        "Excluded from main analysis:",
        EXCLUDED_FROM_MAIN_BENCHMARK,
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

    for comparator in CLASSICAL_MODEL_ORDER:
        frame = classical.loc[
            classical["model"].astype(str)
            == comparator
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

        if not comparator_conditions.equals(
            qae_conditions
        ):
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

    classical_seed = (
        classical.groupby(
            ["model", "seed"],
            as_index=False,
        )[metric_columns]
        .mean()
    )

    seed_level = pd.concat(
        [
            qae_seed,
            classical_seed,
        ],
        ignore_index=True,
    )

    assert len(seed_level) == (
        N_MODELS * N_SEEDS
    )

    assert (
        seed_level.groupby("model")
        .size()
        .eq(N_SEEDS)
        .all()
    )

    assert set(
        seed_level["model"].astype(str)
    ) == set(MODEL_ORDER)

    assert set(
        seed_level["seed"].astype(int)
    ) == {0, 1, 2, 3, 4}

    seed_level = (
        seed_level
        .sort_values(
            ["model", "seed"],
            kind="mergesort",
        )
        .reset_index(drop=True)
    )

    print("SEED_LEVEL_AGGREGATION: PASS")
    print("seed_level_rows:", len(seed_level))


    # ============================================================
    # 7. QAE vs 7 KLASİK: BAYESIAN PAIRED ANALYSIS
    # ============================================================

    result_rows = []
    seed_difference_rows = []

    for metric_column, metric_label in PRIMARY_METRICS.items():
        qae_metric = (
            seed_level.loc[
                seed_level["model"].astype(str)
                == "QAE",
                ["seed", metric_column],
            ]
            .rename(
                columns={
                    metric_column: "qae_value"
                }
            )
        )

        for comparator in CLASSICAL_MODEL_ORDER:
            comparator_metric = (
                seed_level.loc[
                    seed_level["model"].astype(str)
                    == comparator,
                    ["seed", metric_column],
                ]
                .rename(
                    columns={
                        metric_column:
                        "comparator_value"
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

            differences = paired[
                "difference_qae_minus_comparator"
            ].to_numpy(dtype=np.float64)

            qae_values = paired[
                "qae_value"
            ].to_numpy(dtype=np.float64)

            comparator_values = paired[
                "comparator_value"
            ].to_numpy(dtype=np.float64)

            qae_mean, qae_sd = mean_sd(qae_values)
            comparator_mean, comparator_sd = mean_sd(
                comparator_values
            )

            paired_mean_difference = float(
                np.mean(differences)
            )
            paired_median_difference = float(
                np.median(differences)
            )
            paired_sd_difference = float(
                np.std(
                    differences,
                    ddof=1,
                )
            )

            qae_better = int(
                np.sum(
                    differences > ZERO_TOLERANCE
                )
            )
            comparator_better = int(
                np.sum(
                    differences < -ZERO_TOLERANCE
                )
            )
            ties = int(
                N_SEEDS
                - qae_better
                - comparator_better
            )

            mean_posterior = (
                posterior_mean_difference_normal_reference(
                    differences=differences,
                    credible_level=CREDIBLE_LEVEL,
                    rope=ROPE_BY_METRIC[
                        metric_label
                    ],
                )
            )

            direction_posterior = (
                posterior_direction_beta_binomial(
                    qae_better=qae_better,
                    comparator_better=comparator_better,
                    ties=ties,
                    credible_level=CREDIBLE_LEVEL,
                )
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
                "paired_mean_difference": (
                    paired_mean_difference
                ),
                "paired_median_difference": (
                    paired_median_difference
                ),
                "paired_sd_difference": (
                    paired_sd_difference
                ),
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
                **mean_posterior,
                **direction_posterior,
            })

            for row in paired.itertuples(index=False):
                seed_difference_rows.append({
                    "metric": metric_label,
                    "comparison": (
                        f"QAE vs {comparator}"
                    ),
                    "comparator": comparator,
                    "seed": int(row.seed),
                    "qae_value": float(
                        row.qae_value
                    ),
                    "comparator_value": float(
                        row.comparator_value
                    ),
                    "difference_qae_minus_comparator": float(
                        row.difference_qae_minus_comparator
                    ),
                })


    bayesian_results = pd.DataFrame(
        result_rows
    )

    seed_differences = pd.DataFrame(
        seed_difference_rows
    )

    assert len(bayesian_results) == (
        len(PRIMARY_METRICS)
        * N_CLASSICAL_MODELS
    )

    assert (
        bayesian_results.groupby("metric")
        .size()
        .eq(N_CLASSICAL_MODELS)
        .all()
    )

    assert len(seed_differences) == (
        len(PRIMARY_METRICS)
        * N_CLASSICAL_MODELS
        * N_SEEDS
    )

    print("BAYESIAN_PAIRED_ANALYSIS: PASS")
    print("Pairwise Bayesian comparisons:", len(bayesian_results))


    # ============================================================
    # 8. MAKALE İÇİN FORMATLANMIŞ TABLO
    # ============================================================

    display_rows = []

    for row in bayesian_results.itertuples(
        index=False
    ):
        display_rows.append({
            "Metric": row.metric,
            "Comparison": row.comparison,
            "QAE mean ± SD": (
                f"{row.qae_mean:.4f} ± "
                f"{row.qae_sd:.4f}"
            ),
            "Comparator mean ± SD": (
                f"{row.comparator_mean:.4f} ± "
                f"{row.comparator_sd:.4f}"
            ),
            "Mean Δ (QAE−Comparator)": (
                f"{row.paired_mean_difference:.4f}"
            ),
            "Median Δ": (
                f"{row.paired_median_difference:.4f}"
            ),
            "95% CrI for mean Δ": format_ci(
                row.credible_interval_low,
                row.credible_interval_high,
            ),
            "P(mean Δ > 0)": format_probability(
                row.posterior_probability_mean_difference_gt_0
            ),
            "QAE better seeds": (
                f"{row.qae_better_seed_count}/"
                f"{N_SEEDS}"
            ),
            "Comparator better seeds": (
                f"{row.comparator_better_seed_count}/"
                f"{N_SEEDS}"
            ),
            "P(seed win-rate > 0.5)": (
                format_probability(
                    row.posterior_probability_seed_win_rate_gt_0_5
                )
            ),
        })

    bayesian_display = pd.DataFrame(
        display_rows
    )


    # ============================================================
    # 9. ATOMİK ÇIKTI
    # ============================================================

    if OUTPUT_DIR.exists():
        raise FileExistsError(
            "Çıktı klasörü zaten mevcut; eski sonucu "
            "sessizce üzerine yazmıyorum:\n"
            f"{OUTPUT_DIR}"
        )

    OUTPUT_DIR.parent.mkdir(parents=True, exist_ok=True)

    staging_dir = OUTPUT_DIR.parent / (
        ".manuscript_bayesian_pairwise_8model_v1."
        f"staging_{uuid.uuid4().hex}"
    )

    staging_dir.mkdir(
        parents=False,
        exist_ok=False,
    )

    output_frames = {
        "seed_level_primary_metrics_8model.csv":
            seed_level,
        "qae_vs_classical_bayesian_numeric.csv":
            bayesian_results,
        "qae_vs_classical_seed_differences.csv":
            seed_differences,
        "table_qae_vs_classical_bayesian_formatted.csv":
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
        / "table_qae_vs_classical_bayesian.md"
    ).write_text(
        markdown_table(
            bayesian_display
        ),
        encoding="utf-8",
    )

    notes = f"""QAE VS CLASSICAL BAYESIAN PAIRED ANALYSIS

Main benchmark
- Models: {", ".join(MODEL_ORDER)}
- DeepSVDD and EE were excluded from the main analysis.
- Source classical CSV itself was not modified.

Independent unit
- Seed, n={N_SEEDS}.
- Each seed-level metric is the arithmetic mean of the
  {CONDITIONS_PER_SEED} train-size x feature-budget conditions.

Bayesian paired mean-difference model
- For each metric and comparator, the analysed quantity is:
  d_s = QAE_s - comparator_s.
- The five seed-level paired differences are modelled as Normal(mu, sigma^2).
- Reference/matching prior:
  p(mu, sigma^2) proportional to 1/sigma^2.
- The resulting posterior for mu is Student-t with:
  df=n-1, location=sample mean difference,
  scale=sample SD difference/sqrt(n).
- Reported:
  posterior P(mu>0), P(mu<0), and {CREDIBLE_LEVEL:.0%} credible interval.
- A positive difference favours QAE.

Direction model
- theta denotes the probability that QAE beats the comparator
  on a new independent seed.
- Prior: Beta({DIRECTION_PRIOR_ALPHA}, {DIRECTION_PRIOR_BETA}).
- Posterior uses QAE-better versus comparator-better seed counts.
- Exact ties are excluded from the Beta-Binomial direction update.
- Reported:
  posterior mean theta, credible interval for theta,
  and P(theta>0.5).

ROPE
- No ROPE threshold was imposed by default.
- ROPE_BY_METRIC values are None.
- If a scientifically justified practical-equivalence threshold
  is defined later, the script can calculate posterior probabilities
  for classical-better / practically-equivalent / QAE-better regions.

Important interpretation
- Bayesian posterior probabilities do not increase the number of
  independent seeds. The analysis remains based on n={N_SEEDS}.
- P(mu>0) answers a posterior question about the mean paired difference.
- P(theta>0.5) answers a different posterior question about the
  probability of QAE winning across independent seeds.
"""

    (
        staging_dir
        / "bayesian_analysis_notes.txt"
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
            "qae_vs_classical_bayesian_paired_8model_v1"
        ),
        "source_qae_path": str(QAE_PATH),
        "source_qae_sha256": qae_hash,
        "source_classical_path": str(
            CLASSICAL_PATH
        ),
        "source_classical_sha256": classical_hash,
        "included_models": MODEL_ORDER,
        "excluded_from_main_benchmark": (
            EXCLUDED_FROM_MAIN_BENCHMARK
        ),
        "independent_unit": "seed",
        "independent_seed_count": N_SEEDS,
        "conditions_averaged_within_seed": (
            CONDITIONS_PER_SEED
        ),
        "metrics": list(
            PRIMARY_METRICS.values()
        ),
        "bayesian_comparison_count": int(
            len(bayesian_results)
        ),
        "paired_mean_model": (
            "Normal paired differences with "
            "reference prior p(mu,sigma^2) proportional "
            "to 1/sigma^2; Student-t posterior for mu"
        ),
        "direction_model": (
            "Beta-Binomial on non-tied seed win directions"
        ),
        "direction_prior_alpha": (
            DIRECTION_PRIOR_ALPHA
        ),
        "direction_prior_beta": (
            DIRECTION_PRIOR_BETA
        ),
        "credible_level": CREDIBLE_LEVEL,
        "rope_by_metric": ROPE_BY_METRIC,
        "output_file_sha256": (
            pre_audit_hashes
        ),
    }

    with (
        staging_dir
        / "bayesian_pairwise_audit.json"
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
        / "bayesian_pairwise_audit.json"
    )

    with saved_audit_path.open(
        "r",
        encoding="utf-8",
    ) as handle:
        saved_audit = json.load(handle)

    assert saved_audit["status"] == "PASS"
    assert (
        saved_audit["bayesian_comparison_count"]
        == 21
    )

    for filename, expected_hash in (
        saved_audit[
            "output_file_sha256"
        ].items()
    ):
        actual_hash = sha256_file(
            OUTPUT_DIR / filename
        )

        if actual_hash != expected_hash:
            raise RuntimeError(
                "Çıktı hash uyuşmazlığı: "
                f"{filename}"
            )


    print("\nQAE VS CLASSICAL BAYESIAN RESULTS")
    print(
        bayesian_display.to_string(
            index=False
        )
    )

    print("\nSUMMARY")
    print("Status: PASS")
    print("Independent unit: seed")
    print("Seeds:", N_SEEDS)
    print(
        "Conditions averaged per seed:",
        CONDITIONS_PER_SEED,
    )
    print("Main benchmark models:", N_MODELS)
    print(
        "Bayesian paired comparisons:",
        len(bayesian_results),
    )
    print(
        "ROPE defined:",
        any(
            value is not None
            for value in ROPE_BY_METRIC.values()
        ),
    )
    print("Output:", OUTPUT_DIR)
    print("QAE_VS_CLASSICAL_BAYESIAN_PAIRED=PASS")


if __name__ == "__main__":
    main()
