"""Воспроизводимый анализ проекта: устойчивость долей отказов организаций HMDA.

Запуск из корня репозитория:
    python project/run_analysis.py
Также работает из любой рабочей папки: пути считаются от расположения этого файла.
Используются только локальные CSV занятий; сеть не нужна.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from pandas.testing import assert_frame_equal

PROJECT_DIR = Path(__file__).resolve().parent
ROOT = PROJECT_DIR.parent
RESULTS = PROJECT_DIR / "results"
FIGURES = PROJECT_DIR / "figures"
SQL_DIR = PROJECT_DIR / "sql"

DATA_DECISIONS = ROOT / "lessons" / "03-table-transformations" / "data" / "decisions.csv"
DATA_ORGS = ROOT / "lessons" / "03-table-transformations" / "data" / "organizations.csv"

BINS = [0, 300_000, 500_000, 700_000, 1_000_000, np.inf]
BAND_LABELS = [
    "до 300 тыс.",
    "300–500 тыс.",
    "500–700 тыс.",
    "700 тыс.–1 млн",
    "свыше 1 млн",
]
BAND_LABELS_FULL = [
    "до 300 тыс. USD",
    "300–500 тыс. USD",
    "500–700 тыс. USD",
    "700 тыс.–1 млн USD",
    "свыше 1 млн USD",
]

INK = "#27231F"
MUTED = "#6E675F"
GREEN = "#355C52"
VERMILION = "#8C3B36"
OCHRE = "#B07D48"
PAPER = "#F7F3E8"
GRID = "#D8D1C5"

SHORT_NAMES = {
    "PENTAGON FEDERAL CREDIT UNION": "Pentagon Federal CU",
    "Fulton Bank, National Association": "Fulton Bank",
    "NAVY FEDERAL CREDIT UNION": "Navy Federal CU",
    "TEMPLE VIEW CAPITAL FUNDING, LP": "Temple View Capital",
    "Bank of America, National Association": "Bank of America",
    "Kiavi Funding, Inc.": "Kiavi Funding",
    "LOWER, LLC": "Lower, LLC",
    "ROCKET MORTGAGE, LLC": "Rocket Mortgage",
    "TD Bank, National Association": "TD Bank",
    "Mortgage Research Center, LLC": "Mortgage Research Center",
    "First National Bank of Pennsylvania": "First National Bank of PA",
    "Loan Funder LLC": "Loan Funder LLC",
    "PROGRESSIVE FINANCIAL SERVICES, INC.": "Progressive Financial",
    "PNC BANK, NATIONAL ASSOCIATION": "PNC Bank",
    "Pnc Bank, National Association": "PNC Bank",
    "PNC Bank, National Association": "PNC Bank",
    "UNITED WHOLESALE MORTGAGE, LLC": "United Wholesale Mortgage",
    "United Wholesale Mortgage, Llc": "United Wholesale Mortgage",
    "WELLS FARGO BANK, NATIONAL ASSOCIATION": "Wells Fargo Bank",
    "Wells Fargo Bank, National Association": "Wells Fargo Bank",
}


def short_name(name: str) -> str:
    if name in SHORT_NAMES:
        return SHORT_NAMES[name]
    clean = name
    for suffix in [", NATIONAL ASSOCIATION", ", National Association", ", N.A.", ", NA"]:
        clean = clean.replace(suffix, "")
    clean = clean.title()
    for small in [" Of ", " The ", " And ", " For "]:
        clean = clean.replace(small, small.lower())
    return clean[:34]


def bootstrap_rate_ci(values: np.ndarray, rng: np.random.Generator, b: int = 5000) -> tuple[float, float]:
    """Процентильный 95% бутстрэп-интервал доли при повторной выборке с возвращением внутри группы."""
    values = np.asarray(values, dtype=float)
    n = len(values)
    estimates = np.empty(b, dtype=float)
    # Небольшими блоками, чтобы ограничить расход памяти
    for start in range(0, b, 500):
        end = min(start + 500, b)
        idx = rng.integers(0, n, size=(end - start, n))
        estimates[start:end] = values[idx].mean(axis=1)
    lo, hi = np.quantile(estimates, [0.025, 0.975])
    return float(lo), float(hi)


def build_profile(df: pd.DataFrame, lookup: pd.DataFrame, min_n: int = 0) -> pd.DataFrame:
    work = df.assign(is_denied=df["action_taken"].eq(3))
    profile = work.groupby(["lei", "activity_year"], as_index=False).agg(
        n_decisions=("action_taken", "size"),
        n_denied=("is_denied", "sum"),
        income_missing=("income", lambda s: int(s.isna().sum())),
        median_loan_amount=("loan_amount", "median"),
    )
    profile["denial_rate"] = profile["n_denied"] / profile["n_decisions"]
    profile = profile.merge(
        lookup, on=["lei", "activity_year"], how="left", validate="one_to_one", indicator=True
    )
    assert profile["_merge"].eq("both").all()
    profile = profile.drop(columns="_merge")
    profile = profile.loc[profile["n_decisions"].ge(min_n)].copy()
    # Явное и воспроизводимое правило разрешения ничьих
    return profile.sort_values(
        ["denial_rate", "n_denied", "n_decisions", "lei"],
        ascending=[False, False, False, True],
    ).reset_index(drop=True)


def setup_style() -> None:
    sns.set_theme(style="whitegrid")
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10.5,
        "axes.titlesize": 12.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
        "axes.edgecolor": GRID,
        "axes.labelcolor": INK,
        "text.color": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "figure.facecolor": PAPER,
        "axes.facecolor": PAPER,
        "savefig.facecolor": PAPER,
        "grid.color": GRID,
        "grid.linewidth": 0.7,
        "axes.grid": False,
    })


def style_axis(ax: plt.Axes, grid_axis: str = "x") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(GRID)
    ax.spines["bottom"].set_color(GRID)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.7, zorder=0)
    ax.set_axisbelow(True)


def run_sql_checks(df: pd.DataFrame, lookup_full: pd.DataFrame, pd_top20: pd.DataFrame, pd_top50: pd.DataFrame, pd_band_summary: pd.DataFrame) -> dict:
    """Выполняет сохранённые SQL-запросы в SQLite и сверяет их с расчётами pandas."""
    sql_text = (SQL_DIR / "project_queries.sql").read_text(encoding="utf-8")
    blocks: dict[str, str] = {}
    current = None
    buf: list[str] = []
    for line in sql_text.splitlines():
        if line.startswith("-- name:"):
            if current is not None:
                blocks[current] = "\n".join(buf).strip()
            current = line.split(":", 1)[1].strip()
            buf = []
        else:
            buf.append(line)
    if current is not None:
        blocks[current] = "\n".join(buf).strip()

    con = sqlite3.connect(":memory:")
    df.to_sql("decisions", con, if_exists="replace", index=False)
    lookup_full.to_sql("organizations", con, if_exists="replace", index=False)

    # Проверка уникальности правого ключа и покрытия JOIN на уровне SQL
    join_checks = pd.read_sql_query(blocks["join_integrity"], con).iloc[0].to_dict()

    sql_profile = pd.read_sql_query(blocks["organization_profile"], con)
    sql_profile["lei"] = sql_profile["lei"].astype("string")
    sql_profile = sql_profile.sort_values(["lei", "activity_year"]).reset_index(drop=True)

    pd_full = build_profile(df, lookup_full, min_n=0)
    pd_check = pd_full.sort_values(["lei", "activity_year"]).reset_index(drop=True)[
        ["lei", "activity_year", "organization_name", "n_decisions", "n_denied", "income_missing", "denial_rate"]
    ]
    assert_frame_equal(sql_profile[["lei", "activity_year", "organization_name", "n_decisions", "n_denied", "income_missing", "denial_rate"]], pd_check, check_exact=False, rtol=1e-12, atol=1e-12)

    sql_top20 = pd.read_sql_query(blocks["top10_min20"], con)
    sql_top50 = pd.read_sql_query(blocks["top10_min50"], con)
    pd_t20 = pd_top20[["lei", "n_decisions", "n_denied", "denial_rate"]].reset_index(drop=True)
    pd_t50 = pd_top50[["lei", "n_decisions", "n_denied", "denial_rate"]].reset_index(drop=True)
    for sql_t, pd_t in [(sql_top20, pd_t20), (sql_top50, pd_t50)]:
        sql_t["lei"] = sql_t["lei"].astype("string")
        assert_frame_equal(sql_t[["lei", "n_decisions", "n_denied", "denial_rate"]], pd_t, check_exact=False, rtol=1e-12, atol=1e-12)

    sql_bands = pd.read_sql_query(blocks["loan_band_denial"], con)
    sql_bands["band_order"] = sql_bands["band_order"].astype(int)
    sql_bands = sql_bands.sort_values("band_order").reset_index(drop=True)
    pd_bands_sorted = pd_band_summary.sort_values("band_order").reset_index(drop=True)
    assert sql_bands["n_decisions"].tolist() == pd_bands_sorted["n_decisions"].tolist()
    assert sql_bands["n_denied"].tolist() == pd_bands_sorted["n_denied"].tolist()
    assert np.allclose(sql_bands["denial_rate"].to_numpy(), pd_bands_sorted["denial_rate"].to_numpy(), atol=1e-12)
    sql_bands.to_csv(RESULTS / "sql_loan_band_summary.csv", index=False)

    pd_top20.assign(sql_denial_rate=sql_top20["denial_rate"].to_numpy()).to_csv(
        RESULTS / "sql_vs_pandas_top10_min20.csv", index=False
    )

    overall_sql = pd.read_sql_query(blocks["overall_outcomes"], con).iloc[0].to_dict()
    assert int(overall_sql["n_decisions"]) == len(df)
    assert int(overall_sql["n_denied"]) == int(df["action_taken"].eq(3).sum())
    assert abs(float(overall_sql["denial_rate"]) - float(df["action_taken"].eq(3).mean())) < 1e-12

    navy_lei = "5493003GQDUH26DNNH17"
    navy_row_pd = pd_full.loc[pd_full["lei"].eq(navy_lei)].iloc[0]
    navy_row_sql = sql_profile.loc[sql_profile["lei"].eq(navy_lei)].iloc[0]

    result = {
        "engine": f"SQLite {sqlite3.sqlite_version} (in-memory, read-only source CSV)",
        "sql_queries_executed": len(blocks),
        "join_integrity": {k: (int(v) if isinstance(v, (int, np.integer)) else v) for k, v in join_checks.items()},
        "organization_profile_rows_compared": int(len(pd_check)),
        "organization_profile_all_rates_match": True,
        "loan_band_summary_rows_match": True,
        "top10_min20_rows_match_exact_order": True,
        "top10_min50_rows_match_exact_order": True,
        "overall_denial_sql_vs_pandas": [float(overall_sql["denial_rate"]), float(df["action_taken"].eq(3).mean())],
        "verified_example_navy_federal": {
            "lei": navy_lei,
            "organization_name": str(navy_row_pd["organization_name"]),
            "n_decisions_sql": int(navy_row_sql["n_decisions"]),
            "n_denied_sql": int(navy_row_sql["n_denied"]),
            "n_decisions_pandas": int(navy_row_pd["n_decisions"]),
            "n_denied_pandas": int(navy_row_pd["n_denied"]),
            "denial_rate_sql": float(navy_row_sql["denial_rate"]),
            "denial_rate_pandas": float(navy_row_pd["denial_rate"]),
        },
    }
    con.close()
    return result


def main() -> dict:
    for folder in (RESULTS, FIGURES, SQL_DIR):
        folder.mkdir(parents=True, exist_ok=True)
    setup_style()
    rng = np.random.default_rng(20261222)

    df = pd.read_csv(DATA_DECISIONS, dtype={"lei": "string", "county_code": "string"})
    org_all = pd.read_csv(DATA_ORGS, dtype={"lei": "string"})
    lookup_full = org_all[["lei", "organization_name", "source_count", "activity_year"]].copy()

    # 1. Качество и целостность входов
    assert len(df) == 6830
    assert df["source_row"].is_unique
    assert df["action_taken"].isin([1, 2, 3]).all() and df["action_taken"].notna().all()
    assert df["county_code"].eq("11001").all()
    assert df["activity_year"].eq(2023).all()
    assert lookup_full[["lei", "activity_year"]].notna().all().all()
    assert not lookup_full.duplicated(["lei", "activity_year"]).any()

    df["is_denied"] = df["action_taken"].eq(3)
    df["loan_band"] = pd.cut(df["loan_amount"], bins=BINS, labels=BAND_LABELS, include_lowest=True)

    # Сверка исходных CSV по хешам (данные всех занятий идентичны)
    sha = hashlib.sha256(DATA_DECISIONS.read_bytes()).hexdigest()
    sha_l8 = hashlib.sha256((ROOT / "lessons/08-validation-conclusions/data/decisions.csv").read_bytes()).hexdigest()
    assert sha == sha_l8

    # EDA
    outcome_counts = df["action_taken"].value_counts().sort_index()
    missing_by_outcome = df.groupby("action_taken").agg(
        n_decisions=("is_denied", "size"),
        income_missing=("income", lambda s: int(s.isna().sum())),
        n_denied=("is_denied", "sum"),
    ).reset_index()
    missing_by_outcome["income_missing_rate"] = missing_by_outcome["income_missing"] / missing_by_outcome["n_decisions"]
    missing_by_outcome.to_csv(RESULTS / "eda_missing_by_outcome.csv", index=False)

    profile_all = build_profile(df, lookup_full, min_n=0)
    profile_all.to_csv(RESULTS / "organization_profile_all.csv", index=False)

    # Размерные сегменты организаций
    bucket_rules = [
        ("1–4 решения", profile_all["n_decisions"].between(1, 4)),
        ("5–9 решений", profile_all["n_decisions"].between(5, 9)),
        ("10–19 решений", profile_all["n_decisions"].between(10, 19)),
        ("20–49 решений", profile_all["n_decisions"].between(20, 49)),
        ("от 50 решений", profile_all["n_decisions"].ge(50)),
    ]
    bucket_rows = []
    for label, mask in bucket_rules:
        part = profile_all.loc[mask]
        bucket_rows.append({
            "size_bucket": label,
            "n_orgs": int(len(part)),
            "share_orgs": float(len(part) / len(profile_all)),
            "n_records": int(part["n_decisions"].sum()),
            "share_records": float(part["n_decisions"].sum() / len(df)),
            "n_denied": int(part["n_denied"].sum()),
            "weighted_denial_rate": float(part["n_denied"].sum() / part["n_decisions"].sum()) if len(part) else 0.0,
        })
    size_buckets = pd.DataFrame(bucket_rows)
    size_buckets.to_csv(RESULTS / "eda_size_buckets.csv", index=False)

    overall_denied = int(df["is_denied"].sum())
    overall_rate = float(overall_denied / len(df))
    overall_ci = bootstrap_rate_ci(df["is_denied"].to_numpy(), rng)
    overall_approval = int(df["action_taken"].isin([1, 2]).sum())

    # Диапазоны суммы кредита
    band_summary = df.groupby("loan_band", observed=False).agg(
        n_decisions=("is_denied", "size"),
        n_denied=("is_denied", "sum"),
    ).reindex(BAND_LABELS).reset_index()
    band_summary["band_label_full"] = BAND_LABELS_FULL
    band_summary["band_order"] = np.arange(1, len(BAND_LABELS) + 1)
    band_summary["denial_rate"] = band_summary["n_denied"] / band_summary["n_decisions"]
    band_cis = [bootstrap_rate_ci(df.loc[df["loan_band"].eq(b), "is_denied"].to_numpy(), rng) for b in BAND_LABELS]
    band_summary["ci_low"] = [x[0] for x in band_cis]
    band_summary["ci_high"] = [x[1] for x in band_cis]
    band_summary = band_summary[["band_order", "loan_band", "band_label_full", "n_decisions", "n_denied", "denial_rate", "ci_low", "ci_high"]]
    band_summary.to_csv(RESULTS / "loan_band_summary.csv", index=False)

    # Пороги отбора организаций
    thresholds = [10, 20, 50, 100]
    threshold_rows = []
    top_sets: dict[int, set[str]] = {}
    top_tables: dict[int, pd.DataFrame] = {}
    for t in thresholds:
        p = build_profile(df, lookup_full, min_n=t)
        top = p.head(10).copy()
        top["rank_in_threshold"] = np.arange(1, len(top) + 1)
        top_sets[t] = set(top["lei"])
        top_tables[t] = top
        top.to_csv(RESULTS / f"top10_threshold_{t}.csv", index=False)
        p.to_csv(RESULTS / f"organization_profile_n{t}.csv", index=False)
        threshold_rows.append({
            "min_decisions": t,
            "n_orgs": int(len(p)),
            "n_records_covered": int(p["n_decisions"].sum()),
            "share_records_covered": float(p["n_decisions"].sum() / len(df)),
            "weighted_denial_rate_in_subset": float(p["n_denied"].sum() / p["n_decisions"].sum()),
            "unweighted_mean_org_rate": float(p["denial_rate"].mean()),
            "share_orgs_above_overall": float(p["denial_rate"].gt(overall_rate).mean()),
            "min_rate_in_top10": float(top["denial_rate"].min()),
            "max_rate_in_top10": float(top["denial_rate"].max()),
        })
    threshold_grid = pd.DataFrame(threshold_rows)
    threshold_grid.to_csv(RESULTS / "threshold_grid.csv", index=False)

    top20 = top_tables[20].copy()
    top50 = top_tables[50].copy()
    overlap_20_50 = len(top_sets[20] & top_sets[50])

    # Для каждой организации из топ-10 при пороге 20 показываем судьбу при пороге 50
    n50_all = build_profile(df, lookup_full, min_n=50)
    rank50_map = pd.Series(np.arange(1, len(n50_all) + 1), index=n50_all["lei"]).to_dict()
    fate_rows = []
    for _, row in top20.iterrows():
        lei = row["lei"]
        in_50 = int(row["n_decisions"]) >= 50
        fate_rows.append({
            "lei": lei,
            "organization_name": row["organization_name"],
            "n_decisions": int(row["n_decisions"]),
            "n_denied": int(row["n_denied"]),
            "denial_rate": float(row["denial_rate"]),
            "rank_at_20": int(np.where(top20["lei"] == lei)[0][0] + 1),
            "passes_threshold_50": bool(in_50),
            "rank_at_50_if_retained": int(rank50_map.get(lei, -1)) if in_50 else None,
            "in_top10_at_20": True,
            "in_top10_at_50": bool(lei in top_sets[50]),
            "status_label": "остаётся в топ-10" if lei in top_sets[50] else ("проходит порог 50, но выходит из топ-10" if in_50 else "выпадает из отбора (<50 решений)"),
        })
    threshold_fates = pd.DataFrame(fate_rows)
    threshold_fates.to_csv(RESULTS / "threshold_top10_fates.csv", index=False)
    in_50_but_not_top10 = int(sum(r["passes_threshold_50"] and not r["in_top10_at_50"] for r in fate_rows))

    # Бутстрэп для топ-10 при пороге 20
    ci_rows = []
    for _, row in top20.iterrows():
        vals = df.loc[df["lei"].eq(row["lei"]), "is_denied"].to_numpy(dtype=float)
        lo, hi = bootstrap_rate_ci(vals, rng, b=5000)
        ci_rows.append({
            "lei": row["lei"],
            "organization_name": row["organization_name"],
            "n_decisions": int(row["n_decisions"]),
            "n_denied": int(row["n_denied"]),
            "denial_rate": float(row["denial_rate"]),
            "boot_ci_low": lo,
            "boot_ci_high": hi,
        })
    top20_ci = pd.DataFrame(ci_rows)
    top20_ci.to_csv(RESULTS / "top10_min20_bootstrap_ci.csv", index=False)

    # Проверка состава по сумме кредита: ожидаемая доля при стандартных по диапазонам вероятностях отказа
    band_rates_pooled = band_summary.set_index("loan_band")["denial_rate"]
    org_band_counts = df.pivot_table(index="lei", columns="loan_band", values="is_denied", aggfunc="size", fill_value=0, observed=False)[BAND_LABELS]
    weights = org_band_counts.div(org_band_counts.sum(axis=1), axis=0)
    expected_comp = weights.mul(band_rates_pooled, axis=1).sum(axis=1)
    comp = profile_all[["lei", "organization_name", "n_decisions", "n_denied", "denial_rate"]].copy()
    comp["expected_rate_by_loan_mix"] = comp["lei"].map(expected_comp)
    comp["excess_over_expected_pp"] = (comp["denial_rate"] - comp["expected_rate_by_loan_mix"]) * 100
    comp_n20 = comp.loc[comp["n_decisions"].ge(20)].sort_values("excess_over_expected_pp", ascending=False).reset_index(drop=True)
    comp_n20.to_csv(RESULTS / "composition_expected_vs_observed.csv", index=False)
    pearson_obs_exp = float(comp_n20["denial_rate"].corr(comp_n20["expected_rate_by_loan_mix"]))
    spearman_rate_excess = float(comp_n20["denial_rate"].rank().corr(comp_n20["excess_over_expected_pp"].rank()))

    # Дополнительная проверка чувствительности: устранение правого хвоста loan_amount > Q3 + 1.5 IQR
    q1, q3 = df["loan_amount"].quantile([0.25, 0.75])
    iqr_fence = float(q3 + 1.5 * (q3 - q1))
    tail_sub = df.loc[df["loan_amount"].le(iqr_fence)]
    tail_prof = tail_sub.groupby("lei").agg(n_tail=("is_denied", "size"), den_tail=("is_denied", "sum")).reset_index()
    tail_prof["rate_tail"] = tail_prof["den_tail"] / tail_prof["n_tail"]
    tail_merged = top20[["lei", "organization_name"]].merge(tail_prof, on="lei", how="left")
    # Сравниваем те же 61 организаций при исключении хвоста суммы (без повторного порога, чтобы не смешивать два эффекта)
    base61_tail = profile_all.loc[profile_all["n_decisions"].ge(20), ["lei"]].merge(tail_prof, on="lei", how="left")
    top10_tail_same61 = set(base61_tail.nlargest(10, "rate_tail")["lei"])
    overlap_tail_same61 = len(top10_tail_same61 & top_sets[20])

    # Чувствительность к пропускам дохода (не меняет основную метрику, но проверяет типичный вопрос)
    known_inc = df.dropna(subset=["income"])
    income_sensitivity = {
        "all_records_n": int(len(df)),
        "all_records_denied": overall_denied,
        "all_records_denial_rate": overall_rate,
        "known_income_n": int(len(known_inc)),
        "known_income_denied": int(known_inc["is_denied"].sum()),
        "known_income_denial_rate": float(known_inc["is_denied"].mean()),
        "income_missing_n": int(df["income"].isna().sum()),
        "income_missing_denied": int(df.loc[df["income"].isna(), "is_denied"].sum()),
        "income_missing_denial_rate": float(df.loc[df["income"].isna(), "is_denied"].mean()),
    }

    # SQL и pandas сверка
    sql_verification = run_sql_checks(df, lookup_full, top20, top50, band_summary)
    (RESULTS / "sql_verification.json").write_text(json.dumps(sql_verification, ensure_ascii=False, indent=2), encoding="utf-8")

    summary = {
        "seed": 20261222,
        "bootstrap_resamples": 5000,
        "source_files_sha256": {"decisions.csv": sha},
        "n_records": int(len(df)),
        "n_orgs_total_in_file": int(df["lei"].nunique()),
        "n_orgs_in_filers_reference": int(len(org_all)),
        "n_orgs_without_selected_records_in_reference": int(len(org_all) - df["lei"].nunique()),
        "outcome_counts": {str(k): int(v) for k, v in outcome_counts.items()},
        "n_approved_1_2": overall_approval,
        "approval_rate": float(overall_approval / len(df)),
        "n_denied": overall_denied,
        "denial_rate": overall_rate,
        "denial_boot_ci95": list(overall_ci),
        "income_missing_n": int(df["income"].isna().sum()),
        "macro_mean_all_org_rates": float(profile_all["denial_rate"].mean()),
        "threshold_20_orgs": int(len(build_profile(df, lookup_full, 20))),
        "threshold_20_records": int(build_profile(df, lookup_full, 20)["n_decisions"].sum()),
        "threshold_50_orgs": int(len(n50_all)),
        "threshold_50_records": int(n50_all["n_decisions"].sum()),
        "top10_overlap_20_vs_50": overlap_20_50,
        "top10_at_20_dropping_out_by_threshold_50": int(10 - overlap_20_50 - in_50_but_not_top10),
        "top10_at_20_leaving_top10_but_passing_50": in_50_but_not_top10,
        "top10_overlap_20_vs_10": len(top_sets[20] & top_sets[10]),
        "top10_overlap_20_vs_100": len(top_sets[20] & top_sets[100]),
        "iqr_fence_loan_usd": iqr_fence,
        "top10_overlap_after_tail_exclusion_same61": overlap_tail_same61,
        "composition_pearson_observed_vs_expected_n20": pearson_obs_exp,
        "composition_spearman_rate_vs_excess_n20": spearman_rate_excess,
        "income_missing_sensitivity": income_sensitivity,
        "sql_verification_passed": True,
    }
    (RESULTS / "summary_metrics.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    # ---------------- Графики (каждая цифра выше сохранена в CSV/JSON) ----------------
    # 1. Доля отказов по диапазонам суммы кредита с 95% бутстрэп-интервалами
    fig, ax = plt.subplots(figsize=(10.5, 5.8))
    x = np.arange(len(band_summary))
    rates = band_summary["denial_rate"].to_numpy() * 100
    err_lo = rates - band_summary["ci_low"].to_numpy() * 100
    err_hi = band_summary["ci_high"].to_numpy() * 100 - rates
    ax.bar(x, rates, width=0.56, color=[VERMILION if i == 0 else GREEN for i in range(len(x))], alpha=0.92, zorder=3)
    ax.errorbar(x, rates, yerr=np.vstack([err_lo, err_hi]), fmt="none", ecolor=INK, elinewidth=1.5, capsize=5, zorder=4)
    ax.axhline(overall_rate * 100, color=VERMILION, linestyle="--", linewidth=1.4, zorder=2,
               label=f"Общая доля по всем 6 830 записям: {overall_rate*100:.2f}%".replace(".", ","))
    for i, r in band_summary.iterrows():
        ax.text(i, r["denial_rate"] * 100 + err_hi[i] + 0.45, f"{r['denial_rate']*100:.2f}%".replace(".", ","), ha="center", fontweight="bold", fontsize=10.5, bbox=dict(facecolor=PAPER, edgecolor="none", pad=1.6), zorder=6)
        ax.text(i, 0.6, f"n = {int(r['n_decisions']):,}\nотказов: {int(r['n_denied'])}".replace(",", " "), ha="center", va="bottom", fontsize=8.6, color="white", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(["до 300 тыс.\nUSD", "300–500\nтыс. USD", "500–700\nтыс. USD", "700 тыс.–\n1 млн USD", "свыше 1 млн\nUSD"], fontsize=9.5)
    ax.set_ylim(0, 22.5)
    ax.yaxis.set_major_formatter(lambda v, pos: f"{v:.0f}%")
    ax.set_ylabel("Доля отказов (числитель: исход 3; знаменатель: все записи интервала)")
    ax.set_title("Отказы чаще при сумме до 300 тыс. USD\nСумма сама по себе не объясняет различие между организациями", loc="left", pad=12)
    ax.legend(loc="upper right", frameon=True, facecolor=PAPER, edgecolor=GRID, fontsize=9)
    ax.text(0, -0.20, "Интервалы — 95% бутстрэп (5 000 повторных выборок внутри группы). Сумма для выдач фактическая, для отказов — запрошенная.", transform=ax.transAxes, fontsize=8.5, color=MUTED)
    style_axis(ax, "y")
    fig.tight_layout()
    fig.savefig(FIGURES / "01_loan_band_denial.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # 2. Топ-10 при пороге ≥20 с бутстрэп-интервалами
    fig, ax = plt.subplots(figsize=(10.5, 6.5))
    plot_df = top20_ci.iloc[::-1].reset_index(drop=True)
    y = np.arange(len(plot_df))
    vals = plot_df["denial_rate"].to_numpy() * 100
    xlo = vals - plot_df["boot_ci_low"].to_numpy() * 100
    xhi = plot_df["boot_ci_high"].to_numpy() * 100 - vals
    labels = [f"{short_name(n)}\n(n = {int(k)})" for n, k in zip(plot_df["organization_name"], plot_df["n_decisions"])]
    ax.axvspan(overall_ci[0] * 100, overall_ci[1] * 100, color=GREEN, alpha=0.14, zorder=1, label=f"95% интервал общей доли ({overall_ci[0]*100:.2f}–{overall_ci[1]*100:.2f}%)".replace(".", ","))
    ax.barh(y, vals, height=0.62, color=GREEN, alpha=0.92, zorder=3)
    ax.errorbar(vals, y, xerr=np.vstack([xlo, xhi]), fmt="none", ecolor=INK, elinewidth=1.3, capsize=4, zorder=5)
    ax.axvline(overall_rate * 100, color=VERMILION, linestyle="--", linewidth=1.5, zorder=4, label="Общая доля отказов: 10,12%")
    for yi, (_, r) in enumerate(plot_df.iterrows()):
        ax.text(r["boot_ci_high"] * 100 + 0.6, yi, f"{r['denial_rate']*100:.1f}% ({int(r['n_denied'])}/{int(r['n_decisions'])})".replace(".", ","), va="center", fontsize=9, fontweight="bold")
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9.5)
    ax.set_xlim(0, 64)
    ax.xaxis.set_major_formatter(lambda v, pos: f"{v:.0f}%")
    ax.set_xlabel("Доля отказов организации (линии — 95% бутстрэп-интервал, 5 000 повторов)")
    ax.set_title("Среди организаций с ≥20 решениями лидеры по доле отказов заметно отличаются от общего уровня, но их интервалы перекрываются", loc="left", pad=14)
    ax.legend(loc="lower right", frameon=True, facecolor=PAPER, edgecolor=GRID, fontsize=9)
    style_axis(ax, "x")
    fig.tight_layout()
    fig.savefig(FIGURES / "02_top10_denial_n20.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # 3. Сравнение двух топ-10 списков: порог 20 против порога 50
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.6), sharex=True)
    for ax, tbl, title in [
        (axes[0], top20, "Порог ≥20 решений: 61 организация"),
        (axes[1], top50, "Порог ≥50 решений: 38 организаций"),
    ]:
        dplot = tbl.iloc[::-1].reset_index(drop=True)
        yy = np.arange(len(dplot))
        in_both = dplot["lei"].isin(set(top20["lei"]) & set(top50["lei"]))
        colors = [GREEN if flag else VERMILION for flag in in_both]
        ax.barh(yy, dplot["denial_rate"] * 100, height=0.65, color=colors, alpha=0.92, zorder=3)
        ax.axvline(overall_rate * 100, color=INK, linestyle="--", linewidth=1.1, zorder=4)
        for yi, (_, r) in enumerate(dplot.iterrows()):
            ax.text(r["denial_rate"] * 100 + 0.45, yi, f"{r['denial_rate']*100:.1f}%  ({int(r['n_denied'])}/{int(r['n_decisions'])})".replace(".", ","), va="center", fontsize=8.6)
        ax.set_yticks(yy)
        ax.set_yticklabels([short_name(n) for n in dplot["organization_name"]], fontsize=9.2)
        ax.set_xlim(0, 46)
        ax.set_title(title, loc="left", fontsize=11.5, pad=10)
        ax.xaxis.set_major_formatter(lambda v, pos: f"{v:.0f}%")
        style_axis(ax, "x")
    # Подписи по вертикальной оси уже содержат названия; отдельная подпись оси не нужна
    from matplotlib.patches import Patch
    fig.legend(handles=[
        Patch(facecolor=GREEN, label="Есть в обоих топ-10 (6 организаций)"),
        Patch(facecolor=VERMILION, label="Только в одном из двух топ-10 (по 4 организации)"),
    ], loc="lower center", ncol=2, frameon=False, fontsize=10, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("Переход от порога 20 к 50 решениям меняет 4 места из 10 в списке лидеров: 4 организации просто выпадают по размеру группы", fontsize=12.5, fontweight="bold", x=0.02, ha="left")
    fig.tight_layout(rect=[0, 0.06, 1, 0.95])
    fig.savefig(FIGURES / "03_threshold_20_vs_50_top10.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # 4. Наблюдаемая доля против ожидаемой по структуре сумм кредита (61 организация ≥20 решений)
    fig, ax = plt.subplots(figsize=(10.2, 6.0))
    xvals = comp_n20["expected_rate_by_loan_mix"] * 100
    yvals = comp_n20["denial_rate"] * 100
    ax.scatter(xvals, yvals, s=np.sqrt(comp_n20["n_decisions"]) * 14, color=GREEN, alpha=0.78, edgecolor="white", linewidth=0.7, zorder=4, label="Организации с ≥20 решениями (размер точки ~ √n)")
    ax.plot([6, 16], [6, 16], color=MUTED, linestyle="--", linewidth=1.2, zorder=2, label="Ожидаемая = наблюдаемой (диагональ равенства)")
    ax.axhline(overall_rate * 100, color=VERMILION, linestyle=":", linewidth=1.2, zorder=1)
    label_positions = [(11.4, 36.8), (12.1, 32.0), (7.0, 31.5)]
    for (_, r), (tx, ty) in zip(comp_n20.head(3).iterrows(), label_positions):
        ax.annotate(f"{short_name(r['organization_name'])}: {int(r['n_denied'])}/{int(r['n_decisions'])} ({r['denial_rate']*100:.1f}%)".replace(".", ","),
                    xy=(r["expected_rate_by_loan_mix"] * 100, r["denial_rate"] * 100), xytext=(tx, ty),
                    fontsize=9.0, fontweight="bold", arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
    ax.set_xlim(6, 16)
    ax.set_ylim(0, 40)
    ax.xaxis.set_major_formatter(lambda v, pos: f"{v:.0f}%")
    ax.yaxis.set_major_formatter(lambda v, pos: f"{v:.0f}%")
    ax.set_xlabel("Ожидаемая доля отказов по структуре сумм организации и долям отказов диапазонов в целом по снимку")
    ax.set_ylabel("Наблюдаемая доля отказов организации")
    ax.set_title(f"Структура сумм кредита почти не объясняет различия организаций (r Пирсона = {pearson_obs_exp:.2f})".replace(".", ","), loc="left", pad=44)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, frameon=False, fontsize=8.8)
    style_axis(ax, "both")
    fig.tight_layout()
    fig.savefig(FIGURES / "04_composition_expected_vs_observed.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # 5. EDA: размеры групп и пропуски дохода
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.9))
    bx = np.arange(len(size_buckets))
    ax1.bar(bx - 0.18, size_buckets["share_orgs"] * 100, width=0.36, color=MUTED, alpha=0.8, label="Доля организаций", zorder=3)
    ax1.bar(bx + 0.18, size_buckets["share_records"] * 100, width=0.36, color=GREEN, label="Доля записей (решений)", zorder=3)
    for i, r in size_buckets.iterrows():
        ax1.text(i - 0.18, r["share_orgs"] * 100 + 1.2, f"{r['share_orgs']*100:.0f}%".replace(".", ","), ha="center", fontsize=8.5, color=MUTED)
        ax1.text(i + 0.18, r["share_records"] * 100 + 1.2, f"{r['share_records']*100:.1f}%".replace(".", ","), ha="center", fontsize=8.5, color=GREEN, fontweight="bold")
    ax1.set_xticks(bx)
    ax1.set_xticklabels([s.replace(" решений", "\nреш.").replace(" решения", "\nреш.") for s in size_buckets["size_bucket"]], fontsize=9)
    ax1.set_ylim(0, 88)
    ax1.yaxis.set_major_formatter(lambda v, pos: f"{v:.0f}%")
    ax1.set_ylabel("Доля (%)")
    ax1.set_title("Размер организаций: доля групп\nи доля решений внутри группы", loc="left", pad=12, fontsize=10.5)
    ax1.legend(frameon=False, loc="upper left", fontsize=8.8)
    style_axis(ax1, "y")

    codes = missing_by_outcome["action_taken"].tolist()
    x2 = np.arange(len(codes))
    miss_rates = missing_by_outcome["income_missing_rate"].to_numpy() * 100
    outcome_names = ["1 — выдано", "2 — одобрено,\nне принято", "3 — отказ"]
    ax2.bar(x2, miss_rates, width=0.55, color=[GREEN, VERMILION, OCHRE], alpha=0.92, zorder=3)
    for i, r in missing_by_outcome.iterrows():
        ax2.text(i, r["income_missing_rate"] * 100 + 0.45, f"{r['income_missing_rate']*100:.2f}%\n({int(r['income_missing'])}/{int(r['n_decisions'])})".replace(".", ","), ha="center", fontsize=9, fontweight="bold")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(outcome_names, fontsize=9)
    ax2.set_ylim(0, 23)
    ax2.yaxis.set_major_formatter(lambda v, pos: f"{v:.0f}%")
    ax2.set_ylabel("Доля записей с пропуском income")
    ax2.set_title("Пропуск дохода по исходам\n(всего 342 пропуска из 6 830 записей)", loc="left", pad=12, fontsize=10.5)
    style_axis(ax2, "y")
    fig.tight_layout()
    fig.savefig(FIGURES / "05_eda_group_sizes_and_missing.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


if __name__ == "__main__":
    main()
