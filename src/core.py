import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.contingency_tables import cochrans_q
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.proportion import proportion_confint

from src.config import (
    DEVICES,
    DEVICE_PAIRS,
    CONSTRUCT_ORDER,
    PERCEPTUAL_ITEMS,
    ERGONOMIC_ITEMS,
    BINARY_SURVEY_PAIRS,
    SUBGROUP_SPECS,
)


def analyze_demographics(participants_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    total_participants = len(participants_df)
    for variable in ["age", "gender", "vr_experience", "vr_exposure", "field", "group"]:
        counts = participants_df[variable].value_counts()
        for category, count in counts.items():
            rows.append({
                "variable": variable,
                "category": category,
                "count": int(count),
                "percent": round((count / total_participants) * 100, 1),
            })
    return pd.DataFrame(rows)


def analyze_binary_summary(
    binary_df: pd.DataFrame,
    families: dict[str, list[str]],
) -> pd.DataFrame:
    frames = []
    for family_name, survey_ids in families.items():
        rows = [
            evaluate_binary_survey(binary_df, family_name, survey_id)
            for survey_id in survey_ids
        ]
        family_df = pd.DataFrame(rows)
        family_df["q10_p_holm"] = compute_holm_adjusted_p(family_df["q10_p_raw"])
        family_df["comp_p_holm"] = compute_holm_adjusted_p(family_df["comp_p_raw"])
        frames.append(family_df)
    return pd.concat(frames, ignore_index=True)


def analyze_binary_constructs(
    binary_df: pd.DataFrame,
    families: dict[str, list[str]],
) -> pd.DataFrame:
    frames = []
    for family_name, survey_ids in families.items():
        for survey_id in survey_ids:
            survey_df = binary_df[binary_df["survey_id"] == survey_id]
            device = survey_df["fixed_device"].iloc[0]
            rows = [
                evaluate_binary_construct(survey_df, family_name, survey_id, device, construct)
                for construct in CONSTRUCT_ORDER
            ]
            construct_df = pd.DataFrame(rows)
            construct_df["p_holm"] = compute_holm_adjusted_p(construct_df["p_raw"])
            frames.append(construct_df)
    return pd.concat(frames, ignore_index=True)


def analyze_binary_dissociation(
    binary_df: pd.DataFrame,
    families: dict[str, list[str]],
) -> pd.DataFrame:
    frames = []
    for family_name, survey_ids in families.items():
        rows = [
            evaluate_binary_dissociation(binary_df, family_name, survey_id)
            for survey_id in survey_ids
        ]
        dissociation_df = pd.DataFrame(rows)
        dissociation_df["p_holm"] = compute_holm_adjusted_p(dissociation_df["p_raw"])
        frames.append(dissociation_df)
    return pd.concat(frames, ignore_index=True)


def analyze_binary_moderation(
    binary_df: pd.DataFrame,
    families: dict[str, list[str]],
) -> pd.DataFrame:
    rows = []
    for family_name, survey_ids in families.items():
        q10_matrix = (
            binary_df[(binary_df["survey_id"].isin(survey_ids)) & (binary_df["question_id"] == "Q10")]
            .pivot(index="participant_id", columns="survey_id", values="chose_b")[survey_ids]
        )
        cochran_result = cochrans_q(q10_matrix)

        composite_matrix = (
            binary_df[binary_df["survey_id"].isin(survey_ids)]
            .groupby(["participant_id", "survey_id"])["chose_b"]
            .mean()
            .unstack()[survey_ids]
        )
        friedman_stat, friedman_p = stats.friedmanchisquare(
            *[composite_matrix[survey_id] for survey_id in survey_ids]
        )

        rows.append({
            "family": family_name,
            "cochran_q": round(float(cochran_result.statistic), 2),
            "cochran_p": float(cochran_result.pvalue),
            "comp_friedman_chi2": round(float(friedman_stat), 2),
            "comp_friedman_p": float(friedman_p),
        })
    return pd.DataFrame(rows)


def analyze_binary_subgroups(
    binary_df: pd.DataFrame,
    families: dict[str, list[str]],
    subgroup_specs: list[tuple[str, str, str]] = SUBGROUP_SPECS,
) -> pd.DataFrame:
    frames = []
    for family_name, survey_ids in families.items():
        for group_column, level_1, level_2 in subgroup_specs:
            rows = [
                evaluate_binary_subgroup(binary_df, family_name, survey_id, group_column, level_1, level_2)
                for survey_id in survey_ids
            ]
            subgroup_df = pd.DataFrame(rows)
            subgroup_df["q10_fisher_p_holm"] = compute_holm_adjusted_p(subgroup_df["q10_fisher_p_raw"])
            subgroup_df["comp_mwu_p_holm"] = compute_holm_adjusted_p(subgroup_df["comp_mwu_p_raw"])
            frames.append(subgroup_df)
    return pd.concat(frames, ignore_index=True)


def analyze_binary_sensitivity(
    binary_df: pd.DataFrame,
    families: dict[str, list[str]],
) -> pd.DataFrame:
    frames = []
    for family_name, survey_ids in families.items():
        rows = [
            evaluate_binary_sensitivity(binary_df, family_name, survey_id)
            for survey_id in survey_ids
        ]
        family_df = pd.DataFrame(rows)
        family_df["q10_p_holm"] = compute_holm_adjusted_p(family_df["q10_p_raw"])
        family_df["comp_p_holm"] = compute_holm_adjusted_p(family_df["comp_p_raw"])
        frames.append(family_df)
    return pd.concat(frames, ignore_index=True)


def analyze_ranking_summary(
    ranking_df: pd.DataFrame,
    survey_ids: list[str],
    exclude_straight_liners: bool = False,
) -> pd.DataFrame:
    rows = [
        evaluate_ranking_survey(ranking_df, survey_id, exclude_straight_liners)
        for survey_id in survey_ids
    ]
    summary_df = pd.DataFrame(rows)
    summary_df["q10_p_holm"] = compute_holm_adjusted_p(summary_df["q10_p_raw"])
    summary_df["comp_p_holm"] = compute_holm_adjusted_p(summary_df["comp_p_raw"])
    return summary_df


def analyze_ranking_posthoc(
    ranking_df: pd.DataFrame,
    survey_ids: list[str],
) -> pd.DataFrame:
    frames = []
    for survey_id in survey_ids:
        survey_df = ranking_df[ranking_df["survey_id"] == survey_id]
        q10_pivot, composite_pivot = pivot_ranking_tables(survey_df)
        for level_name, pivot_table in [("Q10", q10_pivot), ("Composite", composite_pivot)]:
            rows = [
                evaluate_ranking_pair(survey_id, level_name, pivot_table, first_device, second_device)
                for first_device, second_device in DEVICE_PAIRS
            ]
            posthoc_df = pd.DataFrame(rows)
            posthoc_df["p_holm"] = compute_holm_adjusted_p(posthoc_df["p_raw"])
            frames.append(posthoc_df)
    return pd.concat(frames, ignore_index=True)


def analyze_ranking_constructs(
    ranking_df: pd.DataFrame,
    survey_ids: list[str],
) -> pd.DataFrame:
    frames = []
    for survey_id in survey_ids:
        survey_df = ranking_df[ranking_df["survey_id"] == survey_id]
        n_participants = survey_df["participant_id"].nunique()
        rows = [
            evaluate_ranking_construct(survey_df, survey_id, n_participants, construct)
            for construct in CONSTRUCT_ORDER
        ]
        construct_df = pd.DataFrame(rows)
        construct_df["p_friedman_holm"] = compute_holm_adjusted_p(construct_df["p_friedman_raw"])
        construct_df["p_pc_hmd_holm"] = compute_holm_adjusted_p(construct_df["p_pc_hmd_raw"])
        frames.append(construct_df)
    return pd.concat(frames, ignore_index=True)


def evaluate_binary_survey(
    binary_df: pd.DataFrame,
    family_name: str,
    survey_id: str,
) -> dict:
    option_a, option_b = BINARY_SURVEY_PAIRS[survey_id]
    survey_df = binary_df[binary_df["survey_id"] == survey_id]
    device = survey_df["fixed_device"].iloc[0]

    q10_df = survey_df[survey_df["question_id"] == "Q10"]
    total_n = len(q10_df)
    count_b = int(q10_df["chose_b"].sum())
    count_a = total_n - count_b
    proportion_b = count_b / total_n
    ci_low, ci_high = proportion_confint(count_b, total_n, alpha=0.05, method="wilson")
    q10_p_raw = float(stats.binomtest(count_b, total_n, p=0.5, alternative="two-sided").pvalue)
    odds_b, odds_low, odds_high = compute_preference_odds(count_b, count_a)

    composite_means = survey_df.groupby("participant_id")["chose_b"].mean()
    wilcoxon_w, comp_p_raw, rank_biserial, n_nonzero = compute_wilcoxon_signed_rank(composite_means - 0.5)

    return {
        "family": family_name,
        "survey_id": survey_id,
        "device": device,
        "option_a": option_a,
        "option_b": option_b,
        "q10_k_a": count_a,
        "q10_k_b": count_b,
        "q10_pct_b": round(proportion_b * 100, 1),
        "q10_ci_low": round(ci_low * 100, 1),
        "q10_ci_high": round(ci_high * 100, 1),
        "q10_odds_b": round(odds_b, 2),
        "q10_odds_low": round(odds_low, 2),
        "q10_odds_high": round(odds_high, 2),
        "q10_cohen_g": round(abs(proportion_b - 0.5), 3),
        "q10_p_raw": q10_p_raw,
        "comp_mean_pct_b": round(composite_means.mean() * 100, 1),
        "comp_sd_pct": round(composite_means.std(ddof=1) * 100, 1),
        "comp_median_pct_b": round(composite_means.median() * 100, 1),
        "comp_iqr_pct": round((composite_means.quantile(0.75) - composite_means.quantile(0.25)) * 100, 1),
        "comp_n_nonzero": n_nonzero,
        "comp_wilcoxon_w": round(wilcoxon_w, 1),
        "comp_r_rb": round(rank_biserial, 3),
        "comp_p_raw": comp_p_raw,
    }


def evaluate_binary_construct(
    survey_df: pd.DataFrame,
    family_name: str,
    survey_id: str,
    device: str,
    construct: str,
) -> dict:
    construct_df = survey_df[survey_df["construct"] == construct]
    participant_means = construct_df.groupby("participant_id")["chose_b"].mean()
    if construct_df["question_id"].nunique() == 1:
        p_raw = float(stats.binomtest(int(construct_df["chose_b"].sum()), len(construct_df), p=0.5).pvalue)
    else:
        _, p_raw, _, _ = compute_wilcoxon_signed_rank(participant_means - 0.5)

    return {
        "family": family_name,
        "survey_id": survey_id,
        "device": device,
        "construct": construct,
        "mean_pct_b": round(participant_means.mean() * 100, 1),
        "p_raw": p_raw,
    }


def evaluate_binary_dissociation(
    binary_df: pd.DataFrame,
    family_name: str,
    survey_id: str,
) -> dict:
    option_a, option_b = BINARY_SURVEY_PAIRS[survey_id]
    survey_df = binary_df[binary_df["survey_id"] == survey_id]
    device = survey_df["fixed_device"].iloc[0]

    perceptual_means = survey_df[survey_df["question_id"].isin(PERCEPTUAL_ITEMS)].groupby("participant_id")["chose_b"].mean()
    ergonomic_means = survey_df[survey_df["question_id"].isin(ERGONOMIC_ITEMS)].groupby("participant_id")["chose_b"].mean()
    wilcoxon_w, p_raw, rank_biserial, _ = compute_wilcoxon_signed_rank(perceptual_means - ergonomic_means)

    return {
        "family": family_name,
        "survey_id": survey_id,
        "device": device,
        "option_a": option_a,
        "option_b": option_b,
        "perceptual_pct_b": round(perceptual_means.mean() * 100, 1),
        "ergonomic_pct_b": round(ergonomic_means.mean() * 100, 1),
        "delta_pp": round((perceptual_means.mean() - ergonomic_means.mean()) * 100, 1) + 0.0,
        "wilcoxon_w": round(wilcoxon_w, 1),
        "r_rb": round(rank_biserial, 3),
        "p_raw": p_raw,
    }


def evaluate_binary_subgroup(
    binary_df: pd.DataFrame,
    family_name: str,
    survey_id: str,
    group_column: str,
    level_1: str,
    level_2: str,
) -> dict:
    survey_df = binary_df[binary_df["survey_id"] == survey_id]
    device = survey_df["fixed_device"].iloc[0]
    q10_df = survey_df[survey_df["question_id"] == "Q10"]
    contingency = pd.crosstab(q10_df[group_column], q10_df["chose_b"]).reindex(
        index=[level_1, level_2], columns=[0, 1], fill_value=0
    )
    _, p_fisher = stats.fisher_exact(contingency)

    composite_df = survey_df.groupby(["participant_id", group_column])["chose_b"].mean().reset_index()
    scores_1 = composite_df[composite_df[group_column] == level_1]["chose_b"]
    scores_2 = composite_df[composite_df[group_column] == level_2]["chose_b"]
    if len(scores_1) == 0 or len(scores_2) == 0:
        p_mwu = 1.0
    else:
        _, p_mwu = stats.mannwhitneyu(scores_1, scores_2, alternative="two-sided")

    return {
        "family": family_name,
        "subgroup": group_column,
        "survey_id": survey_id,
        "device": device,
        "level_1": level_1,
        "level_2": level_2,
        "level_1_mean_pct_b": round(scores_1.mean() * 100, 1) if len(scores_1) > 0 else np.nan,
        "level_2_mean_pct_b": round(scores_2.mean() * 100, 1) if len(scores_2) > 0 else np.nan,
        "q10_fisher_p_raw": float(p_fisher),
        "comp_mwu_p_raw": float(p_mwu),
    }


def evaluate_binary_sensitivity(
    binary_df: pd.DataFrame,
    family_name: str,
    survey_id: str,
) -> dict:
    survey_df = binary_df[binary_df["survey_id"] == survey_id]
    device = survey_df["fixed_device"].iloc[0]
    discriminating_df = survey_df[survey_df["is_straight_liner"] == "No"]
    n_discriminating = discriminating_df["participant_id"].nunique()
    if n_discriminating == 0:
        return {
            "family": family_name,
            "survey_id": survey_id,
            "device": device,
            "n_discriminating": 0,
            "q10_pct_b": np.nan,
            "q10_p_raw": 1.0,
            "comp_mean_pct_b": np.nan,
            "comp_r_rb": 0.0,
            "comp_p_raw": 1.0,
        }

    q10_df = discriminating_df[discriminating_df["question_id"] == "Q10"]
    count_b = int(q10_df["chose_b"].sum())
    q10_p_raw = float(stats.binomtest(count_b, n_discriminating, p=0.5).pvalue)
    composite_means = discriminating_df.groupby("participant_id")["chose_b"].mean()
    _, comp_p_raw, rank_biserial, _ = compute_wilcoxon_signed_rank(composite_means - 0.5)

    return {
        "family": family_name,
        "survey_id": survey_id,
        "device": device,
        "n_discriminating": n_discriminating,
        "q10_pct_b": round((count_b / n_discriminating) * 100, 1),
        "q10_p_raw": q10_p_raw,
        "comp_mean_pct_b": round(composite_means.mean() * 100, 1),
        "comp_r_rb": round(rank_biserial, 3),
        "comp_p_raw": comp_p_raw,
    }


def evaluate_ranking_survey(
    ranking_df: pd.DataFrame,
    survey_id: str,
    exclude_straight_liners: bool,
) -> dict:
    survey_df = ranking_df[ranking_df["survey_id"] == survey_id]
    if exclude_straight_liners:
        survey_df = survey_df[survey_df["is_straight_liner"] == "No"]
    condition = survey_df["condition_label"].iloc[0]
    n_participants = survey_df["participant_id"].nunique()
    q10_pivot, composite_pivot = pivot_ranking_tables(survey_df)

    chi2_q10, p_q10 = stats.friedmanchisquare(*[q10_pivot[device] for device in DEVICES])
    kendall_w_q10 = float(chi2_q10 / (n_participants * (len(DEVICES) - 1)))
    q10_orders = [row.sort_values().index.tolist() for _, row in q10_pivot.iterrows()]
    plackett_luce_q10 = compute_plackett_luce(q10_orders)

    chi2_comp, p_comp = stats.friedmanchisquare(*[composite_pivot[device] for device in DEVICES])
    kendall_w_comp = float(chi2_comp / (n_participants * (len(DEVICES) - 1)))

    return {
        "survey_id": survey_id,
        "condition": condition,
        "n": n_participants,
        "q10_rank_mobile": round(q10_pivot["Mobile"].mean(), 2),
        "q10_rank_pc": round(q10_pivot["PC"].mean(), 2),
        "q10_rank_hmd": round(q10_pivot["HMD"].mean(), 2),
        "q10_pl_mobile": round(plackett_luce_q10["Mobile"], 3),
        "q10_pl_pc": round(plackett_luce_q10["PC"], 3),
        "q10_pl_hmd": round(plackett_luce_q10["HMD"], 3),
        "q10_chi2": round(float(chi2_q10), 2),
        "q10_kendall_w": round(kendall_w_q10, 3),
        "q10_p_raw": float(p_q10),
        "comp_rank_mobile": round(composite_pivot["Mobile"].mean(), 2),
        "comp_rank_pc": round(composite_pivot["PC"].mean(), 2),
        "comp_rank_hmd": round(composite_pivot["HMD"].mean(), 2),
        "comp_chi2": round(float(chi2_comp), 2),
        "comp_kendall_w": round(kendall_w_comp, 3),
        "comp_p_raw": float(p_comp),
    }


def evaluate_ranking_pair(
    survey_id: str,
    level_name: str,
    pivot_table: pd.DataFrame,
    first_device: str,
    second_device: str,
) -> dict:
    differences = pivot_table[first_device] - pivot_table[second_device]
    wilcoxon_w, p_raw, rank_biserial, n_nonzero = compute_wilcoxon_signed_rank(differences)
    return {
        "survey_id": survey_id,
        "level": level_name,
        "pair": f"{first_device} vs. {second_device}",
        "mean_diff": round(float(differences.mean()), 2),
        "wilcoxon_w": round(wilcoxon_w, 1),
        "r_rb": round(rank_biserial, 3),
        "n_nonzero": n_nonzero,
        "p_raw": p_raw,
    }


def evaluate_ranking_construct(
    survey_df: pd.DataFrame,
    survey_id: str,
    n_participants: int,
    construct: str,
) -> dict:
    construct_pivot = (
        survey_df[survey_df["construct"] == construct]
        .groupby(["participant_id", "device"])["rank_position"]
        .mean()
        .unstack()[DEVICES]
    )
    chi2_construct, p_friedman_raw = stats.friedmanchisquare(*[construct_pivot[device] for device in DEVICES])
    _, p_pc_hmd_raw, r_pc_hmd, _ = compute_wilcoxon_signed_rank(construct_pivot["PC"] - construct_pivot["HMD"])
    return {
        "survey_id": survey_id,
        "construct": construct,
        "rank_mobile": round(construct_pivot["Mobile"].mean(), 2),
        "rank_pc": round(construct_pivot["PC"].mean(), 2),
        "rank_hmd": round(construct_pivot["HMD"].mean(), 2),
        "kendall_w": round(float(chi2_construct / (n_participants * (len(DEVICES) - 1))), 3),
        "p_friedman_raw": float(p_friedman_raw),
        "r_pc_hmd": round(r_pc_hmd, 3),
        "p_pc_hmd_raw": float(p_pc_hmd_raw),
    }


def pivot_ranking_tables(survey_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    q10_pivot = survey_df[survey_df["question_id"] == "Q10"].pivot(
        index="participant_id", columns="device", values="rank_position"
    )[DEVICES]
    composite_pivot = survey_df.groupby(["participant_id", "device"])["rank_position"].mean().unstack()[DEVICES]
    return q10_pivot, composite_pivot


def compute_preference_odds(count_b: int, count_a: int) -> tuple[float, float, float]:
    eff_b, eff_a = (count_b + 0.5, count_a + 0.5) if (count_b == 0 or count_a == 0) else (float(count_b), float(count_a))
    odds_b = eff_b / eff_a
    se_log = np.sqrt(1.0 / eff_b + 1.0 / eff_a)
    odds_low = float(np.exp(np.log(odds_b) - 1.96 * se_log))
    odds_high = float(np.exp(np.log(odds_b) + 1.96 * se_log))
    return odds_b, odds_low, odds_high


def compute_holm_adjusted_p(p_values: pd.Series) -> np.ndarray:
    return multipletests(p_values, method="holm")[1]


def compute_wilcoxon_signed_rank(differences: pd.Series) -> tuple[float, float, float, int]:
    nonzero = differences[differences != 0]
    if len(nonzero) == 0:
        return 0.0, 1.0, 0.0, 0
    result = stats.wilcoxon(nonzero, alternative="two-sided", method="approx")
    ranks = stats.rankdata(np.abs(nonzero))
    rank_biserial = float((ranks[nonzero > 0].sum() - ranks[nonzero < 0].sum()) / ranks.sum())
    return float(result.statistic), float(result.pvalue), rank_biserial, int(len(nonzero))


def compute_plackett_luce(
    rankings: list[list[str]],
    items: list[str] = DEVICES,
    max_iter: int = 500,
    tol: float = 1e-9,
) -> dict[str, float]:
    index_map = {item: idx for idx, item in enumerate(items)}
    gamma = np.ones(len(items), dtype=float)
    wins = np.zeros(len(items), dtype=float)

    for order in rankings:
        for item in order[:-1]:
            wins[index_map[item]] += 1.0

    for _ in range(max_iter):
        denom = np.zeros(len(items), dtype=float)
        for order in rankings:
            indices = [index_map[item] for item in order]
            for pos in range(len(indices) - 1):
                remaining = indices[pos:]
                total_gamma = gamma[remaining].sum()
                for idx in remaining:
                    denom[idx] += 1.0 / total_gamma

        updated = np.where(denom > 0, wins / denom, 0.0)
        total_updated = updated.sum()
        if total_updated == 0:
            raise ValueError("Plackett-Luce normalization failed: zero total worth")
        updated /= total_updated
        if np.max(np.abs(updated - gamma)) < tol:
            gamma = updated
            break
        gamma = updated

    return {item: float(gamma[idx]) for idx, item in enumerate(items)}