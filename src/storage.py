from pathlib import Path
import pandas as pd

from src.config import (
    DIR_CSV_TIDY,
    DIR_STATS,
    FILE_PARTICIPANTS,
    FILE_CHOICES_BINARY,
    FILE_CHOICES_RANKING,
    BINARY_SURVEY_PAIRS,
)


def load_wave_1_datasets(tidy_dir: Path = DIR_CSV_TIDY) -> tuple[pd.DataFrame, pd.DataFrame]:
    participants_df = pd.read_csv(tidy_dir / FILE_PARTICIPANTS)
    binary_df = pd.read_csv(tidy_dir / FILE_CHOICES_BINARY)
    wave_1_binary = binary_df[binary_df["wave"] == "wave_1"].copy()
    wave_1_binary = attach_binary_choice_flag(wave_1_binary)
    return participants_df, wave_1_binary


def load_wave_2_datasets(study_name: str, tidy_dir: Path = DIR_CSV_TIDY) -> tuple[pd.DataFrame, pd.DataFrame]:
    binary_df = pd.read_csv(tidy_dir / FILE_CHOICES_BINARY)
    ranking_df = pd.read_csv(tidy_dir / FILE_CHOICES_RANKING)
    study_binary = binary_df[binary_df["study"] == study_name].copy()
    study_binary = attach_binary_choice_flag(study_binary)
    study_ranking = ranking_df[ranking_df["study"] == study_name].copy()
    return study_binary, study_ranking


def save_stats(dataframe: pd.DataFrame, study_name: str, filename: str) -> Path:
    target_dir = DIR_STATS / study_name
    target_dir.mkdir(parents=True, exist_ok=True)
    output_path = target_dir / f"{filename}.csv"
    dataframe.to_csv(output_path, index=False)
    return output_path


def attach_binary_choice_flag(binary_df: pd.DataFrame) -> pd.DataFrame:
    flagged_df = binary_df.copy()
    flagged_df["chose_b"] = flagged_df.apply(
        lambda row: int(row["chosen_dimension"] == BINARY_SURVEY_PAIRS[row["survey_id"]][1]),
        axis=1,
    )
    return flagged_df