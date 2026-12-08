from pathlib import Path
import seaborn as sns

from src.config import DIR_FIGURES


def configure_plot_style() -> None:
    sns.set_theme(style="whitegrid")


def save_figure(fig, study_name: str, filename: str, dpi: int = 300) -> Path:
    target_dir = DIR_FIGURES / study_name
    target_dir.mkdir(parents=True, exist_ok=True)
    output_path = target_dir / f"{filename}.png"
    fig.savefig(output_path, format="png", dpi=dpi, bbox_inches="tight")
    return output_path


def format_sig_stars(p_value: float) -> str:
    if p_value < 0.001:
        return "***"
    if p_value < 0.01:
        return "**"
    if p_value < 0.05:
        return "*"
    return ""


def align_left_y_labels(fig, ax, pad_px: float = 8.0) -> None:
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    labels = ax.get_yticklabels()
    max_width_px = max(label.get_window_extent(renderer).width for label in labels)
    pad_pts = (max_width_px + pad_px) * 72.0 / fig.dpi
    ax.tick_params(axis="y", pad=pad_pts)
    for label in labels:
        label.set_horizontalalignment("left")
