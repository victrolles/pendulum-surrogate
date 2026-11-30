from pathlib import Path

from matplotlib.figure import Figure


MEDIA_DIR = Path("Media")


def save_figure(fig: Figure, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    print(f"Saved plot to {path.resolve()}")
