# -*- coding: utf-8 -*-
"""UV-Vis spectroscopy data loading for multiple spectrometer types."""

from pathlib import Path
from typing import Tuple
from enum import Enum

import pandas as pd
import matplotlib.pyplot as plt



class SpectrometerType(Enum):
    """Supported spectrometer types."""
    TEC5 = "tec5"
    UNKNOWN = "Unknown"


class Tec5Parser:
    """Parser for TEC5 spectrometer data files."""
    
    def can_parse(self, file_path: Path) -> bool:
        """Check if file is TEC5 format by looking for 'Date_Time' header."""
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                return "Date_Time" in f.readline()
        except Exception:
            return False

    def parse(self, file_path: Path) -> pd.DataFrame:
        """Parse TEC5 tab-separated file into DataFrame with Time and Abs columns."""
        df = pd.read_csv(file_path, sep="\t", encoding="utf-8")
        
        # Find columns
        time_col = next(c for c in df.columns if "date_time" in c.lower())
        abs_col = next(c for c in df.columns if "absorbance" in c.lower())
        
        # Extract time and convert to seconds
        times = df[time_col].str.split().str[1]
        td = pd.to_timedelta(times, errors="coerce")
        seconds = td.dt.total_seconds()
        seconds = seconds - seconds.min()
        
        # Build result
        result = pd.DataFrame({
            "Time": seconds,
            "Abs": pd.to_numeric(df[abs_col], errors="coerce")
        })
        
        return result.dropna().sort_values("Time").reset_index(drop=True)


class DataLoader:
    """Loads spectrometer data using available parsers."""
    
    def __init__(self):
        self.parsers = [Tec5Parser()]

    def load(self, file_path: Path) -> Tuple[pd.DataFrame, SpectrometerType]:
        """Load and parse a spectrometer data file."""
        file_path = Path(file_path)
        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")
        
        for parser in self.parsers:
            if parser.can_parse(file_path):
                return parser.parse(file_path), SpectrometerType.TEC5
        
        raise ValueError(f"No parser found for {file_path}")


# Convenience functions
_loader = DataLoader()

def load_raw_data(path: Path) -> Tuple[pd.DataFrame, str]:
    """Load raw spectrometer data."""
    df, spec_type = _loader.load(path)
    df["Time"] = df["Time"] - df["Time"].min()
    return df

def list_txt_files(directory: Path) -> list[str]:
    """List all .txt files in a directory."""
    return sorted(f.name for f in Path(directory).glob("*.txt"))

def plot(x, y, title=None, save_path=None, show=True, **kwargs):
    """Plot absorbance vs time."""
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(x, y, linewidth=2, **kwargs)
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Absorbance")
    if title:
        ax.set_title(title)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)