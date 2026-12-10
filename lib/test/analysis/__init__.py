"""Read a completed evaluation summary for experiment comparison."""

import json
from pathlib import Path


def load_summary(result_dir):
    """Return metrics.json, rejecting incomplete evaluation output."""
    summary = json.loads((Path(result_dir) / "metrics.json").read_text())
    if not isinstance(summary, dict) or "overall" not in summary or "protocol" not in summary:
        raise ValueError("Invalid QwenHSTrack evaluation summary")
    return summary


__all__ = ["load_summary"]
