"""The profile of an experiment: <experiment_dir>/user_profile.json."""
from __future__ import annotations

import json
import os
from typing import Optional

from .schemas import ProfileDetection

PROFILE_FILE = "user_profile.json"


def profile_path(experiment_dir: str) -> str:
    return os.path.join(experiment_dir, PROFILE_FILE)


def load_experiment_profile(experiment_dir: Optional[str]) -> Optional[ProfileDetection]:
    """The saved profile of an experiment, or None if there is none."""
    if not experiment_dir or not os.path.isfile(profile_path(experiment_dir)):
        return None
    with open(profile_path(experiment_dir), encoding="utf-8") as fh:
        return ProfileDetection.model_validate(json.load(fh))


def save_experiment_profile(experiment_dir: str, detection: ProfileDetection) -> str:
    path = profile_path(experiment_dir)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(detection.model_dump(), fh, indent=4, ensure_ascii=False)
    return path
