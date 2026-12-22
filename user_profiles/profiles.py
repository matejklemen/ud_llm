"""The user profiles: which kinds of users the system tells apart.

They are data, not code. The shipped set is default_profiles.json; to change it,
save your own as SYSTEM_SETTINGS/user_profiles.json (``save_profiles``), which
then replaces the shipped set completely. A profile is::

    {"name": "literal",                      # identifier, used in files and prompt names
     "label": "Literal user",                # for people (logs, the web interface)
     "description": "Explicitly asks ..."}   # what identifies it; the detector reads this

plus, for the whole set, ``default`` (the profile used when nothing else clearly
fits, or detection fails) and ``min_confidence`` (a non-default profile is only
chosen when the detector is at least this confident; with detectors that give no
confidence, its choice is taken as it is).

Adding a profile: add an entry here, and give it an answer prompt at
SYSTEM_SETTINGS/answer_summarization/profiles/<name>.txt (or ship one at
components/answer_summarization/default_prompts/profiles/<name>.txt). A profile
without its own answer prompt uses the main one, with a note in the log.
"""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Dict, List, Optional

from pydantic import BaseModel, Field, ValidationError, field_validator, model_validator

from system_settings import settings_dir

SHIPPED_PROFILES = Path(__file__).resolve().parent / "default_profiles.json"
SETTINGS_FILE = "user_profiles.json"


class ProfileError(ValueError):
    """The profile definitions are missing or invalid."""


class UserProfile(BaseModel):
    name: str = Field(pattern=r"^[a-z][a-z0-9_]*$", description="Identifier: lower case, digits, underscores.")
    label: str
    description: str = Field(min_length=1, description="What identifies this kind of user; shown to the detector.")


class ProfileSet(BaseModel):
    default: str
    min_confidence: float = Field(default=0.6, ge=0.0, le=1.0)
    profiles: List[UserProfile] = Field(min_length=2)

    @field_validator("profiles")
    @classmethod
    def _unique(cls, profiles: List[UserProfile]) -> List[UserProfile]:
        names = [p.name for p in profiles]
        doubled = sorted({n for n in names if names.count(n) > 1})
        if doubled:
            raise ValueError(f"profile names must be unique; repeated: {doubled}")
        return profiles

    @model_validator(mode="after")
    def _default_exists(self) -> "ProfileSet":
        if self.default not in self.names():
            raise ValueError(f"the default profile '{self.default}' is not among the profiles {self.names()}")
        return self

    def names(self) -> List[str]:
        return [p.name for p in self.profiles]

    def get(self, name: str) -> UserProfile:
        for p in self.profiles:
            if p.name == name:
                return p
        raise ProfileError(f"Unknown user profile '{name}'. Known: {self.names()}.")

    @property
    def default_profile(self) -> UserProfile:
        return self.get(self.default)


def settings_file() -> Path:
    return settings_dir() / SETTINGS_FILE


def profiles_source() -> Path:
    """The file the profiles are read from: the settings file if any, else the shipped one."""
    return settings_file() if settings_file().is_file() else SHIPPED_PROFILES


def load_profiles(path: Optional[os.PathLike] = None) -> ProfileSet:
    """The profile set from ``path``, else SYSTEM_SETTINGS/user_profiles.json, else
    the shipped default_profiles.json. Read on every call, so edits apply at once."""
    path = Path(path) if path is not None else profiles_source()
    try:
        return ProfileSet.model_validate(json.loads(path.read_text(encoding="utf-8")))
    except FileNotFoundError:
        raise ProfileError(f"User profile file '{path}' does not exist.") from None
    except (json.JSONDecodeError, ValidationError) as e:
        raise ProfileError(f"User profile file '{path}' is invalid: {e}") from None


def save_profiles(profiles: ProfileSet | Dict) -> Path:
    """Validate and save a profile set to SYSTEM_SETTINGS/user_profiles.json."""
    try:
        profile_set = profiles if isinstance(profiles, ProfileSet) else ProfileSet.model_validate(profiles)
    except ValidationError as e:
        raise ProfileError(f"Invalid user profiles: {e}") from None
    target = settings_file()
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=target.parent, delete=False, suffix=".tmp") as fh:
        fh.write(profile_set.model_dump_json(indent=4) + "\n")
    os.replace(fh.name, target)
    return target


def reset_profiles() -> bool:
    """Remove SYSTEM_SETTINGS/user_profiles.json (back to the shipped set)."""
    if settings_file().is_file():
        settings_file().unlink()
        return True
    return False
