"""User profiles: which kind of user asked, so the answer can be written for them.

The profile is decided once per experiment, from the query, and saved as
<experiment_dir>/user_profile.json; components that adapt to it read it from there
(today: answer_summarization, which uses the profile's own answer prompt).

Where to change what:
    default_profiles.json  the shipped profiles (override: SYSTEM_SETTINGS/user_profiles.json)
    profiles.py            the profile format, loading, saving
    default_prompts/       the detection instructions ('user_profiles/detect')
    detection.py           the deciders (OpenAI Decisions API, any LLM) and the rules
    store.py               user_profile.json in the experiment folder
"""
from .detection import (
    DECISIONS_MODEL,
    Choice,
    Decider,
    DecisionsAPIDecider,
    LLMDecider,
    default_detection,
    detect_profile,
    given_profile,
)
from .profiles import (
    SHIPPED_PROFILES,
    ProfileError,
    ProfileSet,
    UserProfile,
    load_profiles,
    profiles_source,
    reset_profiles,
    save_profiles,
)
from .prompts import DETECT_PROMPT
from .schemas import ProfileDetection
from .store import PROFILE_FILE, load_experiment_profile, save_experiment_profile

__all__ = [
    "DECISIONS_MODEL", "Choice", "Decider", "DecisionsAPIDecider", "LLMDecider", "default_detection",
    "detect_profile", "given_profile", "SHIPPED_PROFILES", "ProfileError", "ProfileSet", "UserProfile",
    "load_profiles", "profiles_source", "reset_profiles", "save_profiles", "DETECT_PROMPT", "ProfileDetection",
    "PROFILE_FILE", "load_experiment_profile", "save_experiment_profile",
]
