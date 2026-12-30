"""Loading, validating and repairing saved calibration profiles.

Excerpt from a larger project.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict


CALIBRATION_PATH = Path(__file__).resolve().parent / "calibration.json"
DEFAULT_PROFILE_NAME = "default"
DEFAULT_OPEN = 7.0
DEFAULT_SQUINT = 2.5
DEFAULT_BRIGHTNESS = 60
DEFAULT_FONT_SIZE = 24
MIN_FONT_SIZE = 18
MAX_FONT_SIZE = 72


def _default_config() -> Dict[str, object]:
    return {
        "active_profile": DEFAULT_PROFILE_NAME,
        "profiles": {
            DEFAULT_PROFILE_NAME: {
                "open": DEFAULT_OPEN,
                "squint": DEFAULT_SQUINT,
                "comfort": {
                    "brightness": DEFAULT_BRIGHTNESS,
                    "font_size": DEFAULT_FONT_SIZE,
                },
            }
        },
    }


def _sanitize_profile(profile: Dict[str, object]) -> Dict[str, object]:
    open_val = float(profile.get("open", DEFAULT_OPEN))
    squint_val = float(profile.get("squint", DEFAULT_SQUINT))
    if open_val <= squint_val:
        open_val = squint_val + 1.0

    sanitized: Dict[str, object] = {"open": open_val, "squint": squint_val}

    comfort = profile.get("comfort")
    if isinstance(comfort, dict):
        brightness = int(max(10, min(100, comfort.get("brightness", DEFAULT_BRIGHTNESS))))
        font_size = int(max(MIN_FONT_SIZE, min(MAX_FONT_SIZE, comfort.get("font_size", DEFAULT_FONT_SIZE))))
        sanitized["comfort"] = {"brightness": brightness, "font_size": font_size}

    return sanitized


def _sanitize_config(raw: Dict[str, object]) -> Dict[str, object]:
    config = _default_config()
    if not isinstance(raw, dict):
        return config

    profiles = raw.get("profiles")
    if isinstance(profiles, dict) and profiles:
        sanitized_profiles: Dict[str, Dict[str, object]] = {}
        for name, data in profiles.items():
            if isinstance(name, str) and isinstance(data, dict):
                sanitized_profiles[name] = _sanitize_profile(data)
        if sanitized_profiles:
            config["profiles"] = sanitized_profiles
    elif "open" in raw and "squint" in raw:
        config["profiles"][DEFAULT_PROFILE_NAME] = _sanitize_profile(raw)

    active_profile = raw.get("active_profile")
    if isinstance(active_profile, str) and active_profile in config["profiles"]:
        config["active_profile"] = active_profile
    else:
        config["active_profile"] = next(iter(config["profiles"]))

    return config


def _write_config_to_disk(config: Dict[str, object]) -> None:
    CALIBRATION_PATH.write_text(json.dumps(config, indent=2))


def read_calibration_config() -> Dict[str, object]:
    if not CALIBRATION_PATH.exists():
        config = _default_config()
        _write_config_to_disk(config)
        return config

    try:
        raw = json.loads(CALIBRATION_PATH.read_text())
    except Exception:
        raw = {}
    config = _sanitize_config(raw)
    if config != raw:
        _write_config_to_disk(config)
    return config


def write_calibration_config(config: Dict[str, object]) -> Dict[str, object]:
    sanitized = _sanitize_config(config if isinstance(config, dict) else {})
    _write_config_to_disk(sanitized)
    return sanitized


def map_range(value: float, in_min: float, in_max: float, out_min: float, out_max: float) -> float:
    if in_max <= in_min:
        return out_min
    value = max(min(value, in_max), in_min)
    ratio = (value - in_min) / (in_max - in_min)
    return out_min + ratio * (out_max - out_min)
