"""Bounded retry for transient DrvFS delete-sharing conflicts with Windows readers."""
import time
from audio_utils import atomic_json_save as _save


def atomic_json_save(value, path):
    for attempt in range(20):
        try:
            return _save(value, path)
        except PermissionError:
            if attempt == 19:
                raise
            time.sleep(.025 * (attempt + 1))
