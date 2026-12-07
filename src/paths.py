"""Locations independent of the current working directory."""
from pathlib import Path

SOURCE_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = SOURCE_ROOT.parent
CACHE_ROOT = PROJECT_ROOT / 'data' / 'cache'
MODEL_ROOT = PROJECT_ROOT / 'models'
SESSION_ROOT = PROJECT_ROOT / 'sessions'
EXAMPLE_ROOT = SOURCE_ROOT / 'examples' / 'july12_2012'


def cor1_checkpoint(override=None):
    default = MODEL_ROOT / 'cor1_fullfov_fluxflow_4x/best.pt'   # full calibrated field
    path = Path(override).expanduser() if override else default
    return path if path.is_absolute() else PROJECT_ROOT / path


def cor2_checkpoint(override=None):
    default = MODEL_ROOT / 'cor2_fullfov_fluxflow_4x/best.pt'   # full calibrated field
    path = Path(override).expanduser() if override else default
    return path if path.is_absolute() else PROJECT_ROOT / path


def lasco_checkpoint(camera, override=None):
    path = Path(override).expanduser() if override else MODEL_ROOT / (camera.lower() + '_speed800_v1_joint') / 'best.pt'
    return path if path.is_absolute() else PROJECT_ROOT / path
