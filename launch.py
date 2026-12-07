"""Launch the event setup screen, or open a supplied event configuration."""
import argparse
import json
from pathlib import Path


def check_runtime(parser):
    """Explain an inactive/incomplete environment before opening the GUI."""
    import importlib.util
    import os
    import sys

    missing = [name for name in ('numpy', 'scipy', 'astropy', 'sunpy', 'matplotlib', 'PyQt5')
               if importlib.util.find_spec(name) is None]
    if not missing:
        return
    root = Path(__file__).resolve().parent
    local_python = root / '.venv' / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')
    if local_python.is_file():
        activate = r'.\.venv\Scripts\Activate.ps1' if os.name == 'nt' else 'source .venv/bin/activate'
        instructions = ('From the project folder, run:\n  '+activate+'\n  python launch.py')
    else:
        instructions = ('Activate the environment created with environment.yml:\n'
                        '  conda activate CME-Forge\n  python launch.py\n'
                        'See README.md for installation instructions.')
    parser.exit(2, 'Missing required Python package(s): '+', '.join(missing)+'\n'
                'Python in use: '+sys.executable+'\n'
                'Packages belong to individual Python environments.\n'+instructions+'\n')


# Defaults for the event setup screen and the bundled example. All times are UTC.
# A view is a spacecraft/coronagraph combination; one spacecraft can appear repeatedly.
# In 'times', enter quoted dates in chronological order: 'YYYY-MM-DD HH:MM'.
# In 'views', add one dictionary per instrument, using these exact download codes:
#   Spacecraft code   Spacecraft                  Allowed 'coronagraph' codes
#   'STA'             STEREO-A (Ahead)            'COR1', 'COR2', 'HI1', 'HI2'
#   'STB'             STEREO-B (Behind)           'COR1', 'COR2', 'HI1', 'HI2'
#   'SOHO'            SOHO / LASCO                'C2', 'C3'
#   'PSP'             Parker Solar Probe          'WISPR-I', 'WISPR-O'
#   'SOLO'            Solar Orbiter               'METIS', 'SOLOHI'
#   'PROBA3'          Proba-3                     'ASPIICS'
# Older configurations may use 'HISTA'/'HISTB' with 'HI'; these mean STA/STB 'HI1'.
# Example: {'spacecraft': 'SOHO', 'coronagraph': 'C3'},
# To use C2 and C3 together, add separate 'SOHO' entries, one for each coronagraph.

EVENT = {
    'name': 'july12_2012',
    'times': [
        '2012-07-12 17:54',
        # '2012-07-12 18:24',
        # '2012-07-12 18:54',
    ],
    'views': [
        {'spacecraft': 'STA', 'coronagraph': 'COR2'},
        {'spacecraft': 'STB', 'coronagraph': 'COR2'},
        # {'spacecraft': 'SOHO', 'coronagraph': 'C2'},
        # {'spacecraft': 'SOHO', 'coronagraph': 'C3'},
        # Images download automatically. To select the nearest local FITS image:
        # {'spacecraft': 'SOHO', 'coronagraph': 'C3',
        #  'image_folder': '/path/to/C3_fits/'},
        # Subfolders are searched using FITS observation times, before AND after
        # each requested time. Use one instrument's folder per view; available
        # spacecraft/detector headers are checked to avoid mixing instruments.
        # The same folder supplies the image nearest the requested background time,
        # restricted to exposures before the selected target image.
        # Optional: 'background_folder': '/path/to/background_fits/' for another folder.
        # Explicit files still work: 'image': '/path/to/image.fits' and
        # 'background_image': '/path/to/background.fits'. Paths may also use
        # '/path/to/C3_{time:%Y%m%d_%H%M%S}.fits' for an exact filename template.
        # Background mode 'raw' below skips subtraction.
        # Local FITS files need helioprojective WCS and observer metadata (see README).
    ],
    'background': {'mode': 'fixed', 'time': '2012-07-12 16:24'},
    # Alternatives: {'mode': 'running', 'minutes': 60} or {'mode': 'raw'}.
    'max_time_offset_minutes': 20,  # Show farther images with red time warnings; None disables warnings.
    'output_directory': None,  # None means sessions/<event name>/.
    'initial_parameters': None,  # None uses the example, saved fit, or neutral defaults.
}


def main():
    parser = argparse.ArgumentParser(description='Launch CME-Forge.')
    parser.add_argument('--config', type=Path, help='Use an explicit event configuration from a JSON file.')
    parser.add_argument('--setup', action='store_true', help='Edit the supplied event settings in the setup screen before opening observations.')
    parser.add_argument('--check-config', action='store_true', help='Validate and print the event schedule without opening the GUI or downloading images.')
    args = parser.parse_args()
    from src.event_config import parse_event
    from src.event_storage import recent_event_settings
    try:
        if args.config:
            settings = json.loads(args.config.read_text())
        else:
            settings = recent_event_settings() or EVENT
        event = parse_event(settings)
    except (OSError, ValueError, TypeError) as error:
        parser.error(str(error))
    if args.check_config:
        print(json.dumps(event.manifest(), indent=2))
        return
    check_runtime(parser)
    # Restore native plugin visibility before Qt scans for its platform backend.
    from src.qt_runtime import get_application
    app = get_application([])
    if args.config and not args.setup:
        from src.timeseries import run_event
        return run_event(event)
    from src.application import run_setup
    return run_setup(settings, app)


if __name__ == '__main__':
    import multiprocessing
    multiprocessing.freeze_support()
    main()
