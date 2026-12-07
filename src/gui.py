
from . import APP_NAME
from .shape_models import is_cone, model_kind, cone_parameters, configure_mode_labels
import argparse
import datetime as dt
import json
import os
import sys
from typing import List

import matplotlib
import numpy as np
from PyQt5 import QtCore, QtGui, QtWidgets
from PyQt5.QtWidgets import QLabel, QComboBox
from astropy import units
from astropy.coordinates import concatenate
from matplotlib import colors
from matplotlib.backends.backend_qt5agg import NavigationToolbar2QT
from matplotlib.figure import Figure
from matplotlib.gridspec import GridSpec
from sunpy import log
from sunpy.coordinates import get_horizons_coord
from sunpy.map import Map

from .geometry import gcs_mesh_sunpy, apex_radius
from .deformation import shape_coordinates, Deformation
from .deformation import validate_reference
from .utils.helioviewer import get_helioviewer_client
from .utils.widgets import SliderAndTextbox, PanelWheelFilter
from .utils.figure_page import FigurePage, PageZoomButton
from .utils.qt_canvas import FigureCanvas
from .utils.image_display import (DEFAULT_SETTINGS, ImageDisplayControl, difference_norm, fixed_norm, home_limits, use_norm,
                                  image_colormap)
from .tiered_gui import TieredPanel as UncertaintyPanel
from .uncertainty_gui import export_result
from .parameter_histograms import draw_parameter_histograms, seed_histogram_result
from .outline_uncertainty import PARAMETERS
from .paths import CACHE_ROOT, SESSION_ROOT
from .event_config import composite_cameras, image_modes, is_stereo_cor, is_stereo_cor_family

import wget
from datetime import datetime
import requests
from bs4 import BeautifulSoup
from pathlib import Path



matplotlib.use('Qt5Agg')

# Connect only when an image is actually requested (also permits offline tests).
hv = None

straight_vertices, front_vertices, circle_vertices = 10, 10, 20
TIME_WARNING_COLOR = '#c62828'
GCS_GUI_BOUNDS = dict(lat=(-90., 90.), lon=(0., 360.), tilt=(-90., 90.),
                      height=(1e-12, 70.), half_angle=(1e-6, 89.999999), kappa=(1e-12, 1.))

# disable sunpy warnings
log.setLevel('ERROR')

# Some extra function
def download_HI(date, observatory, include_background=True):

    user_datetime = date
    print("Observatory", observatory)

    # Some Functions
    def yyyymmdd(dt) : return f"{dt.year:04d}{dt.month:02d}{dt.day:02d}"

    def hhMMss(dt) : return f"{dt.hour:02d}{dt.minute:02d}{dt.second:02d}"

    def gettotsec(hh,mm,ss) : return hh*3600+mm*60+ss

    def getnearbyfilename(fnames,userdt):
        sz = len(fnames)
        dif_totsec = [0]*sz
        hh = [0]*sz
        mm = [0]*sz
        ss = [0]*sz
        usr_totsec = gettotsec(user_datetime.hour,user_datetime.minute,user_datetime.second)
        for i in range(sz):
            items   = fnames[i].split('_')
            hh[i]     = int(items[1][0:2])
            mm[i]     = int(items[1][2:4])
            ss[i]     = int(items[1][4:6])
            dif_totsec[i] = abs(usr_totsec -gettotsec(hh[i],mm[i],ss[i]))
        min_value = min(dif_totsec)
        min_index= dif_totsec.index(min_value)
        return fnames[min_index],min_index

    if observatory == 'STEREO_A':
        url = f'https://stereo-ssc.nascom.nasa.gov/data/ins_data/secchi/secchi_hi/L2_11_25/a/img/hi_1/{yyyymmdd(user_datetime)}'
    else:
        url = f'https://stereo-ssc.nascom.nasa.gov/data/ins_data/secchi/secchi_hi/L2_11_25/b/img/hi_1/{yyyymmdd(user_datetime)}'

    print("Url",url)
    ext = 'fts'

    def listFD(url, ext=''):

        response = requests.get(url, timeout=60)
        response.raise_for_status()
        page = response.text
        soup = BeautifulSoup(page, 'html.parser')
        return [node.get('href') for node in soup.find_all('a') if node.get('href').endswith(ext)]

    avail_filenames = listFD(url, ext)


    HI_filename, HI_fileindex = getnearbyfilename(avail_filenames,user_datetime)
    print("HI_filename, HI_fileindex",HI_filename, HI_fileindex)

    HIbase_filename = avail_filenames[HI_fileindex-1] if include_background else HI_filename
    print("HI_filename",HI_filename)
    print("HI base filename",HIbase_filename)

    # Define the directory and ensure it exists
    fits_data_dir = str(CACHE_ROOT)
    os.makedirs(fits_data_dir, exist_ok=True)

    # Construct the full paths for the files in the fits_data directory
    HI_file_path = os.path.join(fits_data_dir, HI_filename)
    HIbase_file_path = os.path.join(fits_data_dir, HIbase_filename)

    # Check if HI file is already downloaded. If so, skip download. If not, download in local directory.
    if os.path.isfile(HI_file_path):
        print(f"HI File already exists in fits_data directory - [{HI_file_path}]")
        HIfile = HI_file_path
    else:
        print("HI File doesn't exist. Downloading ...")
        HIfile = wget.download(f'{url}/{HI_filename}', out=HI_file_path)
        print("HI File downloaded")

    if not include_background:
        return HIfile

    # Check if HI base file is already downloaded. If so, skip download. If not, download in local directory.
    if os.path.isfile(HIbase_file_path):
        print(f"HI Base File already exists in fits_data directory - [{HIbase_file_path}]")
        HIbasefile = HIbase_file_path
    else:
        print("HI Base File doesn't exist. Downloading ...")
        HIbasefile = wget.download(f'{url}/{HIbase_filename}', out=HIbase_file_path)
        print("HI Base File downloaded")

    return HIfile,HIbasefile

def download_Cor2_beacon(date, observatory, include_background=True):

    user_datetime = date
    print("Observatory", observatory)

    # Some Functions
    def yyyymmdd(dt) : return f"{dt.year:04d}{dt.month:02d}{dt.day:02d}"

    def hhMMss(dt) : return f"{dt.hour:02d}{dt.minute:02d}{dt.second:02d}"

    def gettotsec(hh,mm,ss) : return hh*3600+mm*60+ss

    def getnearbyfilename(fnames,userdt,base=False):
        sz = len(fnames)
        dif_totsec = [0]*sz
        hh = [0]*sz
        mm = [0]*sz
        ss = [0]*sz
        usr_totsec = gettotsec(userdt.hour,userdt.minute,userdt.second)
        for i in range(sz):
            items   = fnames[i].split('_')
            hh[i]     = int(items[1][0:2])
            mm[i]     = int(items[1][2:4])
            ss[i]     = int(items[1][4:6])
            dif_totsec[i] = abs(usr_totsec -gettotsec(hh[i],mm[i],ss[i]))
        min_value = min(dif_totsec)
        min_index= dif_totsec.index(min_value)

        # Check if the minimum time difference is more than 10 minutes (600 seconds)
        if min_value > 600 and not base:
            raise ValueError(f"Closest filename couldn't be found within 10 minutes of {userdt}.")

        return fnames[min_index],min_index

    if observatory == 'STEREO_A':
        url = f'https://stereo-ssc.nascom.nasa.gov/data/beacon/ahead/secchi/img/cor2/{yyyymmdd(user_datetime)}'
    else:
        url = f'https://stereo-ssc.nascom.nasa.gov/data/beacon/behind/secchi/img/cor2/{yyyymmdd(user_datetime)}'

    print("Url",url)
    ext = 'fts'

    def listFD(url, ext=''):

        response = requests.get(url, timeout=60)
        response.raise_for_status()
        page = response.text
        soup = BeautifulSoup(page, 'html.parser')
        return [node.get('href') for node in soup.find_all('a') if node.get('href').endswith(ext)]

    avail_filenames = listFD(url, ext)


    Cor2beacon_filename, Cor2beacon_fileindex = getnearbyfilename(avail_filenames,user_datetime, not include_background)

    base_time = user_datetime - dt.timedelta(hours=1)
    print("Time",user_datetime)
    print("Base time",base_time)
    Cor2beaconbase_filename = getnearbyfilename(avail_filenames,base_time, True)[0] if include_background else Cor2beacon_filename

    # Cor2beaconbase_filename = avail_filenames[Cor2beacon_fileindex-2]
    print("Cor2beacon_filename",Cor2beacon_filename)
    print("Cor2beacon base filename",Cor2beaconbase_filename)

    # Define the directory and ensure it exists
    fits_data_dir = str(CACHE_ROOT)
    os.makedirs(fits_data_dir, exist_ok=True)

    # Construct the full paths for the files in the fits_data directory
    Cor2beacon_file_path = os.path.join(fits_data_dir, Cor2beacon_filename)
    Cor2beaconbase_file_path = os.path.join(fits_data_dir, Cor2beaconbase_filename)

    # Check if Cor2beacon file is already downloaded. If so, skip download. If not, download in local directory.
    if os.path.isfile(Cor2beacon_file_path):
        print(f"Cor2beacon File already exists in fits_data directory - [{Cor2beacon_file_path}]")
        Cor2beaconfile = Cor2beacon_file_path
    else:
        print("Cor2beacon File doesn't exist. Downloading ...")
        Cor2beaconfile = wget.download(f'{url}/{Cor2beacon_filename}', out=Cor2beacon_file_path)
        print("Cor2beacon File downloaded")

    if not include_background:
        return Cor2beaconfile

    # Check if Cor2beacon base file is already downloaded. If so, skip download. If not, download in local directory.
    if os.path.isfile(Cor2beaconbase_file_path):
        print(f"Cor2beacon Base File already exists in fits_data directory - [{Cor2beaconbase_file_path}]")
        Cor2beaconbasefile = Cor2beaconbase_file_path
    else:
        print("Cor2beacon Base File doesn't exist. Downloading ...")
        Cor2beaconbasefile = wget.download(f'{url}/{Cor2beaconbase_filename}', out=Cor2beaconbase_file_path)
        print("Cor2beacon Base File downloaded")

    return Cor2beaconfile,Cor2beaconbasefile


import os
import sys
from datetime import datetime

def find_local_Cor2_files(date, observatory, fits_data_dir=None):
    if fits_data_dir is None:
        fits_data_dir = str(CACHE_ROOT)
    user_datetime = date
    print("Observatory", observatory)

    # Helper Functions
    def yyyymmdd(dt): return f"{dt.year:04d}{dt.month:02d}{dt.day:02d}"

    def hhMMss(dt): return f"{dt.hour:02d}{dt.minute:02d}{dt.second:02d}"

    def gettotsec(hh, mm, ss): return hh*3600 + mm*60 + ss

    def getnearbyfilename(fnames, userdt, base=False):
        sz = len(fnames)
        dif_totsec = [0] * sz
        hh = [0] * sz
        mm = [0] * sz
        ss = [0] * sz
        usr_totsec = gettotsec(userdt.hour, userdt.minute, userdt.second)
        for i in range(sz):
            items = fnames[i].split('_')
            date_part = items[0]
            time_part = items[1]
            file_date = datetime.strptime(date_part, "%Y%m%d")
            if file_date.date() == userdt.date():
                hh[i] = int(time_part[0:2])
                mm[i] = int(time_part[2:4])
                ss[i] = int(time_part[4:6])
                dif_totsec[i] = abs(usr_totsec - gettotsec(hh[i], mm[i], ss[i]))
            else:
                dif_totsec[i] = float('inf')
        min_value = min(dif_totsec)
        min_index = dif_totsec.index(min_value)

        # Check if the minimum time difference is more than 10 minutes (600 seconds)
        if min_value > 600 and not base:
            sys.exit(f"Error: Closest filename couldn't be found within 10 minutes of {userdt}.")

        return fnames[min_index], min_index

    if not os.path.exists(fits_data_dir):
        sys.exit(f"Error: Directory {fits_data_dir} does not exist.")

    # List all .fts files in the directory for the given observatory
    avail_filenames = [f for f in os.listdir(fits_data_dir) if f.endswith('.fts') and f'd7c2{observatory[-1]}' in f]

    # Sort the filenames
    avail_filenames.sort()

    if observatory not in ['STEREO_A', 'STEREO_B']:
        sys.exit("Error: Observatory must be 'STEREO_A' or 'STEREO_B'.")

    Cor2beacon_filename, Cor2beacon_fileindex = getnearbyfilename(avail_filenames, user_datetime)

    # Cor2beaconbase_filename = avail_filenames[Cor2beacon_fileindex - 1]

    base_time = user_datetime - dt.timedelta(hours=1)
    print("Time", user_datetime)
    print("Base time", base_time)
    Cor2beaconbase_filename, Cor2beaconbase_fileindex = getnearbyfilename(avail_filenames, base_time, True)

    print("Cor2beacon_filename", Cor2beacon_filename)
    print("Cor2beacon base filename", Cor2beaconbase_filename)

    # Construct the full paths for the files in the fits_data directory
    Cor2beacon_file_path = os.path.join(fits_data_dir, Cor2beacon_filename)
    Cor2beaconbase_file_path = os.path.join(fits_data_dir, Cor2beaconbase_filename)

    # Check if Cor2beacon file exists
    if not os.path.isfile(Cor2beacon_file_path):
        sys.exit(f"Error: Cor2beacon file does not exist in fits_data directory - [{Cor2beacon_file_path}]")

    # Check if Cor2beacon base file exists
    if not os.path.isfile(Cor2beaconbase_file_path):
        sys.exit(f"Error: Cor2beacon base file does not exist in fits_data directory - [{Cor2beaconbase_file_path}]")

    return Cor2beacon_file_path, Cor2beaconbase_file_path


def running_difference(a, b):
    a_data = (a.data - np.mean(a.data)) / np.std(a.data)
    b_data = (b.data - np.mean(b.data)) / np.std(b.data)
    diff = ((b_data) - (a_data))
    return Map(diff, b.meta)

def running_difference_COR2beacon(a, b):
    a_data = (a.data - np.mean(a.data)) / np.std(a.data)
    b_data = (b.data - np.mean(b.data)) / np.std(b.data)
    diff = ((b_data) - (a_data))
    return Map(diff, b.meta)

def running_difference_HI(a, b):
    return Map(np.log(b.data * 1.0 - a.data * 1.0), b.meta)


def load_image(spacecraft: str, detector: str, date: dt.datetime, runndiff: bool):
    if spacecraft == 'STA':
        observatory = 'STEREO_A'
        instrument = 'SECCHI'
        if detector not in ['COR1', 'COR2', 'COR2beacon']:
            raise ValueError(f'unknown detector {detector} for spacecraft {spacecraft}.')
    elif spacecraft == 'STB':
        observatory = 'STEREO_B'
        instrument = 'SECCHI'
        if detector not in ['COR1', 'COR2', 'COR2beacon']:
            raise ValueError(f'unknown detector {detector} for spacecraft {spacecraft}.')
    elif spacecraft == 'SOHO':
        observatory = 'SOHO'
        instrument = 'LASCO'
        if detector not in ['C2', 'C3']:
            raise ValueError(f'unknown detector {detector} for spacecraft {spacecraft}.')
    elif spacecraft == 'HISTA':
        observatory = 'STEREO_A'
        instrument = 'SECCHI'
        if detector not in ['HI']:
            raise ValueError(f'unknown detector {detector} for spacecraft {spacecraft}.')
    elif spacecraft == 'HISTB':
        observatory = 'STEREO_B'
        instrument = 'SECCHI'
        if detector not in ['HI']:
            raise ValueError(f'unknown detector {detector} for spacecraft {spacecraft}.')
    else:
        raise ValueError(f'unknown spacecraft: {spacecraft}')

    # Code added to download HI data
    if detector == 'HI':
        f1 = download_HI(date, observatory) #it downloads both file and base file as list
        if runndiff:
            return running_difference_HI(Map(f1[1]),Map(f1[0]))
        else:
            return Map(f1[1])
    elif detector == 'COR2beacon':
        f1 = download_Cor2_beacon(date, observatory)
        # f1 = find_local_Cor2_files(date, observatory)
        if runndiff:
            return running_difference_COR2beacon(Map(f1[1]),Map(f1[0]))
        else:
            return Map(f1[1])
    else:
        f = download_helioviewer(date, observatory, instrument, detector)
    if runndiff:
        f2 = download_helioviewer(date - dt.timedelta(hours=1), observatory, instrument, detector)
        return running_difference(f2, f)
    else:
        return f


def lasco_pointing_note(observation):
    """Short title note when a LASCO source used an extended pointing rule (see lasco.pointing_policy)."""
    flags, gap, items = set(), 0., set()
    for key in ('lower', 'upper', 'reference'):
        source = observation.get(key) or {}
        calibration = source.get('calibration') or {}
        pointing = (calibration.get('astrometry') or {}).get('pointing') or {}
        flags.update(pointing.get('quality_flags') or ())
        gap = max(gap, (pointing.get('long_gap_interpolation') or {}).get('seconds', 0.))
        items.update(note.get('item') for note in calibration.get('provisional') or ())
    notes = []
    if 'BEYOND_NRL_LAST_DAY' in flags:
        notes.append('Pointing past NRL LAST_DAY')
    if gap:
        notes.append('{:.1f} h pointing gap interpolated'.format(gap / 3600))
    # Quicklook files matched to their definitive exposure rows are identical to definitive data.
    estimates = [label for item, label in (('clock', 'clock ±2.4 min'), ('pointing', 'header pointing'),
                                           ('exposure_factor_and_bias', 'exposure estimated')) if item in items]
    if estimates:
        notes.append('PROVISIONAL: ' + ', '.join((['quicklook'] if 'quicklook_time' in items else []) + estimates))
    elif 'quicklook_time' in items:
        notes.append('Quicklook data')
    return ' · '.join(notes)


def download_helioviewer(date, observatory, instrument, detector):
    global hv
    if hv is None:
        hv = get_helioviewer_client()
    cache = CACHE_ROOT
    cache.mkdir(parents=True, exist_ok=True)
    file = hv.download_jp2(date, directory=str(cache), observatory=observatory, instrument=instrument, detector=detector)
    from .image_runtime import prepare_jpeg2000
    prepare_jpeg2000()
    f = Map(file)

    if observatory == 'SOHO':
       # add observer location information:
       soho = get_horizons_coord('SOHO', f.date)
       f.meta['HGLN_OBS'] = soho.lon.to('deg').value
       f.meta['HGLT_OBS'] = soho.lat.to('deg').value
       f.meta['DSUN_OBS'] = soho.radius.to('m').value

    return f


def save_params(params,date):
    # Create the directory if it does not exist
    (SESSION_ROOT / 'manual').mkdir(parents=True, exist_ok=True)
    # Define the filenames using pathlib
    # In date string, replace the : with -
    date_out = date.strftime('%Y-%m-%d %H-%M')
    filename1 = SESSION_ROOT / 'manual' / f'gcs_params{date_out}.json'
    filename2 = SESSION_ROOT / 'manual' / 'gcs_params.json'
    with open(filename1, 'w') as file:
        json.dump(params, file)
    with open(filename2, 'w') as file:
        json.dump(params, file)


def load_params(date):
    date_out = date.strftime('%Y-%m-%d %H-%M')
    filename1 = SESSION_ROOT / 'manual' / f'gcs_params{date_out}.json'
    filename = SESSION_ROOT / 'manual' / 'gcs_params.json'
    if os.path.exists(filename1):
        with open(filename1) as file:
            return json.load(file)
    elif os.path.exists(filename):
        with open(filename) as file:
            return json.load(file)

    else:
        # start with default values
        return {
            'half_angle': 25,
            'height': 10,
            'kappa': 0.25,
            'lat': 0,
            'lon': 0,
            'tilt': 0
        }


class NavigationToolbar(NavigationToolbar2QT):
    """Navigate coronagraph images whose pixel grids can change in place."""
    mode_changed = QtCore.pyqtSignal()

    def __init__(self, canvas, gui, *, coordinates):
        super().__init__(canvas, gui, coordinates=coordinates)
        self.gui = gui

    def home(self, *args):
        observations = self.gui._observations or [None]*len(self.gui._images)
        for image, axes, observation in zip(self.gui._images, self.gui._axes, observations):
            limits = home_limits(image, observation)
            axes.set_xlim(limits['xlim'])
            axes.set_ylim(limits['ylim'])
        self.gui._registered_image_view = None
        self.push_current()
        self.canvas.draw_idle()

    def reset_history(self):
        """Start history from the current viewport when image grids change."""
        self.update()
        self.push_current()

    def pan(self, *args):
        super().pan(*args)
        self.mode_changed.emit()

    def zoom(self, *args):
        super().zoom(*args)
        self.mode_changed.emit()


class GCSGui(QtWidgets.QMainWindow):
    def __init__(self, date: dt.datetime, spacecraft: List[str], runndiff: bool = False,
            detector_stereo: str = 'COR2', detector_soho='C2', detector_histereo ='HI',
            view_detectors=None, images=None, initial_parameters=None, observations=None):
        super().__init__()
        self._setting_gcs_parameters = False
        self._panel_wheel_filter = PanelWheelFilter(self)
        self.setWindowTitle(APP_NAME)
        # Qt 5's macOS font kerning can hide spaces after punctuation.
        font = self.font()
        font.setKerning(False)
        self.setFont(font)
        if not spacecraft:
            raise ValueError('Choose at least one observation view.')
        self._spacecraft = list(spacecraft)
        self._view_detectors = list(view_detectors) if view_detectors is not None else [
            detector_stereo if sc in ('STA', 'STB') else detector_soho if sc == 'SOHO' else detector_histereo
            for sc in spacecraft]
        if len(self._view_detectors) != len(self._spacecraft):
            raise ValueError('Each view needs its own coronagraph.')
        self._view_labels = ['{} / {}'.format(sc, detector) for sc, detector in zip(self._spacecraft, self._view_detectors)]
        self._provided_images = list(images) if images is not None else None
        if self._provided_images is not None and len(self._provided_images) != len(self._spacecraft):
            raise ValueError('Each observation view needs an image.')
        self._observations = list(observations) if observations is not None else None
        if self._observations is not None and len(self._observations) != len(self._spacecraft):
            raise ValueError('Each observation view needs its own timing information.')
        self._model_kind = model_kind(initial_parameters or {})
        self._initial_parameters = initial_parameters
        self._date = date
        self._runndiff = runndiff
        self._detector_stereo = detector_stereo
        self._detector_soho = detector_soho
        self._detector_histereo = detector_histereo

        self._root = QtWidgets.QWidget()
        self.setCentralWidget(self._root)
        self._mainlayout = QtWidgets.QHBoxLayout(self._root)

        self._figure = Figure(figsize=(5 * len(spacecraft), 5))
        canvas = FigureCanvas(self._figure)
        self._histogram_figure = Figure(figsize=(10, 7))
        histogram_canvas = FigureCanvas(self._histogram_figure)
        self._histogram_result = None
        self._displayed_histogram_result = None
        self._ensemble_histogram_data = None
        self._histogram_context_ensemble = False
        self._histogram_dirty = False
        draw_parameter_histograms(self._histogram_figure)
        self._figure_pages = [FigurePage(canvas)]
        self._histogram_page = FigurePage(histogram_canvas)
        histogram_panel = self.histogram_dialog = QtWidgets.QDialog(self)
        histogram_panel.setWindowTitle('Ensemble histogram')
        histogram_panel.resize(1000, 720)
        histogram_layout = QtWidgets.QVBoxLayout(histogram_panel)
        self.histogram_source = QComboBox(histogram_panel)
        # Retain the old saved-state key without displaying a source selector.
        self.histogram_source.addItem('GCS ensemble', 'original')
        self.histogram_source.hide()
        histogram_layout.addWidget(self._histogram_page, 1)
        histogram_actions = QtWidgets.QHBoxLayout()
        histogram_actions.addWidget(PageZoomButton(self._histogram_page))
        histogram_actions.addStretch(1)
        self.histogram_save_button = QtWidgets.QPushButton('Save image…')
        self.histogram_save_button.clicked.connect(self.save_histogram_image)
        histogram_actions.addWidget(self.histogram_save_button)
        histogram_close = QtWidgets.QPushButton('Close')
        histogram_close.clicked.connect(histogram_panel.hide)
        histogram_actions.addWidget(histogram_close)
        histogram_layout.addLayout(histogram_actions)
        self._histogram_refresh_timer = QtCore.QTimer(self)
        self._histogram_refresh_timer.setSingleShot(True)
        self._histogram_refresh_timer.setInterval(500)
        self._histogram_refresh_timer.timeout.connect(self.refresh_parameter_histograms)
        self.histogram_source.currentIndexChanged.connect(self.refresh_parameter_histograms)
        from .shape_histogram_gui import ShapeHistogramControls
        self._shape_histograms = ShapeHistogramControls(self, histogram_layout)
        self._figure_tabs = QtWidgets.QTabWidget()
        self._figure_tabs.addTab(self._figure_pages[0], 'Coronagraphs')
        self._figure_container = QtWidgets.QWidget()
        figure_layout = QtWidgets.QVBoxLayout(self._figure_container)
        figure_layout.setContentsMargins(0, 0, 0, 0)
        figure_layout.addWidget(self._figure_tabs, 1)
        self._mainlayout.addWidget(self._figure_container, stretch=5)
        # Keep Matplotlib's rectangle-zoom controller without showing its toolbar.
        self._figure_toolbars = [NavigationToolbar(canvas, self, coordinates=False)]
        self._figure_toolbars[0].hide()
        self._image_zoom_button = QtWidgets.QPushButton('Image zoom')
        self._image_zoom_button.setCheckable(True)
        self._image_zoom_button.setToolTip('Toggle rectangle zoom for an individual coronagraph. Drag with the left button to zoom in; right-drag to zoom out.')
        self._image_zoom_button.clicked.connect(self._figure_toolbars[0].zoom)
        self._figure_toolbars[0].mode_changed.connect(self.sync_image_zoom)
        self._reset_image_zoom_button = QtWidgets.QPushButton()
        self._reset_image_zoom_button.setIcon(self._figure_toolbars[0]._actions['home'].icon())
        self._reset_image_zoom_button.setFixedWidth(32)
        self._reset_image_zoom_button.setAccessibleName('Reset image zoom')
        self._reset_image_zoom_button.setToolTip('Reset image zoom: restore the full coronagraph images. Whole-page zoom is unchanged.')
        self._reset_image_zoom_button.clicked.connect(self._figure_toolbars[0].home)
        self._page_zoom_button = PageZoomButton(self._figure_pages[0])
        self._zoom_controls = QtWidgets.QWidget()
        zoom_layout = QtWidgets.QHBoxLayout(self._zoom_controls)
        zoom_layout.setContentsMargins(0, 0, 0, 0)
        zoom_layout.setSpacing(6)
        zoom_layout.addWidget(self._image_zoom_button)
        zoom_layout.addWidget(self._reset_image_zoom_button)
        zoom_layout.addWidget(self._page_zoom_button)
        self._page_zoom_shortcuts = []
        for key, method in ((QtGui.QKeySequence.ZoomIn, 'zoom_in'),
                            (QtGui.QKeySequence.ZoomOut, 'zoom_out'), ('Ctrl+0', 'fit_page')):
            shortcut = QtWidgets.QShortcut(QtGui.QKeySequence(key), self)
            shortcut.activated.connect(lambda method=method: getattr(
                self._figure_pages[self._figure_tabs.currentIndex()], method)())
            self._page_zoom_shortcuts.append(shortcut)
        self._figure_tabs.currentChanged.connect(self.activate_figure_tab)
        self.activate_figure_tab(0)
        self._image_controls = []

        self.create_widgets(date)

        self.make_plot()
        self.create_image_controls()
        from .view_controls import ViewControls
        self._view_controls = ViewControls(self)
        from .deform_gui import DeformationPanel
        self._deformation = DeformationPanel(self)
        from .ensemble_gui import EnsemblePanel
        self._ensemble = EnsemblePanel(self)
        from .workspace_controls import WorkspaceControls
        self._workspace_controls = WorkspaceControls(self)
        self._control_navigation.rebuild()
        configure_mode_labels(self)
        self.show()

    def create_image_controls(self):
        controls = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(controls)
        views = self.frame.views if hasattr(self, 'frame') else ()
        # Merged C2+C3 / COR1+COR2 views count as both of their cameras.
        cameras = {camera for view in views
                   for camera in composite_cameras(view.spacecraft, view.coronagraph) or (view.coronagraph,)}
        camera = 'COR1 and COR2' if {'COR1', 'COR2'} <= cameras else 'COR1' if 'COR1' in cameras else 'COR2'
        note = QtWidgets.QLabel(camera + (' keep' if camera == 'COR1 and COR2' else ' keeps') + ' separate Science and Beacon settings.')
        note.setWordWrap(True)
        layout.addWidget(note)
        if any(composite_cameras(view.spacecraft, view.coronagraph) for view in views):
            merged = QtWidgets.QLabel('Merged panels have brightness and contrast for each camera.')
            merged.setWordWrap(True)
            layout.addWidget(merged)
        for index, (label, artist) in enumerate(zip(self._view_labels, self._image_artists)):
            mode = None
            if hasattr(self, 'frame'):
                view = self.frame.views[index]
                if is_stereo_cor_family(view.spacecraft, view.coronagraph):
                    mode = view.image_mode
            cameras = None
            if hasattr(self, 'frame'):
                view = self.frame.views[index]
                cameras = composite_cameras(view.spacecraft, view.coronagraph)
            control = ImageDisplayControl('{}. {}'.format(index + 1, label), artist, self._figure.canvas,
                                          mode=mode, cameras=cameras)
            self._image_controls.append(control)
            layout.addWidget(control)
        layout.addStretch(1)
        self._image_tab = QtWidgets.QScrollArea()
        self._image_tab.setWidgetResizable(True)
        self._image_tab.setFrameShape(QtWidgets.QFrame.NoFrame)
        self._image_tab.setWidget(controls)

    def image_display_settings(self):
        return [control.saved_settings() for control in self._image_controls]

    def restore_image_display(self, settings):
        if settings is None:
            settings = [DEFAULT_SETTINGS] * len(self._image_controls)
        if not isinstance(settings, list) or len(settings) != len(self._image_controls):
            raise ValueError('Image display settings must match the observation views.')
        for values in settings:
            ImageDisplayControl.validate_saved_settings(values)
        for control, values in zip(self._image_controls, settings):
            control.restore_settings(values)

    def sync_image_zoom(self):
        self._image_zoom_button.setChecked(bool(self._figure_toolbars[0].mode))

    def activate_figure_tab(self, index):
        self._page_zoom_button.set_page(self._figure_pages[index])
        self._image_zoom_button.setVisible(index == 0)
        self._reset_image_zoom_button.setVisible(index == 0)
        if index != 0 and self._figure_toolbars[0].mode:
            self._figure_toolbars[0].zoom()
        if index == 0 and hasattr(self, '_uncertainty'):
            self._uncertainty.flush_preview()

    def show_ensemble_histogram(self):
        self._uncertainty.flush_live_histograms()
        self.refresh_parameter_histograms()
        self.histogram_dialog.show()
        self.histogram_dialog.raise_()
        self.histogram_dialog.activateWindow()

    def save_histogram_image(self, checked=False):
        if self._shape_histograms.is_shape():
            self._shape_histograms.refresh()
            if not self._shape_histograms.ready():
                return False
        filename, _ = QtWidgets.QFileDialog.getSaveFileName(
            self.histogram_dialog, 'Save ensemble histogram',
            str(getattr(self, 'session_folder', Path.cwd())/'ensemble_histogram.png'), 'PNG image (*.png)')
        if not filename:
            return False
        path = Path(filename)
        if not path.suffix:
            path = path.with_suffix('.png')
        try:
            self.refresh_parameter_histograms()
            if self._shape_histograms.is_shape() and not self._shape_histograms.ready():
                return False
            self._histogram_figure.savefig(str(path), dpi=150, bbox_inches='tight')
        except (OSError, ValueError) as error:
            QtWidgets.QMessageBox.warning(self.histogram_dialog, 'Cannot save histogram', str(error))
            return False
        return True

    def update_parameter_histograms(self, result=None):
        self._histogram_result = result
        if result is not None:
            self._histogram_context_ensemble = False
        self.queue_parameter_histograms()

    def clear_ensemble_histograms(self):
        self._ensemble_histogram_data = None
        self._histogram_context_ensemble = False
        self.queue_parameter_histograms()

    def set_ensemble_histograms(self, seeds, members, source=None, running=False, stale=False, activate=True):
        # Display snapshots omit deformation arrays, residuals and projections.
        import copy
        self._ensemble_histogram_data = dict(seeds=copy.deepcopy(seeds),
            members=copy.deepcopy([{key: row[key] for key in
                ('member_id', 'parameters', 'verification', 'compatible', 'status') if key in row}
                for row in members]),
            reference=copy.deepcopy((source or {}).get('config', {}).get('reference')),
            running=bool(running), stale=bool(stale))
        if activate:
            self._histogram_context_ensemble = True
        self.queue_parameter_histograms()

    def queue_parameter_histograms(self):
        self._histogram_dirty = True
        if self._histogram_figure.canvas.isVisible() and not self._histogram_refresh_timer.isActive():
            self._histogram_refresh_timer.start()

    def parameter_histogram_payload(self):
        data = self._ensemble_histogram_data
        if data is not None and self._histogram_context_ensemble:
            return seed_histogram_result(data['seeds'], data['reference'])
        return dict(self._histogram_result, histogram_kind='original') if self._histogram_result is not None else None

    def refresh_parameter_histograms(self, *unused):
        self._histogram_refresh_timer.stop()
        if hasattr(self, '_shape_histograms') and self._shape_histograms.is_shape():
            self._shape_histograms.refresh()
            self._histogram_dirty = False
            return
        try:
            result = self.parameter_histogram_payload()
        except (ValueError, TypeError, KeyError) as error:
            status = 'Cannot display parameter histograms: '+str(error)
            result = dict(accepted=[], offsets=[], empty_message=status)
        self._displayed_histogram_result = result
        self._histogram_dirty = False
        draw_parameter_histograms(self._histogram_figure, result)
        self._histogram_figure.canvas.draw_idle()

    def save_search_figures(self, destination):
        self._uncertainty.complete_overlay_preview()
        self._figure.savefig(str(destination / 'outline_overlays.png'), dpi=150)
        # This export belongs to the uncertainty search.
        figure = Figure(figsize=(10, 7))
        original = self._uncertainty.result or self._histogram_result
        draw_parameter_histograms(figure, dict(original, histogram_kind='original') if original is not None else None)
        figure.savefig(str(destination / 'accepted_parameter_histograms.png'), dpi=150)
        figure.clear()

    def create_widgets(self,date: dt.datetime):
        self._date = date
        print('Date=',date)
        params = self.validate_gcs_parameters(self._initial_parameters.copy() if self._initial_parameters is not None else load_params(date))
        self._s_half_angle = SliderAndTextbox('Half opening angle ψ [°]' if self._model_kind == 'cone' else 'Half-angle, \u03B1 [°]', *GCS_GUI_BOUNDS['half_angle'], params['half_angle'], display_decimals=2)
        self._s_height = SliderAndTextbox('Axial height [RSun]' if self._model_kind == 'cone' else 'Apex height [RSun]', *GCS_GUI_BOUNDS['height'], params['height'], display_decimals=2)
        self._s_kappa = SliderAndTextbox('Aspect ratio, \u03BA', *( (0., 1.) if self._model_kind == 'cone' else GCS_GUI_BOUNDS['kappa']), params['kappa'], resolution=0.01, display_decimals=2)
        self._s_lat = SliderAndTextbox('Latitude [°]', -90, 90, params['lat'], display_decimals=2)
        self._s_lon = SliderAndTextbox('Stonyhurst longitude [°]', 0, 360, params['lon'], display_decimals=2)
        self._s_tilt = SliderAndTextbox('Tilt [°]', -90, 90, params['tilt'], display_decimals=2)
        sliders = self._s_half_angle, self._s_height, self._s_kappa, self._s_lat, self._s_lon, self._s_tilt

        layout = QtWidgets.QVBoxLayout()
        layout.setSpacing(6)
        for slider in sliders:
            if self._model_kind == 'cone' and slider in (self._s_tilt, self._s_kappa):
                slider.hide()
            layout.addWidget(slider)
            slider.valueChanged.connect(self._manual_gcs_changed)
        self._gcs_validity_note = QLabel()
        self._gcs_validity_note.setWordWrap(True)
        layout.addWidget(self._gcs_validity_note)
        self._update_kappa_limit(adjust=False)

        # The View menu owns the visible rendering-style controls.
        # add labels for useful quantities
        self._l_radius = QLabel()
        layout.addWidget(self._l_radius)

        b_save = QtWidgets.QPushButton('Save Session')
        b_save.clicked.connect(self.save)
        layout.addWidget(b_save)
        layout.addStretch(1)
        self._manual_save = b_save
        tabs = QtWidgets.QTabWidget()
        tabs.setMinimumWidth(360)
        tabs.setMaximumWidth(440)
        manual_controls = QtWidgets.QWidget()
        manual_controls.setLayout(layout)
        # Let the window shrink below the full control height; every control
        # remains reachable by scrolling on smaller screens.
        manual_tab = QtWidgets.QScrollArea()
        manual_tab.setWidgetResizable(True)
        manual_tab.setFrameShape(QtWidgets.QFrame.NoFrame)
        manual_tab.setWidget(manual_controls)
        outline_tab = QtWidgets.QWidget()
        outline_layout = QtWidgets.QVBoxLayout(outline_tab)
        self._uncertainty = UncertaintyPanel(self, outline_layout)
        from .reference_fit_gui import ReferenceFitPanel
        self._reference_fit = ReferenceFitPanel(self)
        self._figure_toolbars[0].mode_changed.connect(self._uncertainty.navigation_mode_changed)
        self._figure_tabs.currentChanged.connect(
            lambda index: self._uncertainty.stop_editing() if index != 0 else None)
        uncertainty_tab = QtWidgets.QWidget()
        uncertainty_layout = QtWidgets.QVBoxLayout(uncertainty_tab)
        uncertainty_layout.setContentsMargins(6, 6, 6, 6)
        uncertainty_layout.setSpacing(4)
        settings = QtWidgets.QWidget()
        settings_layout = QtWidgets.QVBoxLayout(settings)
        settings_layout.setContentsMargins(0, 0, 0, 0)
        settings_layout.setSpacing(6)
        for control in (self._uncertainty.range_control, self._uncertainty.allowance_control,
                        self._uncertainty.cpu_control):
            settings_layout.addWidget(control)
            control.show()
        settings_layout.addStretch(1)
        settings_scroll = QtWidgets.QScrollArea()
        settings_scroll.setWidgetResizable(True)
        settings_scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        settings_scroll.setWidget(settings)
        uncertainty_layout.addWidget(settings_scroll, stretch=1)
        # Actions and progress stay visible even if a small screen needs scrolling.
        actions = QtWidgets.QHBoxLayout()
        actions.addWidget(self._uncertainty.run_button, stretch=2)
        self._uncertainty.run_button.show()
        search_save = QtWidgets.QPushButton('Save Session')
        search_save.setToolTip('Save the manual fit, outlines and current search results.')
        search_save.clicked.connect(self.save)
        actions.addWidget(search_save, stretch=1)
        uncertainty_layout.addLayout(actions)
        uncertainty_layout.addWidget(self._uncertainty.clear_ensemble_button)
        uncertainty_layout.addWidget(self._uncertainty.search_status)
        self._uncertainty.search_status.show()
        self._uncertainty.edit_controls.append(b_save)
        self._uncertainty.edit_controls.append(search_save)
        tabs.addTab(outline_tab, 'Draw Outline')
        tabs.addTab(manual_tab, 'Manual fit')
        tabs.addTab(uncertainty_tab, 'Uncertainty')
        tabs.setCurrentWidget(outline_tab)
        tabs.currentChanged.connect(
            lambda index: self._uncertainty.stop_editing() if index not in (0, 1) else None)
        from .utils.control_navigation import ControlNavigation
        self._control_container = QtWidgets.QWidget()
        control_layout = QtWidgets.QVBoxLayout(self._control_container)
        control_layout.setContentsMargins(0, 0, 0, 0)
        control_layout.setSpacing(0)
        self._control_navigation = ControlNavigation(tabs)
        control_layout.addWidget(self._control_navigation, 0, QtCore.Qt.AlignHCenter)
        control_layout.addWidget(tabs, stretch=1)
        self._mainlayout.addWidget(self._control_container, stretch=2)
        self._control_tabs = tabs
        self.showMaximized()

    def set_observation_title(self, ax, image, index, timing=None):
        sc, detector = self._spacecraft[index], self._view_detectors[index]
        title = '{}\n{} UTC'.format(self._view_labels[index], image.date.isot)
        if timing is None:
            timing = self._observations[index] if self._observations is not None else {}
        if timing.get('product_type') == 'generated_temporal_interpolation':
            title += '\nMODEL PREDICTION · {} → {}'.format(
                timing['lower']['time'][11:19], timing['upper']['time'][11:19])
        elif timing.get('components'):
            # Merged C2+C3 / COR1+COR2: built here so cached merged views get current wording.
            from .composite import title_lines
            title += ''.join('\n' + line for line in title_lines(timing))
        elif is_stereo_cor(sc, detector):
            source = timing.get('cor1_source') or timing.get('cor2_source')
            if source == 'enhanced_beacon':
                title += '\nENHANCED BEACON · MODEL ESTIMATE'
            elif source == 'enhanced_science':
                title += '\nENHANCED SCIENCE · MODEL ESTIMATE'
            elif source == 'beacon':
                title += '\nBeacon observed · base difference'
            elif source == 'science' and timing.get('background_time'):
                title += '\nScience observed · base difference'
            else:
                title += '\nScience observed'
        elif timing.get('mission_title'):
            title += '\n' + timing['mission_title']
        elif timing.get('image_mode'):
            title += '\n{} observed'.format(timing['image_mode'].capitalize())
        pointing = lasco_pointing_note(timing)
        if pointing:
            title += '\n' + pointing
        warnings = []
        if timing.get('interpolation_outside_time_limit'):
            warnings.append('Source {:.1f} min from target > {:g} min limit'.format(
                timing['interpolation_max_endpoint_offset_minutes'], timing['time_limit_minutes']))
        for flag, key, prefix in (('outside_time_limit', 'time_offset_minutes', ''),
                ('background_outside_time_limit', 'background_time_offset_minutes', 'Background: ')):
            if timing.get(flag):
                offset = timing[key]
                warnings.append('{}{:.1f} min {} > {:g} min limit'.format(
                    prefix, abs(offset), 'early' if offset < 0 else 'late', timing['time_limit_minutes']))
        if warnings:
            title += '\n' + '\n'.join(warnings)
        # Reserve an initial button-row height; the native controls adjust this
        # padding to their actual height rather than adding blank title lines.
        controlled = hasattr(self, 'frame') and image_modes(sc, detector)
        padding = dict(pad=28, y=1., verticalalignment='bottom') if controlled else {}
        if controlled and hasattr(self, '_lasco_temporal'):
            row = next((row for i, row in self._lasco_temporal.rows if i == index), None)
            if row is not None:
                padding['pad'] = self._lasco_temporal.title_padding(index)
        if warnings:
            ax.set_title(title, fontsize=9, color=TIME_WARNING_COLOR, fontweight='bold', **padding)
            ax.coords.frame.set_color(TIME_WARNING_COLOR)
            ax.coords.frame.set_linewidth(1.8)
        else:
            ax.set_title(title, fontsize=9, color='black', fontweight='normal', **padding)
            ax.coords.frame.set_color('black')
            ax.coords.frame.set_linewidth(1.)

    @staticmethod
    def hide_image_coordinates(axes):
        for coordinate in axes.coords:
            coordinate.set_ticks_visible(False)
            coordinate.set_ticklabel_visible(False)
            coordinate.set_axislabel('')
            coordinate.set_auto_axislabel(False)

    def make_plot(self):
        fig = self._figure
        spacecraft = self._spacecraft
        date = self._date
        runndiff = self._runndiff
        cols_max = min(3, len(spacecraft))
        rows_max = len(spacecraft) // cols_max + 1
        if (len(spacecraft) % cols_max) == 0:
            rows_max = rows_max - 1
        spec = GridSpec(ncols=cols_max, nrows=rows_max, figure=fig)

        axes = []
        images = []
        self._mesh_plots = []
        self._image_artists = []
        for i, (sc, detector) in enumerate(zip(spacecraft, self._view_detectors)):
            image = self._provided_images[i] if self._provided_images is not None else load_image(sc, detector, date, runndiff)
            images.append(image)
            #find remainder of i divided by 3
            col_here = i % cols_max
            #find quotient of i divided by 3
            row_here = i // cols_max
            ax = fig.add_subplot(spec[row_here, col_here], projection=image)
            self.set_observation_title(ax, image, i)

            axes.append(ax)
            timing = self._observations[i] if self._observations is not None else {}
            norm = fixed_norm(timing)
            if norm is None and (runndiff or timing.get('cor2_source') or timing.get('cor1_source')):
                if detector == 'HI':
                    norm = colors.Normalize(vmin=-0.5, vmax=0.5)
                else:
                    pixels = np.ma.array(image.data, mask=image.mask if image.mask is not None else False)
                    norm = difference_norm(pixels, timing, width=2 if detector == 'COR2beacon' else 4)
            artist = image.plot(axes=ax, annotate=False, cmap=image_colormap(timing), norm=norm)
            use_norm(artist, artist.norm)
            self._image_artists.append(artist)
            limits = home_limits(image, timing)
            ax.set_xlim(limits['xlim'])
            ax.set_ylim(limits['ylim'])
            self.hide_image_coordinates(ax)

        self._bg = fig.canvas.copy_from_bbox(fig.bbox)
        self._images = images
        self._axes = axes

        self.plot_mesh()

        fig.canvas.draw()
        fig.tight_layout()

    def plot_mesh(self):
        if self._setting_gcs_parameters:
            return
        fig = self._figure
        half_angle = np.radians(self._s_half_angle.val)
        height = self._s_height.val
        kappa = self._s_kappa.val
        lat = np.radians(self._s_lat.val)
        lon = np.radians(self._s_lon.val)
        tilt = np.radians(self._s_tilt.val)

        # calculate and show quantities
        if self._model_kind == 'cone':
            self._l_radius.setText('Full opening angle: {:.2f}°'.format(2*self._s_half_angle.val))
        else:
            ra = apex_radius(half_angle, height, kappa)
            self._l_radius.setText('Apex cross-section radius: {:.2f} RSun'.format(ra))

        # create GCS mesh
        if self._model_kind == 'cone':
            mesh = shape_coordinates(self.get_params_dict(), Deformation.identity((2, 2, 2)), self._date,
                                     straight_vertices, front_vertices, circle_vertices)
        else:
            mesh = gcs_mesh_sunpy(self._date, half_angle, height, straight_vertices, front_vertices, circle_vertices,
                                  kappa, lat, lon, tilt)
        mesh2 = mesh.reshape((front_vertices + straight_vertices) * 2 - 3, circle_vertices).T.flatten()
        mesh = concatenate([mesh, mesh2])

        for i, (image, ax) in enumerate(zip(self._images, self._axes)):
            if len(self._mesh_plots) <= i:
                # new plot
                p = ax.plot_coord(mesh, '-', color='green', scalex=False, scaley=False, lw=.5)[0]
                self._mesh_plots.append(p)
            else:
                # update plot
                p = self._mesh_plots[i]

                frame0 = mesh.frame.transform_to(image.coordinate_frame)
                xdata = frame0.spherical.lon.to_value(units.deg)
                ydata = frame0.spherical.lat.to_value(units.deg)
                p.set_xdata(xdata)
                p.set_ydata(ydata)
                p.set_transform(ax.get_transform('world'))
                ax.draw_artist(p)


        if hasattr(self, '_view_controls'):
            self._view_controls.apply_overlays()
        fig.canvas.draw()
        if hasattr(self, "_deformation"):
            self._deformation.baseline_changed()

    @staticmethod
    def validate_gcs_parameters(parameters):
        """Validate the complete pair before touching a dynamically bounded control."""
        if is_cone(parameters):
            values = cone_parameters(parameters)
            if values['height'] > 70 or not 0 <= values['lon'] <= 360:
                raise ValueError('Cone height/longitude is outside the manual fitting ranges.')
            return values
        if not isinstance(parameters, dict) or set(parameters) != set(GCS_GUI_BOUNDS):
            raise ValueError('Provide all six GCS parameters.')
        values = {}
        for key, (lower, upper) in GCS_GUI_BOUNDS.items():
            value = parameters[key]
            if (isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating))
                    or not np.isfinite(value) or not lower <= value <= upper):
                raise ValueError('GCS '+key+' is outside the supported manual fitting limits.')
            values[key] = float(value)
        validate_reference(values)
        rounded = {key: float(format(value, '.12f')) for key, value in values.items()}
        try:
            validate_reference(rounded)
        except ValueError:
            raise ValueError('This GCS is too close to the non-overlap boundary for the manual controls\' '
                             '12-decimal precision; no parameters were loaded.')
        return rounded

    @staticmethod
    def _strict_kappa_limit(half_angle):
        limit = float(np.sin(np.deg2rad(half_angle)))
        maximum = np.floor(np.nextafter(limit, -np.inf)*1e12)/1e12
        while maximum >= limit:
            maximum = round(maximum-1e-12, 12)
        if maximum < GCS_GUI_BOUNDS['kappa'][0]:
            raise ValueError('Half angle is too small for a positive, non-overlapping GCS.')
        return float(maximum)

    @staticmethod
    def _sync_gcs_slider(control):
        blocker = QtCore.QSignalBlocker(control.slider)
        control.slider.setMinimum(int(control.numbox.minimum()/control.resolution))
        control.slider.setMaximum(int(np.floor(control.numbox.maximum()/control.resolution)))
        control.slider.setValue(int(round(control.numbox.value()/control.resolution)))
        del blocker

    def _update_kappa_limit(self, adjust):
        if self._model_kind == 'cone':
            self._gcs_validity_note.hide()
            return False
        maximum = self._strict_kappa_limit(self._s_half_angle.val)
        old = self._s_kappa.val
        if not adjust and old > maximum:
            raise ValueError('GCS requires kappa < sin(half-angle); no parameters were loaded.')
        blocker = QtCore.QSignalBlocker(self._s_kappa.numbox)
        self._s_kappa.numbox.setMaximum(maximum)
        del blocker
        self._sync_gcs_slider(self._s_kappa)
        text = 'κ must be below sin(half-angle) (≈ {:.2f}).'.format(np.sin(np.deg2rad(self._s_half_angle.val)))
        if old > maximum:
            text = 'κ reduced from {:.2f} to {:.2f} for the smaller half-angle. '.format(old, self._s_kappa.val) + text
            self.statusBar().showMessage(text, 8000)
        self._gcs_validity_note.setText(text)
        self._s_kappa.numbox.setToolTip('Require 0 < κ < sin(half-angle); maximum {:.12g}.'.format(maximum))
        return old > maximum

    def _manual_gcs_changed(self, *unused):
        if self._setting_gcs_parameters:
            return
        self._update_kappa_limit(adjust=True)
        self.plot_mesh()

    def set_gcs_parameters(self, parameters, preserve_search=False):
        """Apply a saved/fitted six-parameter state atomically, never clip it."""
        values = self.validate_gcs_parameters(parameters)
        if model_kind(values) != self._model_kind:
            raise ValueError('This reference belongs to a different CME model. Select that mode in Event setup.')
        old = self.get_params_dict()
        previous_maximum = self._s_kappa.numbox.maximum()
        note = self._gcs_validity_note.text()
        controls = [getattr(self, '_s_'+key) for key in GCS_GUI_BOUNDS]
        blockers = [QtCore.QSignalBlocker(control.numbox) for control in controls]
        self._setting_gcs_parameters = True
        try:
            self._s_kappa.numbox.setMaximum(1.)
            for key in ('half_angle', 'kappa', 'lat', 'lon', 'tilt', 'height'):
                getattr(self, '_s_'+key).numbox.setValue(values[key])
            validate_reference(self.get_params_dict())
            self._update_kappa_limit(adjust=False)
            for control in controls:
                self._sync_gcs_slider(control)
        except Exception:
            self._s_kappa.numbox.setMaximum(1.)
            for key, value in old.items():
                if key != 'model':
                    getattr(self, '_s_'+key).numbox.setValue(value)
            self._s_kappa.numbox.setMaximum(previous_maximum)
            for control in controls:
                self._sync_gcs_slider(control)
            self._gcs_validity_note.setText(note)
            raise
        finally:
            self._setting_gcs_parameters = False
            del blockers
        if not preserve_search and old != self.get_params_dict() and hasattr(self, '_uncertainty'):
            self._uncertainty.invalidate()
        self.plot_mesh()
        return self.get_params_dict()
    def get_d(self):
        return self._date

    def closeEvent(self, event):
        if self._uncertainty.is_running():
            self._uncertainty.cancel()
            self._uncertainty.status.setText('Cancelling search. Close again after it stops; export results first if needed.')
            event.ignore()
        else:
            self._uncertainty.stop_overlay_preview()
            self._ensemble.outlines.close()
            event.accept()

    def get_params_dict(self):
        result = {
            'half_angle': self._s_half_angle.val,
            'height': self._s_height.val,
            'kappa': self._s_kappa.val,
            'lat': self._s_lat.val,
            'lon': self._s_lon.val,
            'tilt': self._s_tilt.val
        }
        if self._model_kind == 'cone':
            result.update(model='cone', tilt=0., kappa=0.)
        return result

    def save(self):
        if self._uncertainty.is_running():
            self.statusBar().showMessage('Wait for the search to finish or cancel it before saving.')
            return
        self._uncertainty.complete_overlay_preview()
        save_params(self.get_params_dict(),self.get_d())
        # Create the directory if it does not exist
        (SESSION_ROOT / 'manual').mkdir(parents=True, exist_ok=True)
        # Define the filenames using pathlib
        date_out = self.get_d().strftime('%Y-%m-%d %H-%M')
        filename1 = SESSION_ROOT / 'manual' / f'{date_out}.png'
        self._figure.savefig(filename1)
        annotations = filename1.with_name('gcs_traces' + date_out + '.json')
        annotations.write_text(json.dumps(self._uncertainty.annotation_payload(), indent=2, allow_nan=False))
        if self._uncertainty.result is not None:
            destination = export_result(self._uncertainty.result, filename1.parent)
            self.save_search_figures(destination)
        self.close()


def main():
    parser = argparse.ArgumentParser(description='Manual GCS fitting and outline-based uncertainty searches', prog=APP_NAME)
    parser.add_argument('date', type=lambda d: dt.datetime.strptime(d, '%Y-%m-%d %H:%M'),
                        help='Date and time for the coronagraph images. Format: "yyyy-mm-dd HH:MM" (with quotes). '
                             'The closest available image will be loaded for each spacecraft.')
    parser.add_argument('spacecraft', type=str, nargs='+', choices=['STA', 'STB', 'SOHO', 'HISTA', 'HISTB'],
                        help='List of spacecraft to use.')
    parser.add_argument('-rd', '--running-difference', action='store_true',
                        help='Whether to use running difference images')
    parser.add_argument('-soho', type=str, default='C2', choices=['C2', 'C3'],
                        help='Which coronagraph to use at SOHO/LASCO.')
    parser.add_argument('-stereo', type=str, default='COR2', choices=['COR1', 'COR2', 'COR2beacon'],
                        help='Which coronagraph to use at STEREO.')
    parser.add_argument('-histereo', type=str, default='HI', choices=['HI'],
                        help='Which coronagraph to use at HISTEREO.')
    args = parser.parse_args()
    from .qt_runtime import get_application
    qapp = get_application()
    app = GCSGui(args.date, args.spacecraft, args.running_difference, detector_stereo=args.stereo,
                 detector_soho=args.soho,detector_histereo=args.histereo)
    app.show()

    qapp.exec_()

if __name__ == '__main__':
    main()
