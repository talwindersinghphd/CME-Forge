"""Time navigation around the full GCS outline and uncertainty workflow."""

from .shape_models import default_parameters, configure_mode_labels, model_kind
import json

from PyQt5 import QtCore, QtWidgets

from .event_config import (DEFAULT_PARAMETERS, utc_string, frame_folder, image_modes, is_stereo_cor_family,
                           composite_cameras, top_camera)
from .event_storage import remember_event
from .example import bundled_annotations, matches_bundled
from .gui import APP_NAME, GCSGui
from .images import ImageLoader, LascoPrefetcher
from .image_cache import ImageMemoryCache
from .session import persist, restore_search, annotation_signature
from .tiered_outlines import PERCENT_ALLOWANCE


class ObservationTimeSelector(QtWidgets.QComboBox):
    """Let a narrow toolbar shorten the display while keeping full menu entries."""
    def minimumSizeHint(self):
        size = super().minimumSizeHint()
        size.setWidth(min(size.width(), 160))
        return size


class FrameWindow(GCSGui):
    def __init__(self, controller, index, images, observations, warm=None):
        # Observation buffers are immutable; display adjustments operate on artists.
        for image in images:
            image.data.setflags(write=False)
            if image.mask is not None and hasattr(image.mask, 'setflags'):
                image.mask.setflags(write=False)
        self.controller, self.index = controller, index
        event = controller.event
        self.frame = event.frames[index]
        self.session_folder = frame_folder(event, self.frame)
        self.observations = observations
        self.saved_search = None
        self.switching = False
        self.loading = False
        saved = self.session_folder / 'manual_traces.json'
        payload = json.loads(saved.read_text()) if saved.exists() else None
        transition = warm.get('_image_switch') if warm else None
        recovered = None
        if payload is None and transition is None:
            from .image_transfer import recover_annotations
            recovered = recover_annotations(event, self.frame, self.session_folder)
            if recovered:
                payload = recovered[0]
        parameters = dict(event.initial_parameters or default_parameters(event.model))
        if event.model == 'gcs' and matches_bundled(self.frame) and event.initial_parameters is None:
            parameters = bundled_annotations()['reference']
        if warm:
            parameters = warm['reference']
        manual = self.session_folder / 'manual_fit.json'
        if manual.exists():
            parameters = json.loads(manual.read_text())['parameters']
        if payload:
            parameters = payload['reference']
        if transition:
            parameters = warm['reference']
        if model_kind(parameters) != event.model:
            raise ValueError('The saved reference uses a different CME model. Choose a separate output folder or explicitly overwrite the previous session in Event setup.')
        super().__init__(self.frame.time, [view.spacecraft for view in self.frame.views],
            runndiff=self.frame.background.mode != 'raw',
            view_detectors=[view.coronagraph for view in self.frame.views],
            images=images, initial_parameters=parameters, observations=observations)
        self.setWindowTitle('{} — {} — {} UTC'.format(APP_NAME, event.name, self.frame.time.isoformat(' ')))
        self.add_time_controls()
        from .lasco_temporal_controls import LascoTemporalControls
        self._lasco_temporal = LascoTemporalControls(self)
        if warm and warm.get('view_settings') is not None:
            self._view_controls.restore(warm['view_settings'])
        panel = self._uncertainty
        geometry = transition.get('geometry') if transition else None
        if transition or recovered:
            from .image_transfer import transfer_annotations
            source = warm if transition else recovered[0]
            old_images = transition['images'] if transition else recovered[1]
            payload = transfer_annotations(source, old_images, images, panel.annotation_payload())
            if recovered:
                shape_path = recovered[2] / 'deformable.json'
                if shape_path.exists():
                    data = json.loads(shape_path.read_text())
                    settings = data.get('settings', {})
                    geometry = dict(deformation=data['deformation'], starting_gcs=data.get('starting_gcs', payload['reference']),
                                    grid=settings.get('deformation_grid'), requested_controls=settings.get('requested_controls'))
        # Import the original flat July session once, without overwriting it.
        if payload is None and event.model == 'gcs' and matches_bundled(self.frame) and event.initial_parameters is None:
            legacy = event.output_directory / 'manual_traces.json'
            candidates = ([json.loads(legacy.read_text())] if legacy.exists() else []) + [bundled_annotations()]
            payload = next((item for item in candidates if item.get('images') == panel.image_identity()), None)
        if payload is not None:
            panel.restore_annotations(payload)
            if all(key in payload for key in ('images', 'reference', 'tier_outlines',
                                              'tier_tolerances', 'search_settings')):
                self.restored_annotation_signatures = (annotation_signature(payload),
                    annotation_signature(panel.annotation_payload()))
        elif warm:
            # Carry the fit and controls forward, never native-pixel trace coordinates.
            seed = panel.annotation_payload()
            seed['search_settings'] = warm['search_settings']
            # Old additive values from another time cannot be interpreted as
            # percentages without that time's manual RMS. Use fresh defaults.
            old_allowances = ({(view['spacecraft'], view['coronagraph']): warm['tier_tolerances'][str(i)]
                               for i, view in enumerate(warm['views'])}
                              if warm.get('allowance_mode') == PERCENT_ALLOWANCE else {})
            for i, view in enumerate(seed['views']):
                key = view['spacecraft'], view['coronagraph']
                if key in old_allowances:
                    seed['tier_tolerances'][str(i)] = old_allowances[key]
            panel.restore_annotations(seed)
        try:
            restore_search(self)
        except (OSError, ValueError, KeyError) as error:
            self.statusBar().showMessage('Fit and outlines restored; saved search could not be displayed: ' + str(error))
        else:
            self.statusBar().showMessage('Save Session keeps this time open. Previous/Next saves automatically. Draw fresh outlines at each new time.')

        try:
            self._deformation.restore_state()
        except (OSError, ValueError, KeyError) as error:
            self.statusBar().showMessage('Outlines restored; saved 3D shape could not be loaded: '+str(error))
        try:
            self._ensemble.restore_state()
        except (OSError, ValueError, KeyError, TypeError) as error:
            self.statusBar().showMessage('Fit restored; saved ensemble could not be loaded: '+str(error))
        if not self._ensemble.run_seeds:
            self._ensemble.use_manual_seed()
        if geometry:
            from .deformation import Deformation
            shape = self._deformation
            shape.model = Deformation.from_dict(geometry['deformation'])
            shape.starting_gcs = dict(geometry['starting_gcs'])
            grid = geometry.get('grid') or shape.grid_for_model(shape.model)
            shape.set_grid_selection(grid, geometry.get('requested_controls'))
            shape.result = shape.ensemble = shape.verification = shape._verified_inputs = None
            shape.context = 'Shape preserved across images; checking current outlines.'
            shape.timer.start()
            self._ensemble.use_manual_seed(include_result=False)
        self.restore_event_magnetic_settings()
        self._deformation.magnetic.configure(controller.event.magnetic_inputs)
        if payload:
            from .image_transfer import restore_image_limits
            restore_image_limits(self, payload.get('image_limits'), payload.get('image_regions_rsun'))
        if transition or recovered:
            self.statusBar().showMessage('Image time changed; outlines, image zoom and reference shape preserved. LASCO times are corrected exposure midpoints in UTC.')
        from .image_switch import ImageViewSwitcher
        self._image_switcher = ImageViewSwitcher(self)

    def restore_event_magnetic_settings(self):
        """Keep saved event prescriptions and migrate older per-frame inputs."""
        from dataclasses import replace
        from .magnetic_config import magnetic_configuration
        event = self.controller.event
        if event.model == 'cone':
            return
        if event.magnetic_settings_provided or event.magnetic_inputs is not None:
            return
        path = event.output_directory/'event.json'
        try:
            if path.exists():
                from .event_config import parse_event
                saved = parse_event(json.loads(path.read_text()))
                a, b = event.manifest(), saved.manifest()
                a.pop('magnetic_inputs', None); b.pop('magnetic_inputs', None)
                if a == b and saved.magnetic_settings_provided:
                    self.controller.event = replace(event, magnetic_inputs=saved.magnetic_inputs,
                                                    magnetic_settings_provided=True)
                    return
            # Values explicitly entered in the former magnetic panel remain available.
            if (self.session_folder/'deformable.json').exists():
                data = magnetic_configuration(self._deformation.magnetic.state())
                self.controller.event = replace(event, magnetic_inputs=data, magnetic_settings_provided=True)
        except (ValueError, TypeError, KeyError, OSError):
            # A missing/empty older prescription simply leaves the layer unavailable.
            return

    def add_time_controls(self):
        toolbar = self.time_toolbar = QtWidgets.QToolBar('Time series', self)
        toolbar.setObjectName('Time series')
        toolbar.setMovable(False)
        self.addToolBar(toolbar)
        self.previous = QtWidgets.QPushButton('← Previous')
        self.next = QtWidgets.QPushButton('Next →')
        self.time_selector = ObservationTimeSelector()
        self.time_selector.setSizePolicy(QtWidgets.QSizePolicy.Preferred, QtWidgets.QSizePolicy.Fixed)
        self.time_selector.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToContents)
        for i, frame in enumerate(self.controller.event.frames):
            self.time_selector.addItem('{}/{} · {} UTC · {} views'.format(
                i + 1, len(self.controller.event.frames), frame.time.isoformat(' '), len(frame.views)), i)
        self.time_selector.setCurrentIndex(self.index)
        self.previous.clicked.connect(lambda: self.controller.open_frame(self.index - 1))
        self.next.clicked.connect(lambda: self.controller.open_frame(self.index + 1))
        self.time_selector.activated[int].connect(self.controller.open_frame)
        for widget in (self.previous, self.time_selector, self.next):
            toolbar.addWidget(widget)
            self._uncertainty.edit_controls.append(widget)
        self.time_selector.setToolTip('Observation times are UTC. Changing time saves the current fit and outlines.')
        self.event_setup_button = QtWidgets.QPushButton('Event setup')
        self.event_setup_button.clicked.connect(self.open_event_setup)
        toolbar.addWidget(self.event_setup_button)
        self._view_controls.attach_to_toolbar(toolbar)
        self._uncertainty.edit_controls.append(self.event_setup_button)
        self.update_navigation()

    def open_event_setup(self, checked=False, magnetic=False):
        callback = getattr(self.controller, 'event_setup_requested', None)
        if callable(callback):
            callback(magnetic=magnetic)
        elif callable(getattr(self.controller, 'show_setup', None)):
            self.controller.show_setup(magnetic=magnetic)

    def apply_event_settings(self, event, save=True):
        """Change the field prescription without replacing observations or fits."""
        self.controller.event = event
        self._deformation.magnetic.configure(event.magnetic_inputs)
        from .shape_io import write_json
        write_json(event.output_directory/'event.json', event.manifest())
        if save and not self._uncertainty.is_running():
            self.save()
        return True

    def update_navigation(self, active=None):
        active = self._uncertainty.is_running() if active is None else active
        enabled = not self.loading and not active
        self.previous.setEnabled(enabled and self.index > 0)
        self.next.setEnabled(enabled and self.index + 1 < len(self.controller.event.frames))
        self.time_selector.setEnabled(enabled)
        if hasattr(self, 'event_setup_button'):
            self.event_setup_button.setEnabled(enabled)

    def set_loading(self, enabled):
        self.loading = enabled
        self.centralWidget().setEnabled(not enabled)
        for toolbar in self._figure_toolbars:
            toolbar.setEnabled(not enabled)
        self._zoom_controls.setEnabled(not enabled)
        self.update_navigation()

    def save(self, checked=False, *, render=True):
        if self.loading or self._uncertainty.is_running():
            self.statusBar().showMessage('Finish loading or finish/cancel the search before saving.')
            return False
        try:
            if hasattr(self, '_image_switcher'):
                self._image_switcher.flush()
            persist(self, render=render)
        except Exception as error:
            QtWidgets.QMessageBox.warning(self, 'Cannot save this time', str(error))
            return False
        self.statusBar().showMessage('Saved fit, outlines and available search results to ' + str(self.session_folder))
        return True

    def can_replace_images(self, frame):
        """Reuse manual-fitting widgets; saved ensemble restoration keeps its full path."""
        from dataclasses import replace
        if (frame.time != self.frame.time or frame.background != self.frame.background or
                tuple(replace(v, image_mode='nearest') for v in frame.views) !=
                tuple(replace(v, image_mode='nearest') for v in self.frame.views)):
            return False
        if self._uncertainty.result is not None or not self._ensemble.run_source.get('manual_seed'):
            return False
        folder = frame_folder(self.controller.event, frame)
        state = folder / 'state.json'
        if state.exists() and json.loads(state.read_text()).get('search_export'):
            return False
        ensemble = folder / 'ensemble_session.json'
        if ensemble.exists():
            data = json.loads(ensemble.read_text())
            if (data.get('result') is not None or data.get('run_folder') is not None or
                    not (data.get('pending') or {}).get('source', {}).get('manual_seed')):
                return False
        return True

    def replace_images(self, frame, images, observations, warm):
        """Swap pixels/WCS in the existing axes and carry the current drawing forward."""
        import numpy as np
        from .distance_metric import ProjectedDistance
        from .image_transfer import transfer_annotations, restore_image_limits
        from .utils.image_display import difference_norm, fixed_norm, image_colormap, use_norm

        panel, shape, ensemble = self._uncertainty, self._deformation, self._ensemble
        target = dict(warm, images=panel.image_identity(images), observations=observations,
                      distance_geometry={str(i): ProjectedDistance(image).provenance()
                                         for i, image in enumerate(images)})
        payload = transfer_annotations(warm, self._images, images, target)
        changed = [i for i, (old, new) in enumerate(zip(self.frame.views, frame.views)) if old != new]
        self.frame = frame
        self.session_folder = frame_folder(self.controller.event, frame)
        self.observations = self._observations = observations
        self._images = self._provided_images = list(images)
        self.saved_search = None
        shape.applying = ensemble.applying = True
        try:
            for i in changed:
                image, axes, artist = images[i], self._axes[i], self._image_artists[i]
                axes.reset_wcs(image.wcs)
                self.hide_image_coordinates(axes)
                height, width = image.data.shape
                artist.set_data(np.ma.array(image.data, mask=image.mask if image.mask is not None else False))
                artist.set_extent((-.5, width-.5, -.5, height-.5))
                artist.set_cmap(image_colormap(observations[i]))
                if fixed_norm(observations[i]) is not None:
                    use_norm(artist, fixed_norm(observations[i]))
                elif self._runndiff or observations[i].get('cor2_source') or observations[i].get('cor1_source'):
                    artist.set_norm(difference_norm(artist.get_array(), observations[i]))
                else:
                    artist.set_norm(image.plot_settings['norm'])
                    artist.autoscale()
                control = self._image_controls[i]
                control.original_limits = artist.get_clim()
                control.select_mode(frame.views[i].image_mode)
                self.set_observation_title(axes, image, i)
            # World-coordinate mesh transforms belong to the previous WCS.
            for artist in self._mesh_plots:
                artist.remove()
            self._mesh_plots = []
            panel.restore_annotations(payload)
            for artist in shape.overlay:
                artist.remove()
            shape.overlay.clear()
            shape.coronagraphs._geometry_key = None
            shape.coronagraphs.clear_field()
            for artist in shape.coronagraphs.shell_artists:
                artist.remove()
            shape.coronagraphs.shell_artists.clear()
        finally:
            shape.applying = ensemble.applying = False
        # Geometry stays fixed; diagnostic scores must be checked against the new images.
        shape.invalidate()
        ensemble.use_manual_seed(include_result=False)
        restore_image_limits(self, payload.get('image_limits'), payload.get('image_regions_rsun'))
        self._lasco_temporal.refresh()
        self._figure.canvas.draw_idle()
        self.statusBar().showMessage('Image changed; outlines, image zoom and reference shape preserved.')

    def closeEvent(self, event):
        shape = getattr(self, '_deformation', None)
        ensemble = getattr(self, '_ensemble', None)
        if shape is not None:
            shape.magnetic.timer.stop()
        if self.switching:
            self.controller.cancel_mode_load()
            self.controller.stop_prefetch()
            if hasattr(self, '_image_switcher'):
                self._image_switcher.close()
            if hasattr(self, '_uncertainty'):
                self._uncertainty.stop_overlay_preview()
            if ensemble is not None:
                ensemble.outlines.close()
            event.accept()
        elif self.loading:
            self.controller.cancel_loading()
            event.ignore()
        elif self._uncertainty.is_running():
            super().closeEvent(event)
        elif self.save():
            self.controller.cancel_mode_load()
            if hasattr(self, '_image_switcher'):
                self._image_switcher.close()
            self._uncertainty.stop_overlay_preview()
            if ensemble is not None:
                ensemble.outlines.close()
            event.accept()
            self.controller.app.quit()
        else:
            event.ignore()


class TimeSeriesController(QtCore.QObject):
    frame_opened = QtCore.pyqtSignal(object)
    loading_complete = QtCore.pyqtSignal(bool, str)

    def __init__(self, event, app, initial_load_quits=True):
        super().__init__(app)
        self.event, self.app = event, app
        self.initial_load_quits = initial_load_quits
        self.window = None
        self.loader = None
        self.dialog = None
        self.pending_index = None
        self.pending_event = None
        self.warm = None
        self.loading_error = None
        self.image_cache = ImageMemoryCache()
        self.prefetcher = None
        self.mode_loader = None
        self.mode_request = None
        self.mode_error = None
        self._closing = False
        self.app.aboutToQuit.connect(self.finish_prefetch)
        self.destroyed.connect(self.stop_prefetch)

    def stop_prefetch(self):
        if self.prefetcher is not None:
            self.prefetcher.cancelled.set()

    def finish_prefetch(self):
        self._closing = True
        self.cancel_mode_load()
        if self.mode_loader is not None:
            self.mode_loader.wait()
        self.stop_prefetch()
        if self.prefetcher is not None:
            self.prefetcher.wait()

    def prefetch_variants(self):
        if self._closing or self.window is None or self.loader is not None:
            return
        if self.prefetcher is not None:
            return
        worker = self.prefetcher = LascoPrefetcher(
            self.event, self.window.frame, self.image_cache, self.app)
        worker.finished.connect(self.prefetch_finished)
        worker.finished.connect(worker.deleteLater)
        worker.ready.connect(self.prepare_image_views)
        worker.start(QtCore.QThread.LowPriority)

    def prepare_image_views(self):
        if self.window is not None and hasattr(self.window, '_image_switcher'):
            self.window._image_switcher.request()

    def prefetch_finished(self):
        worker = self.prefetcher
        self.prefetcher = None
        self.prepare_image_views()
        if worker is not None and worker.cancelled.is_set() and self.window is not None:
            QtCore.QTimer.singleShot(0, self.prefetch_variants)

    def show_setup(self, magnetic=False):
        callback = getattr(self, 'event_setup_requested', None)
        if callback is None:
            from .application import EventApplication
            owner = EventApplication(self.event.manifest(), self.app)
            owner.controller = self
            self.app._event_application = owner
            self.event_setup_requested = callback = owner.show_setup
        callback(magnetic=magnetic)

    def change_image_mode(self, view_index, mode):
        self.change_view_setting(view_index, 'image_mode', mode)

    def change_top_camera(self, view_index, camera):
        """Choose which camera of a merged C2+C3 or COR1+COR2 view is drawn where they overlap."""
        self.change_view_setting(view_index, 'top_camera', camera)

    def change_view_setting(self, view_index, field, value):
        from dataclasses import replace
        if self.window is None or self.loader is not None or self.window._uncertainty.is_running():
            return
        selected = self.window.frame.views[view_index]
        modes = image_modes(selected.spacecraft, selected.coronagraph)
        if field == 'image_mode':
            if value not in modes or selected.image_mode == value:
                return
            stored, description = value, '{} {}'.format(modes[value], selected.coronagraph)
        elif field == 'top_camera':
            cameras = composite_cameras(selected.spacecraft, selected.coronagraph)
            if cameras is None or value not in cameras or top_camera(selected) == value:
                return
            # The inner camera on top is the default and is stored as no setting.
            stored, description = (None if value == cameras[0] else value), '{} with {} on top'.format(
                selected.label, value)
        else:
            raise ValueError('Unknown view setting: ' + field)
        active_index = self.window.index
        view = replace(selected, **{field: stored})
        frames = list(self.event.frames)
        frames[active_index] = self.window.frame
        if field == 'top_camera' or is_stereo_cor_family(selected.spacecraft, selected.coronagraph):
            views = list(self.window.frame.views)
            views[view_index] = view
            frames[active_index] = replace(self.window.frame, views=tuple(views))
        else:
            frames = [replace(frame, views=tuple(
                replace(item, image_mode=value) if (item.spacecraft, item.coronagraph) ==
                (selected.spacecraft, selected.coronagraph) else item for item in frame.views))
                for frame in frames]
        event = replace(self.event, frames=tuple(frames))
        result = self.image_cache.get_shared(event, self.window.frame, view)
        if result is not None:
            self.cancel_mode_load()
            self.loading_error = None
            try:
                self.window._image_switcher.switch(view_index, view, event, result)
            except Exception as error:
                self.load_failed(str(error))
                QtWidgets.QMessageBox.warning(self.window, 'Cannot change image', str(error))
            return
        self.mode_request = self.window, view_index, field, value
        if self.mode_loader is not None:
            self.mode_loader.cancelled.set()
            return
        self.mode_error = None
        self.window.statusBar().showMessage('Preparing {} image in the background…'.format(description))
        frame = replace(self.window.frame, views=(view,))
        worker = self.mode_loader = ImageLoader(event, frame, self.app, memory_cache=self.image_cache,
                                               single_view=True)
        worker.loaded.connect(self.mode_ready)
        worker.progress.connect(self.window.statusBar().showMessage)
        worker.failed.connect(self.mode_failed)
        worker.finished.connect(self.mode_finished)
        worker.finished.connect(worker.deleteLater)
        worker.start()

    def cancel_mode_load(self):
        self.mode_request = None
        if self.mode_loader is not None:
            self.mode_loader.cancelled.set()

    def mode_ready(self, result):
        if self.mode_request is None or self.mode_loader.cancelled.is_set():
            return
        window, index, field, value = self.mode_request
        self.mode_request = None
        if window is self.window:
            self.change_view_setting(index, field, value)

    def mode_failed(self, message):
        if self.mode_loader is None or self.mode_loader.cancelled.is_set() or self.mode_request is None:
            return
        self.mode_error = message
        self.mode_request = None

    def mode_finished(self):
        self.mode_loader = None
        request, self.mode_request = self.mode_request, None
        if request is not None and request[0] is self.window:
            self.change_view_setting(*request[1:])
        elif self.mode_error and self.window is not None:
            QtWidgets.QMessageBox.warning(self.window, 'Cannot change image', self.mode_error)
            self.mode_error = None
        self.prepare_image_views()

    def open_frame(self, index, event=None):
        if self.loader is not None or not 0 <= index < len(self.event.frames):
            return
        self.cancel_mode_load()
        if self.window is not None:
            if (index == self.window.index and event is None) or self.window._uncertainty.is_running():
                self.window.update_navigation()
                return
            if not self.window.save(render=index != self.window.index):
                self.reset_selector()
                return
            self.warm = self.window._uncertainty.annotation_payload()
            self.warm['view_settings'] = self.window._view_controls.state()
            if index == self.window.index:
                shape = self.window._deformation
                self.warm['_image_switch'] = dict(images=tuple(self.window._images), geometry=dict(
                    deformation=shape.model.to_dict(), starting_gcs=shape.starting_gcs.copy(),
                    grid=list(shape.selected_grid()), requested_controls=shape.requested_controls()))
            self.window._uncertainty.stop_editing()
            self.window.set_loading(True)
        else:
            self.warm = self.previous_saved(index)
        self.pending_index = index
        self.stop_prefetch()
        self.pending_event = event or self.event
        self.loading_error = None
        self.dialog = QtWidgets.QProgressDialog('Preparing observations…', 'Cancel', 0, 0)
        self.dialog.setWindowTitle('Loading ' + utc_string(self.event.frames[index].time))
        self.dialog.setWindowModality(QtCore.Qt.ApplicationModal)
        self.dialog.setMinimumDuration(250)
        self.dialog.setValue(0)
        self.dialog.canceled.connect(self.cancel_loading)
        reusable = ((self.window.frame, tuple(self.window._images), tuple(self.window.observations))
                    if self.window is not None and self.window.index == index else None)
        self.loader = ImageLoader(self.pending_event, self.pending_event.frames[index], self,
                                  reusable=reusable, memory_cache=self.image_cache)
        self.loader.progress.connect(self.dialog.setLabelText)
        self.loader.loaded.connect(self.frame_loaded)
        self.loader.failed.connect(self.load_failed)
        self.loader.finished.connect(self.loading_finished)
        self.loader.start()

    def previous_saved(self, index):
        for frame in reversed(self.event.frames[:index]):
            path = frame_folder(self.event, frame) / 'manual_traces.json'
            if path.exists():
                return json.loads(path.read_text())
        return None

    def frame_loaded(self, result):
        if self.loader is not None and self.loader.cancelled.is_set():
            return
        old = self.window
        old_inputs = (tuple(old._images), tuple(old.observations)) if old is not None else None
        old_frame = old.frame if old is not None else None
        original_event = self.event
        self.event = self.pending_event
        try:
            frame = self.event.frames[self.pending_index]
            if (old is not None and self.pending_index == old.index and self.warm and
                    '_image_switch' in self.warm and old.can_replace_images(frame)):
                old.replace_images(frame, *result, self.warm)
                window = old
            else:
                window = FrameWindow(self, self.pending_index, *result, warm=self.warm)
            if old is None or self.event != original_event:
                from .session import write_json
                write_json(self.event.output_directory / 'event.json', self.event.manifest())
        except Exception as error:
            self.event = original_event
            if old is not None and old.frame is not old_frame:
                # If an in-place UI update failed, recover the saved original
                # state instead of leaving half of a new image selection open.
                recovered = FrameWindow(self, old.index, *old_inputs, warm=self.warm)
                recovered.setGeometry(old.geometry())
                recovered.setWindowState(old.windowState())
                old.switching = True
                old.close()
                old.deleteLater()
                self.window = old = recovered
            # Dispose any partially constructed top-level window after a bad session.
            for widget in self.app.topLevelWidgets():
                if (isinstance(widget, FrameWindow) and widget is not old and
                        getattr(widget, 'controller', None) is self):
                    widget.switching = True
                    widget.close()
                    widget.deleteLater()
            self.load_failed(str(error))
            return
        self.window = window
        if old is not None and window is not old:
            window.setGeometry(old.geometry())
            window.setWindowState(old.windowState())
            for page, previous in zip(window._figure_pages, old._figure_pages):
                page.set_zoom(previous.zoom)
            old.switching = True
            old.close()
            old.deleteLater()
        window.show()
        if old is None:
            remember_event(self.event)
        self.frame_opened.emit(window)

    def load_failed(self, message):
        self.loading_error = message

    def reset_selector(self):
        if self.window:
            self.window.time_selector.setCurrentIndex(self.window.index)

    def cancel_loading(self):
        if self.loader:
            self.loader.cancelled.set()
            if self.dialog:
                self.dialog.setLabelText('Cancelling after the current image operation…')
                self.dialog.setCancelButton(None)

    def close_loading_dialog(self):
        if self.dialog:
            # End native modality before returning to Event setup, including
            # failure paths where the controller itself is about to be deleted.
            self.dialog.blockSignals(True)
            self.dialog.hide()
            self.dialog.reset()
            self.dialog.close()
            self.dialog.setWindowModality(QtCore.Qt.NonModal)
            self.dialog.deleteLater()
            self.dialog = None

    def loading_finished(self):
        self.loader.deleteLater()
        self.loader = None
        self.pending_event = None
        self.close_loading_dialog()
        if self.window:
            self.window.set_loading(False)
            self.reset_selector()
        if self.loading_error and (self.window is not None or self.initial_load_quits):
            QtWidgets.QMessageBox.warning(self.window, 'Cannot open this observation time', self.loading_error)
        self.loading_complete.emit(self.window is not None, self.loading_error or '')
        if self.window is not None:
            QtCore.QTimer.singleShot(0, self.prefetch_variants)
        if self.window is None and self.initial_load_quits:
            self.app.quit()


def run_event(event):
    from .qt_runtime import get_application
    app = get_application()
    app.setApplicationName(APP_NAME)
    app.setQuitOnLastWindowClosed(False)
    controller = TimeSeriesController(event, app)
    QtCore.QTimer.singleShot(0, lambda: controller.open_frame(0))
    return app.exec_()
