"""Event setup followed by the existing observation and fitting workspace."""

from PyQt5 import QtCore, QtWidgets

from . import APP_NAME
from .event_setup import EventSetupWindow


class EventApplication(QtCore.QObject):
    def __init__(self, settings, app):
        super().__init__(app)
        self.app = app
        self.controller = None
        self.previous_controller = None
        self._editing_controller = None
        self.setup_window = EventSetupWindow(settings)
        self.setup_window.open_requested.connect(self.open_event)
        self.setup_window.closed.connect(self.setup_closed)
        self.setup_window.magnetic_changed.connect(self.magnetic_changed)

    def create_controller(self, event):
        # Keep the setup screen independent of slow plotting/science imports.
        from .timeseries import TimeSeriesController
        return TimeSeriesController(event, self.app, initial_load_quits=False)

    def open_event(self, event):
        current = self.controller
        if (current is not None and current.window is not None and
                callable(getattr(current.window, 'apply_event_settings', None)) and
                self.same_observations(current.event, event)):
            try:
                current.window.apply_event_settings(event)
            except Exception as error:
                self.setup_window.set_error(str(error))
                return
            self.setup_window.set_error('')
            self.setup_window.hide()
            self._editing_controller = current
            return
        if current is not None:
            if current.loader is not None:
                return
            if current.window is not None:
                if current.window._uncertainty.is_running():
                    self.setup_window.set_error('Finish or cancel the current fit before opening another event.')
                    return
                if not current.window.save():
                    self.setup_window.set_error('The current event could not be saved.')
                    return
        try:
            from .event_storage import session_conflicts, clear_saved_session
            if session_conflicts(event):
                # Ask before opening a modal loading window, so returning to the
                # form leaves its name, times and output controls editable.
                self.setup_window.set_loading(False)
                if not self.setup_window.confirm_overwrite(event.output_directory):
                    self.setup_window.set_error(
                        'Previous session kept. Edit the event name, times or output folder, then open again.')
                    return
                if current is not None and current.event.output_directory == event.output_directory:
                    self.close_controller(current)
                    current = self.controller = self._editing_controller = None
                clear_saved_session(event.output_directory)
        except Exception as error:
            self.setup_window.set_loading(False)
            self.setup_window.set_error(str(error))
            return
        self.setup_window.set_loading(True, 'Preparing observations…')
        controller = None
        try:
            controller = self.create_controller(event)
            controller.event_setup_requested = self.show_setup
            controller.frame_opened.connect(lambda window: self.frame_opened(controller, window))
            controller.loading_complete.connect(
                lambda success, message: self.loading_complete(controller, success, message))
            self.previous_controller = current
            self.controller = controller
            controller.open_frame(0)
        except Exception as error:
            self.controller = current
            self.previous_controller = None
            if controller is not None:
                if callable(getattr(controller, 'close_loading_dialog', None)):
                    controller.close_loading_dialog()
                controller.deleteLater()
            self.setup_window.set_loading(False)
            self.setup_window.set_error(str(error))

    def frame_opened(self, controller, window):
        if controller is not self.controller:
            return
        self.setup_window.hide()
        old, self.previous_controller = self.previous_controller, None
        if old is not None:
            self.close_controller(old)

    @staticmethod
    def close_controller(controller):
        if controller.window is not None:
            controller.window.switching = True
            controller.window.close()
            controller.window.deleteLater()
            controller.window = None
        controller.deleteLater()

    def loading_complete(self, controller, success, message):
        if controller is not self.controller:
            return
        self.setup_window.set_loading(False)
        if success:
            self.setup_window.hide()
            return
        self.controller, self.previous_controller = self.previous_controller, None
        controller.deleteLater()
        self.setup_window.set_error(message or 'Loading cancelled. You can change the settings and try again.')
        self.setup_window.show()
        self.setup_window.raise_()
        self.setup_window.activateWindow()

    def show_setup(self, magnetic=False):
        controller = self.controller
        if controller is not None:
            window = controller.window
            magnetic_busy = bool(window is not None and getattr(getattr(window, '_deformation', None), 'magnetic', None)
                                 and window._deformation.magnetic._active)
            if controller.loader is not None or (window is not None and window._uncertainty.is_running() and not magnetic_busy):
                if window is not None:
                    window.statusBar().showMessage('Finish loading or finish/cancel the current fit before changing events.')
                return
            if window is not None and not magnetic_busy and not window.save():
                return
            if not self.setup_window.load_settings(controller.event.manifest()):
                return
        self._editing_controller = controller
        if hasattr(self.setup_window, 'set_existing_event'):
            self.setup_window.set_existing_event(controller is not None and controller.window is not None)
        self.setup_window.show()
        if magnetic:
            self.setup_window.focus_magnetic()
        self.setup_window.raise_()
        self.setup_window.activateWindow()

    @staticmethod
    def same_observations(first, second):
        a, b = first.manifest(), second.manifest()
        a.pop('magnetic_inputs', None)
        b.pop('magnetic_inputs', None)
        return a == b

    def magnetic_changed(self, values):
        controller = self.controller
        if controller is None or controller is not self._editing_controller or controller.window is None:
            return
        if not callable(getattr(controller.window, 'apply_event_settings', None)):
            return
        try:
            event = self.setup_window.parsed_event()
        except (ValueError, TypeError, KeyError, OverflowError):
            return
        # Editing a different event's form never changes the current workspace.
        if self.same_observations(controller.event, event):
            try:
                controller.window.apply_event_settings(event, save=False)
            except Exception as error:
                self.setup_window.set_error(str(error))

    def setup_closed(self):
        if self.controller is None or self.controller.window is None:
            self.app.quit()


def run_setup(settings, app=None):
    from .qt_runtime import get_application
    app = app or get_application()
    app.setApplicationName(APP_NAME)
    app.setQuitOnLastWindowClosed(False)
    application = EventApplication(settings, app)
    # Qt ownership alone does not keep Python signal handlers alive.
    app._event_application = application
    application.setup_window.show()
    return app.exec_()
