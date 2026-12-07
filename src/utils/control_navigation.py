"""Native segmented tabs for the visible control workspace."""
from PyQt5 import QtCore, QtWidgets


class ControlNavigation(QtWidgets.QTabBar):
    """Route native tabs to the retained scientific panel indices."""
    def __init__(self, tabs):
        super().__init__()
        self.tabs = tabs
        self.sections = None
        self.aliases = {}
        self.activate = None
        self.setExpanding(False)
        self.setUsesScrollButtons(False)
        self.setDrawBase(False)
        self.setShape(QtWidgets.QTabBar.RoundedNorth)
        self.setSizePolicy(QtWidgets.QSizePolicy.Preferred, QtWidgets.QSizePolicy.Fixed)
        self.setAccessibleName('Workspace section')
        self.currentChanged.connect(self.activate_tab)
        self.tabs.currentChanged.connect(self.sync_selection)

    def rebuild(self):
        blocker = QtCore.QSignalBlocker(self)
        while self.count():
            self.removeTab(0)
        sections = self.sections if self.sections is not None else [
            (index, self.tabs.tabText(index)) for index in range(self.tabs.count())
            if self.tabs.isTabVisible(index)]
        for index, label in sections:
            tab = self.addTab(label.replace('&', '&&'))
            self.setTabData(tab, index)
            self.setTabToolTip(tab, 'Open '+label)
        self.tabs.tabBar().hide()
        del blocker
        self.sync_selection(self.tabs.currentIndex())

    def activate_tab(self, index):
        if index >= 0:
            self.open_section(self.tabData(index))

    def open_section(self, index):
        if self.activate is not None:
            self.activate(index)
        else:
            self.tabs.setCurrentIndex(index)

    def sync_selection(self, index):
        index = self.aliases.get(index, index)
        for tab in range(self.count()):
            if self.tabData(tab) == index:
                blocker = QtCore.QSignalBlocker(self)
                self.setCurrentIndex(tab)
                del blocker
                break
