"""Shared solver selection in Study and the physics editor."""

from PySide6 import QtWidgets as W
from PySide6.QtCore import QSignalBlocker

from . import backends


def configure_backend(combo, selected):
    """Preserve requests from other machines, including older GPU aliases."""
    with QSignalBlocker(combo):
        if not combo.count():
            combo.setView(W.QListView(combo))
            combo.view().setStyleSheet(
                "QAbstractItemView::item {padding:4px;} "
                "QAbstractItemView::item:disabled {color:#7a8997;}"
            )
            for key, label in backends.LABELS.items():
                combo.addItem(label, key)
        # The Study panel persists across projects, so remove any previous alias.
        while combo.count() > len(backends.LABELS):
            combo.removeItem(combo.count() - 1)
        if selected not in backends.LABELS:
            combo.addItem(selected, selected)
        combo.setCurrentIndex(combo.findData(selected))
        for row in range(combo.count()):
            item = combo.model().item(row)
            reason = backends.unavailable_reason(combo.itemData(row))
            item.setToolTip(reason)
            item.setEnabled(not reason)
