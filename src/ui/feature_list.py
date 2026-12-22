# src/ui/feature_list.py
"""Searchable, sortable, filterable column list.

Used by: SniffPreviewDialog (type overrides), TreeSetupDialog (feature
selection), NodeWidget lock panel (blocked features), SplitDialog
(feature choice). One widget — one UX everywhere.
"""
from __future__ import annotations

from PyQt6.QtCore import (QAbstractTableModel, QModelIndex,
                          QSortFilterProxyModel, Qt, pyqtSignal)
from PyQt6.QtGui import QColor
from PyQt6.QtWidgets import (QComboBox, QHBoxLayout, QHeaderView, QLabel,
                             QLineEdit, QPushButton, QStyledItemDelegate,
                             QTableView, QVBoxLayout, QWidget)

from core.dtypes import TYPE_ICONS, TYPE_LABEL_COLOR, ColumnType

_TYPE_ORDER = {ColumnType.NUMERIC: 0, ColumnType.DATE: 1, ColumnType.CATEGORICAL: 2}
_TYPE_LABELS = ["All types", "Numeric", "Date", "Categorical"]
_TYPE_BY_LABEL = {"Numeric": ColumnType.NUMERIC, "Date": ColumnType.DATE,
                  "Categorical": ColumnType.CATEGORICAL}


class FeatureModel(QAbstractTableModel):
    COL_STATE, COL_NAME, COL_TYPE = 0, 1, 2
    NAME_ROLE = Qt.ItemDataRole.UserRole + 1        # name, any column
    TYPE_ORDER_ROLE = Qt.ItemDataRole.UserRole + 2  # int for sorting
    TYPE_VALUE_ROLE = Qt.ItemDataRole.UserRole + 3  # current type value

    toggled = pyqtSignal(str, bool)        # name, checked
    type_changed = pyqtSignal(str, ColumnType)
    checked_changed = pyqtSignal()

    def __init__(self, features, types, checkable=False, checked=None,
                 editable_types=False, parent=None):
        super().__init__(parent)
        self.features = list(features)
        self.types = dict(types)
        self.checkable = checkable
        self.editable_types = editable_types
        self._checked = set(checked or ())

    # ------------------------------------------------- внешние методы
    def set_data(self, features, types):
        """Полная замена данных (SniffPreview refresh) с сохранением чеков."""
        keep = self._checked & set(features)
        self.beginResetModel()
        self.features = list(features)
        self.types = dict(types)
        self._checked = keep
        self.endResetModel()
        self.checked_changed.emit()

    def checked_features(self):
        return [f for f in self.features if f in self._checked]

    def is_checked(self, name):
        return name in self._checked

    def set_checked(self, name, on):
        if on:
            self._checked.add(name)
        else:
            self._checked.discard(name)
        idx = self.index(self.features.index(name), self.COL_STATE)
        self.dataChanged.emit(idx, idx)
        self.toggled.emit(name, on)
        self.checked_changed.emit()

    def feature_at(self, row):
        return self.features[row]

    # ------------------------------------------------- plumbing Qt
    def rowCount(self, parent=QModelIndex()):
        return len(self.features)

    def columnCount(self, parent=QModelIndex()):
        return 3

    def flags(self, index):
        f = Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable
        if not index.isValid():
            return f
        if index.column() == self.COL_STATE and self.checkable:
            f |= Qt.ItemFlag.ItemIsUserCheckable
        if index.column() == self.COL_TYPE and self.editable_types:
            f |= Qt.ItemFlag.ItemIsEditable
        return f

    def data(self, index, role=Qt.ItemDataRole.DisplayRole):
        if not index.isValid():
            return None
        r, c = index.row(), index.column()
        name = self.features[r]
        if role == Qt.ItemDataRole.DisplayRole:
            if c == self.COL_NAME:
                return name
            if c == self.COL_TYPE:
                return TYPE_ICONS.get(self.types.get(name), "?")
            return None
        if c == self.COL_STATE and self.checkable \
                and role == Qt.ItemDataRole.CheckStateRole:
            return (Qt.CheckState.Checked if name in self._checked
                    else Qt.CheckState.Unchecked)
        if role == self.NAME_ROLE:
            return name
        if role == self.TYPE_ORDER_ROLE:
            return _TYPE_ORDER.get(self.types.get(name), 9)
        if role == self.TYPE_VALUE_ROLE and c == self.COL_TYPE:
            return self.types.get(name)
        if role == Qt.ItemDataRole.ForegroundRole and c == self.COL_TYPE:
            return QColor(TYPE_LABEL_COLOR)
        return None

    def setData(self, index, value, role=Qt.ItemDataRole.EditRole):
        if not index.isValid():
            return False
        name = self.features[index.row()]
        if index.column() == self.COL_STATE and role == Qt.ItemDataRole.CheckStateRole:
            self.set_checked(name, Qt.CheckState(value) == Qt.CheckState.Checked)
            return True
        if index.column() == self.COL_TYPE and role == Qt.ItemDataRole.EditRole:
            self.types[name] = ColumnType(value)
            self.type_changed.emit(name, self.types[name])
            self.dataChanged.emit(index, index)
            return True
        return False

    def headerData(self, section, orientation, role=Qt.ItemDataRole.DisplayRole):
        if orientation == Qt.Orientation.Horizontal and role == Qt.ItemDataRole.DisplayRole:
            return ("", "Feature", "Type")[section]
        return None


class FeatureProxy(QSortFilterProxyModel):
    """Поиск по подстроке + фильтры по типу и по состоянию чекбокса."""

    def __init__(self):
        super().__init__()
        self.text = ""
        self.type_filter: ColumnType | None = None
        self.state_filter: bool | None = None

    def filterAcceptsRow(self, row, parent):
        m: FeatureModel = self.sourceModel()
        name = m.feature_at(row)
        if self.text.lower() not in name.lower():
            return False
        if self.type_filter is not None and m.types.get(name) != self.type_filter:
            return False
        if self.state_filter is not None and m.is_checked(name) != self.state_filter:
            return False
        return True

    def lessThan(self, l, r):
        m: FeatureModel = self.sourceModel()
        if l.column() == FeatureModel.COL_TYPE and r.column() == FeatureModel.COL_TYPE:
            # по типу, внутри типа — по имени
            lo, ro = m.data(l, m.TYPE_ORDER_ROLE), m.data(r, m.TYPE_ORDER_ROLE)
            if lo != ro:
                return lo < ro
        ln = str(m.data(l, m.NAME_ROLE)).lower()
        rn = str(m.data(r, m.NAME_ROLE)).lower()
        return ln < rn


class TypeComboDelegate(QStyledItemDelegate):
    """Редактор типа (combo) для колонки Type, когда editable_types=True."""

    def createEditor(self, parent, option, index):
        combo = QComboBox(parent)
        combo.addItems([t.value for t in ColumnType])
        return combo

    def setEditorData(self, editor, index):
        editor.setCurrentText(index.data(FeatureModel.TYPE_VALUE_ROLE) or "")

    def setModelData(self, editor, model, index):
        model.setData(index, editor.currentText(), Qt.ItemDataRole.EditRole)


class FeatureListPanel(QWidget):
    """Поиск + фильтр по типу (+ фильтр по чекбоксу) + сортируемая таблица."""
    feature_picked = pyqtSignal(str)   # режим одиночного выбора (SplitDialog)
    selection_changed = pyqtSignal()

    def __init__(self, features, types, checkable=False, checked=None,
                 editable_types=False, parent=None):
        super().__init__(parent)
        self.model = FeatureModel(features, types, checkable, checked, editable_types)
        self.proxy = FeatureProxy()
        self.proxy.setSourceModel(self.model)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(4)

        top = QHBoxLayout()
        self.search = QLineEdit()
        self.search.setPlaceholderText("Search…")
        self.search.setClearButtonEnabled(True)
        self.search.textChanged.connect(self._apply)
        self.type_combo = QComboBox()
        self.type_combo.addItems(_TYPE_LABELS)
        self.type_combo.currentIndexChanged.connect(self._apply)
        top.addWidget(self.search, 1)
        top.addWidget(self.type_combo)
        self.state_combo = None
        if checkable:
            self.state_combo = QComboBox()
            self.state_combo.addItems(["All", "Checked only", "Unchecked only"])
            self.state_combo.currentIndexChanged.connect(self._apply)
            top.addWidget(self.state_combo)
        lay.addLayout(top)

        self.view = QTableView()
        self.view.setModel(self.proxy)
        self.view.verticalHeader().setVisible(False)
        self.view.verticalHeader().setDefaultSectionSize(24)
        self.view.setColumnWidth(FeatureModel.COL_STATE, 26)
        self.view.setColumnWidth(FeatureModel.COL_TYPE, 110)
        self.view.horizontalHeader().setSectionResizeMode(
            FeatureModel.COL_NAME, QHeaderView.ResizeMode.Stretch)
        self.view.setSortingEnabled(True)
        self.view.sortByColumn(FeatureModel.COL_NAME, Qt.SortOrder.AscendingOrder)
        self.view.setEditTriggers(QTableView.EditTrigger.NoEditTriggers)
        if editable_types:
            self.view.setItemDelegateForColumn(FeatureModel.COL_TYPE, TypeComboDelegate(self.view))
            self.view.setEditTriggers(QTableView.EditTrigger.DoubleClicked)
        if not checkable:
            self.view.clicked.connect(self._emit_picked)
        lay.addWidget(self.view, 1)

        if checkable:
            bulk = QHBoxLayout()
            bulk.addWidget(QLabel("With shown:"))
            for label, mode in (("All", "all"), ("None", "none"), ("Invert", "invert")):
                btn = QPushButton(label)
                btn.setFixedWidth(60)
                btn.clicked.connect(lambda _, m=mode: self._bulk(m))
                bulk.addWidget(btn)
            bulk.addStretch()
            lay.addLayout(bulk)

        self.counter = QLabel()
        lay.addWidget(self.counter)
        self.model.checked_changed.connect(self._update_counter)
        self.proxy.layoutChanged.connect(self._update_counter)
        self._update_counter()

    # -------------------------------------------------------- методы
    def set_data(self, features, types):
        self.model.set_data(features, types)

    def types_dict(self):
        return dict(self.model.types)

    def checked_features(self):
        return self.model.checked_features()

    def _apply(self):
        self.proxy.text = self.search.text()
        self.proxy.type_filter = _TYPE_BY_LABEL.get(self.type_combo.currentText())
        if self.state_combo is not None:
            i = self.state_combo.currentIndex()
            self.proxy.state_filter = None if i == 0 else (i == 1)
        self.proxy.invalidateFilter()

    def _emit_picked(self, index):
        if not index.isValid():
            return
        name = self.proxy.index(index.row(), FeatureModel.COL_NAME).data(
            self.model.NAME_ROLE)
        if name:
            self.feature_picked.emit(name)

    def _bulk(self, mode):
        for r in range(self.proxy.rowCount()):
            name = self.proxy.index(r, FeatureModel.COL_NAME).data(self.model.NAME_ROLE)
            cur = self.model.is_checked(name)
            new = {"all": True, "none": False, "invert": not cur}[mode]
            if new != cur:
                self.model.set_checked(name, new)

    def _update_counter(self):
        self.counter.setText(f"shown: {self.proxy.rowCount()} / {len(self.model.features)}")
        self.selection_changed.emit()
