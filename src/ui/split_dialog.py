"""Manual split dialog: choose feature, cut-off / category subset / NaN-vs-filled,
and the NaN routing policy."""
from __future__ import annotations

import numpy as np
import pandas as pd
from PyQt6.QtWidgets import (QDialog, QDialogButtonBox,
                             QDoubleSpinBox, QFormLayout, QGroupBox,
                             QHBoxLayout, QLabel, QLineEdit, QListWidget,
                             QListWidgetItem, QPushButton, QRadioButton,
                             QVBoxLayout, QWidget)
from .feature_list import FeatureListPanel

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QColor
from core.dtypes import TYPE_ICONS, TYPE_LABEL_COLOR, ColumnType
from core.splitter import (NAN_POLICIES, SplitCandidate, best_cutoff_for_feature,
                           best_subset_for_feature, fmt_num)


class SplitDialog(QDialog):
    def __init__(self, df: pd.DataFrame, features: list[str],
                 types: dict[str, ColumnType], metric, blocked: set[str],
                 target: str = "", min_leaf: int = 1,
                 parent=None):
        super().__init__(parent)
        self.setWindowTitle("Manual split")
        self.df, self.types, self.metric = df, types, metric
        self.target = target
        self.min_leaf = min_leaf
        self.features = [f for f in features if f not in blocked]
        self.resize(880, 620)
        self._feature: str | None = self.features[0] if self.features else None
        root = QVBoxLayout(self)
        body = QHBoxLayout()
        # левая колонка: поиск / фильтр / сортировка фич
        self.feat_panel = FeatureListPanel(self.features, self.types)
        self.feat_panel.feature_picked.connect(self._on_feature_name)
        self.feat_panel.setMinimumWidth(300)
        body.addWidget(self.feat_panel, 1)
        # правая колонка: форма + группы
        right = QVBoxLayout()
        form = QFormLayout()
        self.feature_lbl = QLabel()
        if self._feature:
            self.feature_lbl.setText(
                f"<span style='color:{TYPE_LABEL_COLOR}'>"
                f"{TYPE_ICONS[self.types[self._feature]]}</span> {self._feature}")
        form.addRow("Feature:", self.feature_lbl)
        self.nan_label = QLabel()
        form.addRow(self.nan_label)
        right.addLayout(form)
        body.addLayout(right, 2)
        root.addLayout(body)
        # numeric area
        self.num_group = QGroupBox("Numeric split")
        nl = QVBoxLayout(self.num_group)
        self.rb_cut = QRadioButton("Cut-off")
        self.rb_cut.setChecked(True)
        self.rb_nan = QRadioButton("NaN vs filled values")
        self.cutoff = QDoubleSpinBox()
        self.cutoff.setDecimals(6)
        self.cutoff.setRange(-1e15, 1e15)
        # --- строка: cut-off + кнопка авто-подбора ---
        cut_row = QHBoxLayout()
        cut_row.addWidget(self.cutoff, stretch=1)
        self.btn_auto = QPushButton("auto best")
        self.btn_auto.setToolTip(
            "Automatically pick the cut-off with the highest gain\n"
            "for the selected feature (uses min leaf from tree settings).")
        self.btn_auto.clicked.connect(self._auto_cutoff)
        cut_row.addWidget(self.btn_auto)
        # ---
        nl.addWidget(self.rb_cut)
        nl.addLayout(cut_row)
        nl.addWidget(self.rb_nan)
        right.addWidget(self.num_group)
        # categorical area
        self.cat_group = QGroupBox("Values going to the LEFT child "
                                   "(all others go right)")
        cl = QVBoxLayout(self.cat_group)
        self.cat_search = QLineEdit()
        self.cat_search.setPlaceholderText("Filter values…")
        self.cat_search.setClearButtonEnabled(True)
        self.cat_search.textChanged.connect(self._filter_cats)
        cl.addWidget(self.cat_search)
        self.cat_list = QListWidget()
        cl.addWidget(self.cat_list)
        cat_btns = QHBoxLayout()
        for label, on in (("All", True), ("None", False)):
            b = QPushButton(label)
            b.clicked.connect(lambda _, o=on: self._bulk_cats(o))
            cat_btns.addWidget(b)
        self.btn_cat_auto = QPushButton("Auto")
        self.btn_cat_auto.setToolTip(
            "Automatically pick the subset of categories with the highest gain\n"
            "for the selected feature (same ordering algorithm as split_best,\n"
            "restricted to one variable; uses min leaf from tree settings).")
        self.btn_cat_auto.clicked.connect(self._auto_subset)
        cat_btns.addWidget(self.btn_cat_auto)
        cat_btns.addStretch()
        cl.addLayout(cat_btns)
        right.addWidget(self.cat_group)
        self.auto_lbl = QLabel("")          # подпись авто-подбора (общая)
        self.auto_lbl.setWordWrap(True)
        self.auto_lbl.setStyleSheet("color:#2a6a2a; font-style:italic;")
        right.addWidget(self.auto_lbl)
        # NaN policy
        self.nan_group = QGroupBox("NaN handling")
        gl = QVBoxLayout(self.nan_group)
        self.nan_radios: dict[str, QRadioButton] = {}
        labels = {
            "separate": "Separate NaN child (third branch — NaN rows stay)",
            "left":     "Send NaN to the LEFT child",
            "right":    "Send NaN to the RIGHT child",
            "ignore":   "Ignore — DROP NaN rows from both children "
                        "(they will NOT appear in this subtree)",
        }
        for key in ("separate", "left", "right", "ignore"):
            rb = QRadioButton(labels[key])
            self.nan_radios[key] = rb
            gl.addWidget(rb)
        self.nan_radios["separate"].setChecked(True)
        right.addWidget(self.nan_group)
        self.nan_hint = QLabel()
        self.nan_hint.setWordWrap(True)
        self.nan_hint.setStyleSheet(
            "color:#555; font-style:italic; background:#f5f7fa;"
            "padding:4px; border-radius:4px;")
        right.addWidget(self.nan_hint)
        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok
                              | QDialogButtonBox.StandardButton.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        root.addWidget(bb)
        if self._feature:
            self._on_feature_name(self._feature)


    def _on_feature_name(self, feat: str):
        self._feature = feat
        self.feature_lbl.setText(
            f"<span style='color:{TYPE_LABEL_COLOR}'>"
            f"{TYPE_ICONS[self.types[feat]]}</span> {feat}")
        x = self.df[feat]
        n_nan = int(x.isna().sum())
        pct = 100.0 * n_nan / max(len(x), 1)
        self.nan_label.setText(f"NaN in feature: {n_nan} rows ({pct:.1f}%)")
        # если NaN нет — блок обработки неактуален
        self.nan_group.setEnabled(n_nan > 0)
        if n_nan == 0:
            self.nan_hint.setText(
                "No NaN in this feature — NaN handling does not apply.")
            self.nan_radios["ignore"].setChecked(True)
        else:
            if self.nan_radios["ignore"].isChecked():
                self.nan_radios["separate"].setChecked(True)
            self.nan_hint.setText(
                f"This feature has {n_nan} NaN rows ({pct:.1f}%). "
                "• Separate → they form a third child (no rows lost). "
                "• Left/Right → they join one of the two value children. "
                "• Ignore → they are dropped and will not appear in any child "
                "(the subtree below loses those observations).")
        self.auto_lbl.clear()
        self.auto_lbl.setStyleSheet("color:#2a6a2a; font-style:italic;")
        is_num = self.types[feat] != ColumnType.CATEGORICAL
        self.num_group.setVisible(is_num)
        self.cat_group.setVisible(not is_num)
        # авто-подбор cut-off доступен только для числовой переменной
        self.btn_auto.setEnabled(is_num)
        if is_num:
            xv = pd.to_numeric(x, errors="coerce")
            if xv.notna().any():
                lo, hi = float(xv.min()), float(xv.max())
                self.cutoff.setRange(lo - (hi - lo) * 0.1 - 1,
                                     hi + (hi - lo) * 0.1 + 1)
                is_int = bool((xv % 1 == 0).all())
                self.cutoff.setDecimals(0 if is_int else 6)
                self.cutoff.setValue(float(xv.median()))
        else:
            self.cat_list.clear()
            for v in sorted(x.dropna().astype("string").unique().tolist()):
                item = QListWidgetItem(str(v))
                item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
                item.setCheckState(Qt.CheckState.Unchecked)
                self.cat_list.addItem(item)

    def nan_route(self) -> str:
        for key, rb in self.nan_radios.items():
            if rb.isChecked():
                return key
        return "ignore"

    def build_candidate(self) -> SplitCandidate | None:
        feat = self._feature
        if feat is None:
            return None
        route = self.nan_route()
        is_num = self.types[feat] != ColumnType.CATEGORICAL
        x = self.df[feat]
        n_nan = int(x.isna().sum())
        if is_num and self.rb_nan.isChecked():
            return SplitCandidate(feat, "nan_split", nan_route=route,
                                  nan_rows=n_nan, metric=self.metric)
        if is_num:
            return SplitCandidate(feat, "numeric_cutoff",
                                  cutoff=self.cutoff.value(),
                                  nan_route=route, nan_rows=n_nan,
                                  metric=self.metric)
        cats = [self.cat_list.item(i).text()
                for i in range(self.cat_list.count())
                if self.cat_list.item(i).checkState() == Qt.CheckState.Checked]
        if not cats:
            return None
        return SplitCandidate(feat, "categorical_subset", categories=cats,
                              nan_route=route, nan_rows=n_nan,
                              metric=self.metric)

    def _filter_cats(self, text: str):
        t = text.strip().lower()
        for i in range(self.cat_list.count()):
            self.cat_list.item(i).setHidden(
                t not in self.cat_list.item(i).text().lower())

    def _bulk_cats(self, on: bool):
        for i in range(self.cat_list.count()):
            if not self.cat_list.item(i).isHidden():
                self.cat_list.item(i).setCheckState(
                    Qt.CheckState.Checked if on else Qt.CheckState.Unchecked)

    def _auto_cutoff(self):
        """Подставить лучший cut-off по выбранной переменной."""
        if not self._feature:
            return
        if not self.target:
            self.auto_lbl.setStyleSheet("color:#a03030; font-style:italic;")
            self.auto_lbl.setText("target column is not set — cannot compute gain.")
            return
        # авто-подбор имеет смысл только для числового сплита по cut-off,
        # а не для "NaN vs filled values"
        self.rb_cut.setChecked(True)
        cut, gain = best_cutoff_for_feature(
            self.df, self._feature, self.target,
            self.metric, self.min_leaf)
        if cut is None:
            self.auto_lbl.setStyleSheet("color:#a03030; font-style:italic;")
            self.auto_lbl.setText(
                "No valid cut-off: feature is constant or min leaf "
                f"{self.min_leaf} cannot be satisfied.")
            return
        self.auto_lbl.setStyleSheet("color:#2a6a2a; font-style:italic;")
        # важно: для целых колонок спинбокс стоит в decimals=0 и округлил бы
        # середину интервала (например 2.5 -> 2/3) — ломая сплит.
        # Временно разрешаем 6 знаков, чтобы подставить точное значение.
        self.cutoff.setDecimals(6)
        self.cutoff.setValue(cut)
        self.auto_lbl.setText(
            f"auto cut-off: {fmt_num(cut)}  (gain = {gain:.4f})")

    def _auto_subset(self):
        """Подставить лучший subset категорий по выбранной переменной."""
        if not self._feature:
            return
        if not self.target:
            self.auto_lbl.setStyleSheet("color:#a03030; font-style:italic;")
            self.auto_lbl.setText("target column is not set — cannot compute gain.")
            return
        subset, gain_v = best_subset_for_feature(
            self.df, self._feature, self.target,
            self.metric, self.min_leaf)
        if subset is None:
            self.auto_lbl.setStyleSheet("color:#a03030; font-style:italic;")
            self.auto_lbl.setText(
                "No valid split: feature is constant, or min leaf "
                f"{self.min_leaf} cannot be satisfied.")
            return
        wanted = set(map(str, subset))
        # отмечаем ВСЕ элементы списка, включая скрытые поиском
        for i in range(self.cat_list.count()):
            item = self.cat_list.item(i)
            item.setCheckState(Qt.CheckState.Checked
                               if item.text() in wanted
                               else Qt.CheckState.Unchecked)
        self.auto_lbl.setStyleSheet("color:#2a6a2a; font-style:italic;")
        self.auto_lbl.setText(
            f"auto subset: {{{', '.join(subset)}}}  (gain = {gain_v:.4f})")


