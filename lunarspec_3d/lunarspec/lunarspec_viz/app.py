"""Qt application: PyVista 3D Moon (pyvistaqt) + controls + Matplotlib spectra."""
import sys
import numpy as np
from qtpy import QtCore, QtGui, QtWidgets
from qtpy.QtCore import Qt
from pyvistaqt import QtInteractor
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure

from .config import CLASS_ORDER, CLASS_COLORS
from .geometry import lonlat_to_xyz, xyz_to_lonlat, format_lonlat, MOON_RADIUS_KM
from .session import LunarSpecSession
from .viewer import create_scene
from .spectra_plot import build_figure, info_html
from .classifier import assign_display_class


def _hex(c):
    return "#%02x%02x%02x" % tuple(int(255 * v) for v in c)


class MainWindow(QtWidgets.QMainWindow):
    def __init__(self, cfg, session):
        super().__init__()
        self.cfg, self.S = cfg, session
        self.setWindowTitle("LunarSpec 3D - M3 mineral exploration")
        self.resize(1700, 980)
        self.result = None
        self.pl = QtInteractor(self)
        self.setCentralWidget(self.pl.interactor)
        self.scene = create_scene(self.pl, cfg, session, log=self.log, progress=None)
        self.scene._pump = QtWidgets.QApplication.processEvents
        self.scene.install_interaction(on_pick=self.on_pick, on_hover=self.on_hover,
                                       pump=QtWidgets.QApplication.processEvents)
        self._build_controls()
        self._build_analysis()
        self.statusBar().showMessage("Ready. Drag to rotate, wheel to zoom, click the surface to analyse.")
        self.timer = QtCore.QTimer(self); self.timer.timeout.connect(self._tick); self.timer.start(120)
        self.scene.update_view_dependent(force=True)
        self.go_to_coverage()
        self._refresh_summary()

    def log(self, *a, **k):
        print(*a, **{kk: v for kk, v in k.items() if kk != "end"})

    # ---------------------------------------------------------------- UI
    def _build_controls(self):
        dock = QtWidgets.QDockWidget("Controls", self)
        dock.setFeatures(QtWidgets.QDockWidget.DockWidgetMovable)
        scroll = QtWidgets.QScrollArea(); scroll.setWidgetResizable(True)
        w = QtWidgets.QWidget(); v = QtWidgets.QVBoxLayout(w)

        # search
        g = QtWidgets.QGroupBox("Crater search"); gl = QtWidgets.QHBoxLayout(g)
        self.search = QtWidgets.QLineEdit(); self.search.setPlaceholderText("e.g. Tycho, Copernicus, Aristarchus")
        comp = QtWidgets.QCompleter(self.scene.craters.names); comp.setCaseSensitivity(Qt.CaseInsensitive)
        comp.setFilterMode(Qt.MatchContains); self.search.setCompleter(comp)
        b = QtWidgets.QPushButton("Go"); gl.addWidget(self.search); gl.addWidget(b)
        self.search.returnPressed.connect(self.do_search); b.clicked.connect(self.do_search)
        v.addWidget(g)

        # coordinates
        g = QtWidgets.QGroupBox("Coordinates (lat / lon, east positive)"); f = QtWidgets.QFormLayout(g)
        self.lat_in = QtWidgets.QDoubleSpinBox(); self.lat_in.setRange(-90, 90); self.lat_in.setDecimals(4)
        self.lon_in = QtWidgets.QDoubleSpinBox(); self.lon_in.setRange(-180, 360); self.lon_in.setDecimals(4)
        self.lat_in.setSuffix(" \u00b0"); self.lon_in.setSuffix(" \u00b0")
        f.addRow("Latitude", self.lat_in); f.addRow("Longitude", self.lon_in)
        row = QtWidgets.QHBoxLayout()
        b1 = QtWidgets.QPushButton("Go to && analyse"); b1.clicked.connect(self.go_coords)
        b2 = QtWidgets.QPushButton("M3 coverage"); b2.clicked.connect(self.go_to_coverage)
        row.addWidget(b1); row.addWidget(b2); f.addRow(row)
        v.addWidget(g)

        # navigation
        g = QtWidgets.QGroupBox("Navigation"); gl = QtWidgets.QGridLayout(g)
        def tb(text, fn, tip):
            t = QtWidgets.QToolButton(); t.setText(text); t.setToolTip(tip); t.setAutoRepeat(True)
            t.setAutoRepeatInterval(60); t.clicked.connect(fn); t.setMinimumSize(40, 34); return t
        gl.addWidget(tb("\u25b2", lambda: self.scene.nudge(1, 0), "Move north"), 0, 1)
        gl.addWidget(tb("\u25c0", lambda: self.scene.nudge(0, -1), "Move west"), 1, 0)
        gl.addWidget(tb("\u25bc", lambda: self.scene.nudge(-1, 0), "Move south"), 1, 1)
        gl.addWidget(tb("\u25b6", lambda: self.scene.nudge(0, 1), "Move east"), 1, 2)
        gl.addWidget(tb("+", lambda: self.scene.zoom(1.25), "Zoom in"), 0, 3)
        gl.addWidget(tb("\u2212", lambda: self.scene.zoom(1 / 1.25), "Zoom out"), 1, 3)
        r = QtWidgets.QPushButton("Reset view"); r.clicked.connect(self.scene.reset_view)
        n = QtWidgets.QPushButton("North up"); n.clicked.connect(self.scene.level_north_up)
        gl.addWidget(r, 2, 0, 1, 2); gl.addWidget(n, 2, 2, 1, 2)
        self.style = QtWidgets.QComboBox(); self.style.addItems(["Trackball (drag)", "Joystick (hold)"])
        self.style.currentIndexChanged.connect(lambda i: self.scene.enable_style(i == 1))
        gl.addWidget(self.style, 3, 0, 1, 4)
        v.addWidget(g)

        # layers
        g = QtWidgets.QGroupBox("Layers"); gl = QtWidgets.QVBoxLayout(g)
        def cb(text, fn, on=True):
            c = QtWidgets.QCheckBox(text); c.setChecked(on); c.toggled.connect(fn); gl.addWidget(c); return c
        cb("Original lunar surface texture", self.scene.set_texture_visible, self.scene.has_texture)
        if not self.scene.has_texture:
            gl.itemAt(0).widget().setEnabled(False)
        cb("Lat/lon graticule", self.scene.set_graticule_visible)
        cb("Craters", self.scene.set_craters_visible)
        cb("M3 observation coverage", self.scene.set_coverage_visible)
        cb("Mineral overlay", self.scene.set_overlay_visible)
        row = QtWidgets.QHBoxLayout(); row.addWidget(QtWidgets.QLabel("Overlay opacity"))
        s = QtWidgets.QSlider(Qt.Horizontal); s.setRange(10, 100); s.setValue(100)
        s.valueChanged.connect(lambda x: self.scene.set_overlay_opacity(x / 100)); row.addWidget(s); gl.addLayout(row)
        v.addWidget(g)

        # mineral filters
        g = QtWidgets.QGroupBox("Mineral visibility"); gl = QtWidgets.QVBoxLayout(g)
        self.class_boxes, self.class_labels = {}, {}
        for name in CLASS_ORDER:
            c = QtWidgets.QCheckBox(); c.setChecked(True)
            c.setText(name); c.setStyleSheet(f"QCheckBox {{ color:{_hex(CLASS_COLORS[name])}; font-weight:bold; }}")
            c.toggled.connect(lambda on, n=name: self.scene.set_class_visible(n, on))
            gl.addWidget(c); self.class_boxes[name] = c
        v.addWidget(g)

        # library + rules
        g = QtWidgets.QGroupBox("Reference library"); f = QtWidgets.QFormLayout(g)
        self.map_lib = QtWidgets.QComboBox(); self.map_lib.addItems(self.S.library_names)
        self.map_lib.currentTextChanged.connect(self.change_map_library)
        f.addRow("Map classified with", self.map_lib)
        self.cmp_lib = QtWidgets.QComboBox(); self.cmp_lib.addItems(["Both", "USGS", "RELAB"])
        if "RELAB" not in self.S.libraries:
            for i in (0, 2):
                self.cmp_lib.model().item(i).setEnabled(False)
            self.cmp_lib.setCurrentText("USGS")
            f.addRow(QtWidgets.QLabel("<i>RELAB not loaded (see README)</i>"))
        self.cmp_lib.currentTextChanged.connect(lambda _: self.refresh_analysis())
        f.addRow("Spectra comparison", self.cmp_lib)
        v.addWidget(g)

        g = QtWidgets.QGroupBox("Display rules (applied to real results)"); f = QtWidgets.QFormLayout(g)
        self.sam_on = QtWidgets.QCheckBox("Unknown if best SAM >"); self.sam_on.setChecked(self.cfg.sam_unknown_threshold is not None)
        self.sam_val = QtWidgets.QDoubleSpinBox(); self.sam_val.setRange(0.001, 1.6); self.sam_val.setDecimals(3)
        self.sam_val.setSingleStep(0.005); self.sam_val.setValue(self.cfg.sam_unknown_threshold or 0.2); self.sam_val.setSuffix(" rad")
        self.pyx = QtWidgets.QDoubleSpinBox(); self.pyx.setRange(0, 0.5); self.pyx.setDecimals(4)
        self.pyx.setSingleStep(0.0025); self.pyx.setValue(self.cfg.pyroxene_margin); self.pyx.setSuffix(" rad")
        self.pyx.setToolTip("|best opx SAM - best cpx/augite SAM| below this => undifferentiated Pyroxene (blue). 0 = off")
        for wdg in (self.sam_on,):
            wdg.toggled.connect(self.apply_rules)
        self.sam_val.valueChanged.connect(self.apply_rules); self.pyx.valueChanged.connect(self.apply_rules)
        f.addRow(self.sam_on, self.sam_val); f.addRow("Pyroxene margin", self.pyx)
        v.addWidget(g)
        v.addStretch(1)
        scroll.setWidget(w); dock.setWidget(scroll); dock.setMinimumWidth(310)
        self.addDockWidget(Qt.LeftDockWidgetArea, dock)

    def _build_analysis(self):
        dock = QtWidgets.QDockWidget("Selected location", self)
        dock.setFeatures(QtWidgets.QDockWidget.DockWidgetMovable)
        w = QtWidgets.QWidget(); v = QtWidgets.QVBoxLayout(w)
        self.info = QtWidgets.QTextBrowser(); self.info.setMinimumHeight(230); self.info.setOpenLinks(False)
        self.fig = Figure(figsize=(6.2, 7.0), dpi=100)
        self.canvas = FigureCanvasQTAgg(self.fig)
        v.addWidget(self.info, 2); v.addWidget(self.canvas, 5)
        dock.setWidget(w); dock.setMinimumWidth(520)
        self.addDockWidget(Qt.RightDockWidgetArea, dock)
        self.refresh_analysis()

    # ---------------------------------------------------------------- behaviour
    def _tick(self):
        try:
            self.scene.update_view_dependent()
            self.pl.render()      # labels/graticule rebuilt lazily -> redraw
        except Exception:
            pass

    def on_hover(self, ll):
        if ll is None:
            return
        lat, lon = ll
        _, _, alt = self.scene.view_state()
        self.statusBar().showMessage(f"{format_lonlat(lat, lon)}     altitude {alt:,.0f} km")

    def on_pick(self, lat, lon):
        self.select(lat, lon)

    def do_search(self):
        text = self.search.text().strip()
        hits = self.scene.craters.search(text)
        if hits.empty:
            self.statusBar().showMessage(f"No crater matches '{text}'."); return
        r = hits.iloc[0]
        extra = f" ({len(hits)} matches, showing best)" if len(hits) > 1 else ""
        self.statusBar().showMessage(f"{r['name']}: {format_lonlat(r.lat, r.lon360)}, {r.diameter_km:.0f} km{extra}")
        self.scene.fly_to(r.lat, r.lon360, self.scene.craters.view_altitude_km(r.diameter_km))
        self.select(r.lat, r.lon360, fly=False)

    def go_coords(self):
        self.select(self.lat_in.value(), self.lon_in.value(), fly=True)

    def go_to_coverage(self):
        o = self.S.obs_set.observations[0]
        v = o.valid_coordinates
        step = max(1, o.rows // 400)
        pts = lonlat_to_xyz(o.latitude_map[::step][v[::step]], o.longitude_map[::step][v[::step]])
        c = pts.mean(0); c /= np.linalg.norm(c)
        span_km = float(np.linalg.norm(pts - c, axis=1).max()) * 2 * MOON_RADIUS_KM
        lat, lon = xyz_to_lonlat(c)
        self.scene.fly_to(float(lat), float(lon), float(np.clip(span_km * 1.6, 60, 8000)))

    def select(self, lat, lon, fly=False):
        QtWidgets.QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            self.lat_in.setValue(float(lat)); self.lon_in.setValue(float(((lon + 180) % 360) - 180))
            self.result = self.S.analyze(lat, lon)
            near = self.result.get("nearest")
            m3 = (near["lat"], near["lon"]) if near and self.result["status"] == "ok" else None
            self.scene.set_selection((lat, lon), m3)
            if fly:
                _, _, alt = self.scene.view_state()
                self.scene.fly_to(lat, lon, min(alt, 150.0) if alt > 150 else alt)
            self.refresh_analysis()
        except Exception as e:
            self.info.setHtml(f"<span style='color:#c00'>Analysis failed: {type(e).__name__}: {e}</span>")
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()

    def refresh_analysis(self):
        mode = self.cmp_lib.currentText()
        self.info.setHtml(info_html(self.result, self.S, mode))
        build_figure(self.result, mode, self.fig)
        try:
            self.fig.subplots_adjust(left=0.14, right=0.97, top=0.92, bottom=0.08)
        except Exception:
            pass
        self.canvas.draw_idle()

    def apply_rules(self, *_):
        thr = self.sam_val.value() if self.sam_on.isChecked() else None
        self.scene.set_display_rules(sam_threshold=thr, pyroxene_margin=self.pyx.value())
        self._refresh_summary()

    def change_map_library(self, lib):
        if not lib:
            return
        QtWidgets.QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            if lib not in self.scene.maps:
                self.scene.maps[lib] = self.S.classify_all(lib)
            self.scene.set_map_library(lib, self.scene.maps[lib])
            self._refresh_summary()
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()

    def _refresh_summary(self):
        c = self.scene.class_counts(); tot = sum(c.values())
        self.setWindowTitle(f"LunarSpec 3D - map: {self.scene.library}, {tot:,} classified cells  " +
                            "  ".join(f"{k}:{v}" for k, v in c.items() if v))


def run_app(cfg):
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)
    try:
        session = LunarSpecSession(cfg)
    except Exception as e:
        QtWidgets.QMessageBox.critical(None, "LunarSpec", f"Could not load project data:\n\n{e}")
        print(e); return 1
    win = MainWindow(cfg, session); win.show()
    return app.exec_() if hasattr(app, "exec_") else app.exec()
