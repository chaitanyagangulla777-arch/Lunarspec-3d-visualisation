"""
PyVista/VTK Moon scene.  Units are km (Moon radius 1737.4) so camera altitude is in km.

Layers (bottom -> top):  textured globe, M3 coverage fill, mineral overlay, coverage
outline, graticule (+labels), crater rings/labels, selection markers.
The scene is Qt-free: it only needs a pyvista plotter (BackgroundPlotter/QtInteractor
in the app, or an off-screen Plotter for screenshots/tests).
"""
import time
import numpy as np
import pyvista as pv
import vtk

from .config import CLASS_ORDER, CLASS_COLORS
from .geometry import (lonlat_to_xyz, xyz_to_lonlat, north_vector, lon_signed, MOON_RADIUS_KM)
from .classifier import assign_display_class, HIDDEN_ID

MIN_ALTITUDE_KM = 2.0
MAX_ALTITUDE_KM = 12000.0
FAVOURITE_CRATERS = {"Tycho", "Copernicus", "Aristarchus"}
HALF_FOV_TAN = np.tan(np.radians(15.0))          # camera view angle 30 deg


def _quads(nr, nc):
    idx = np.arange(nr * nc).reshape(nr, nc)
    a, b, c, d = idx[:-1, :-1], idx[:-1, 1:], idx[1:, 1:], idx[1:, :-1]
    return np.stack([np.full(a.size, 4), a.ravel(), b.ravel(), c.ravel(), d.ravel()], 1).ravel()


def _line_poly(points, lines):
    """PolyData with ONLY line cells (pv.PolyData(points) would also add a vertex per point)."""
    poly = pv.PolyData()
    poly.points = points
    poly.lines = lines
    return poly


class MineralLayer:
    """Cell-coloured quad mesh draped on the sphere from the real M3 LOC geometry."""

    def __init__(self, scene, obs, map_result):
        self.scene, self.obs, self.res = scene, obs, map_result
        R = scene.R
        s = map_result.stride
        nsr, nsc = len(map_result.rc), len(map_result.cc)
        rcor = np.minimum(np.arange(nsr + 1) * s, obs.rows - 1)
        ccor = np.minimum(np.arange(nsc + 1) * s, obs.columns - 1)
        lat = obs.latitude_map[np.ix_(rcor, ccor)]
        lon = obs.longitude_map[np.ix_(rcor, ccor)]
        pv_ok = obs.valid_coordinates[np.ix_(rcor, ccor)]
        unit = lonlat_to_xyz(np.where(pv_ok, lat, 0), np.where(pv_ok, lon, 0))
        unit[~pv_ok] = 0
        cell_ok = pv_ok[:-1, :-1] & pv_ok[1:, :-1] & pv_ok[:-1, 1:] & pv_ok[1:, 1:]
        # reject cells whose edges are implausibly long (bad LOC values / swath gaps)
        e1 = np.linalg.norm(unit[1:, :] - unit[:-1, :], axis=-1)
        e2 = np.linalg.norm(unit[:, 1:] - unit[:, :-1], axis=-1)
        emax = np.maximum.reduce([e1[:, :-1], e1[:, 1:], e2[:-1, :], e2[1:, :]])
        if cell_ok.any():
            cell_ok &= emax < 6 * np.median(emax[cell_ok]) + 1e-9
        self.cell_ok = cell_ok
        self.points = unit.reshape(-1, 3) * (R + 1.0)
        faces = _quads(nsr + 1, nsc + 1)
        self.mesh = pv.PolyData(self.points, faces)
        self.mesh.cell_data["cls"] = np.full(nsr * nsc, HIDDEN_ID, np.float32)
        self.actor = None
        self.fill_actor = None
        self.edge_actor = None

    def classes(self, sam_threshold, pyroxene_margin):
        r = self.res
        c = assign_display_class(r.sam_by_mineral, r.minerals, r.ok, sam_threshold, pyroxene_margin)
        c = c.astype(np.float32)
        c[~self.cell_ok] = HIDDEN_ID
        return c.ravel()

    def update(self, sam_threshold, pyroxene_margin):
        arr = self.classes(sam_threshold, pyroxene_margin)
        self.mesh.cell_data["cls"][:] = arr
        self.mesh.GetCellData().GetArray("cls").Modified()
        self.mesh.Modified()

    def class_counts(self):
        a = self.mesh.cell_data["cls"].astype(int)
        return {n: int((a == i).sum()) for i, n in enumerate(CLASS_ORDER)}


class MoonScene:
    def __init__(self, plotter, cfg, texture_rgb=None, craters=None, log=print):
        self.pl, self.cfg, self.log = plotter, cfg, log
        self.R = cfg.moon_radius_km
        self.craters = craters
        self.layers = []
        self.map_results = {}               # library -> {obs_name: MapResult}
        self.library = "USGS"
        self.sam_threshold = cfg.sam_unknown_threshold
        self.pyroxene_margin = cfg.pyroxene_margin
        self.class_visible = {n: True for n in CLASS_ORDER}
        self._grat_key = None
        self._label_key = None
        self._last_cam = None
        self._press = None
        self._pump = lambda: None
        self.on_pick = None
        self.on_hover = None
        self.pl.set_background("black", top="#0b1020")
        self._build_globe(texture_rgb)
        self._build_craters()
        self.reset_view(render=False)
        self.pl.renderer.AddObserver("StartEvent", self._on_render_start)

    # ------------------------------------------------------------------ globe
    def _build_globe(self, tex_rgb):
        nlat, nlon = 361, 721
        lat = np.linspace(-90, 90, nlat); lon = np.linspace(-180, 180, nlon)
        LON, LAT = np.meshgrid(lon, lat)
        pts = lonlat_to_xyz(LAT, LON, self.R).reshape(-1, 3)
        mesh = pv.PolyData(pts, _quads(nlat, nlon))
        mesh.active_texture_coordinates = np.column_stack(
            [((LON + 180) / 360).ravel(), ((LAT + 90) / 180).ravel()]).astype(np.float32)
        mesh.point_data["Normals"] = (pts / self.R).astype(np.float32)
        mesh.point_data.active_normals_name = "Normals"
        self.globe_mesh = mesh
        self.has_texture = tex_rgb is not None
        self.globe_plain = self.pl.add_mesh(mesh, color="#8a8a8a", ambient=0.35, diffuse=0.8,
                                            specular=0.0, smooth_shading=False, name="globe_plain",
                                            show_scalar_bar=False, pickable=False)
        if self.has_texture:
            tex = pv.Texture(np.ascontiguousarray(tex_rgb[::-1]))
            tex.interpolate = True; tex.mipmap = True
            self.globe_tex = self.pl.add_mesh(mesh, texture=tex, ambient=0.35, diffuse=0.8, specular=0.0,
                                              smooth_shading=False, name="globe_tex", pickable=False)
            self.globe_plain.SetVisibility(False)
        else:
            self.globe_tex = None
        for a in (self.globe_plain, self.globe_tex):
            if a is not None:                      # robust against low-precision depth buffers
                m = a.GetMapper()
                m.SetResolveCoincidentTopologyToPolygonOffset()
                m.SetRelativeCoincidentTopologyPolygonOffsetParameters(4.0, 60.0)

    def set_texture_visible(self, on):
        if self.globe_tex is not None:
            self.globe_tex.SetVisibility(bool(on)); self.globe_plain.SetVisibility(not on)
        self.pl.render()

    # ------------------------------------------------------------------ craters
    def _build_craters(self):
        self.crater_actors = []
        if self.craters is None:
            return
        df = self.craters.df
        pts, lines = [], []
        for _, r in df.iterrows():
            c = lonlat_to_xyz(r.lat, r.lon360)
            e = np.cross([0, 0, 1.0], c)
            e = e / np.linalg.norm(e) if np.linalg.norm(e) > 1e-9 else np.array([0, 1.0, 0])
            n = np.cross(c, e)
            th = (r.diameter_km / 2) / self.R
            b = np.linspace(0, 2 * np.pi, 73)
            ring = (np.cos(th) * c[None] + np.sin(th) * (np.cos(b)[:, None] * e + np.sin(b)[:, None] * n))
            base = sum(len(p) for p in pts)
            pts.append(ring * (self.R + 2.0))
            lines.append(np.r_[len(b), np.arange(base, base + len(b))])
        poly = _line_poly(np.vstack(pts), np.concatenate(lines))
        a1 = self.pl.add_mesh(poly, color="#35e0ff", line_width=1.5, lighting=False, name="crater_rings",
                              pickable=False)
        centres = lonlat_to_xyz(df.lat.values, df.lon360.values, self.R + 2.5)
        a2 = self.pl.add_points(centres, color="#35e0ff", point_size=5, render_points_as_spheres=True,
                                name="crater_pts", pickable=False)
        self.crater_actors = [a1, a2]
        self.crater_labels_on = True

    def set_craters_visible(self, on):
        for a in self.crater_actors:
            a.SetVisibility(bool(on))
        self.crater_labels_on = bool(on)
        self._label_key = None
        if not on:
            self.pl.remove_actor("crater_labels", render=False)
        self.pl.render()

    # ------------------------------------------------------------------ M3 layers
    def add_observation_layer(self, obs, map_result):
        L = MineralLayer(self, obs, map_result)
        n = len(L.mesh.cell_data["cls"])
        lut = self._make_lut()
        L.lut = lut
        L.update(self.sam_threshold, self.pyroxene_margin)
        L.actor = self.pl.add_mesh(L.mesh, scalars="cls", clim=[-0.5, HIDDEN_ID + 0.5], lighting=False,
                                   show_scalar_bar=False, name=f"minerals_{obs.name}", pickable=False,
                                   preference="cell", interpolate_before_map=False)
        m = L.actor.GetMapper()
        m.SetLookupTable(lut); m.SetScalarRange(-0.5, HIDDEN_ID + 0.5)
        m.SetScalarModeToUseCellData(); m.SetUseLookupTableScalarRange(True)
        m.SetColorModeToMapScalars(); m.ScalarVisibilityOn()
        # coverage: faint fill + outline of valid cells (independent of classification)
        ok = np.nonzero(L.cell_ok.ravel())[0]
        if len(ok):
            sub = L.mesh.extract_cells(ok)
            sub_pts = sub.points * ((self.R + 0.4) / (self.R + 1.0))
            sub = sub.copy(); sub.points = sub_pts
            L.fill_actor = self.pl.add_mesh(sub, color="#00e5ff", opacity=0.35, lighting=False,
                                            name=f"cov_fill_{obs.name}", pickable=False)
            edges = sub.extract_surface(algorithm='dataset_surface').extract_feature_edges(
                boundary_edges=True, feature_edges=False, manifold_edges=False, non_manifold_edges=False)
            edges = edges.copy(); edges.points = edges.points * ((self.R + 1.3) / (self.R + 0.4))
            L.edge_actor = self.pl.add_mesh(edges, color="#ff2bd6", line_width=2.5, lighting=False,
                                            name=f"cov_edge_{obs.name}", pickable=False)
        self.layers.append(L)
        self._sync_cov()
        return L

    def _make_lut(self):
        lut = vtk.vtkLookupTable()
        lut.SetNumberOfTableValues(HIDDEN_ID + 1)
        lut.SetRange(-0.5, HIDDEN_ID + 0.5)
        lut.Build()
        self._lut = lut
        self._apply_lut(lut)
        return lut

    def _apply_lut(self, lut=None):
        for lut in [l.lut for l in self.layers] + ([lut] if lut is not None else []):
            for i, n in enumerate(CLASS_ORDER):
                r, g, b = CLASS_COLORS[n]
                lut.SetTableValue(i, r, g, b, 1.0 if self.class_visible[n] else 0.0)
            lut.SetTableValue(HIDDEN_ID, 0, 0, 0, 0.0)
            lut.Modified()

    def set_class_visible(self, name, on):
        self.class_visible[name] = bool(on); self._apply_lut()
        self.pl.render()

    def set_overlay_visible(self, on):
        self._ov_on = bool(on)
        for L in self.layers:
            L.actor.SetVisibility(bool(on))
        self._sync_cov()
        self.pl.render()

    def _sync_cov(self):
        """Outline follows the coverage checkbox.  The cyan fill is shown only while the mineral
        overlay is hidden, so it can never tint the class colours."""
        cov, ov = getattr(self, "_cov_on", True), getattr(self, "_ov_on", True)
        for L in self.layers:
            if L.edge_actor is not None:
                L.edge_actor.SetVisibility(cov)
            if L.fill_actor is not None:
                L.fill_actor.SetVisibility(cov and not ov)

    def set_overlay_opacity(self, v):
        for L in self.layers:
            L.actor.GetProperty().SetOpacity(float(v))
        self.pl.render()

    def set_coverage_visible(self, on):
        self._cov_on = bool(on)
        self._sync_cov()
        self.pl.render()

    def set_display_rules(self, sam_threshold=..., pyroxene_margin=...):
        if sam_threshold is not ...:
            self.sam_threshold = sam_threshold
        if pyroxene_margin is not ...:
            self.pyroxene_margin = pyroxene_margin
        for L in self.layers:
            L.update(self.sam_threshold, self.pyroxene_margin)
        self.pl.render()

    def set_map_library(self, lib_name, layers_results):
        """layers_results: {obs_name: MapResult} for the chosen library."""
        self.library = lib_name
        for L in self.layers:
            r = layers_results.get(L.obs.name)
            if r is not None:
                L.res = r
        self.set_display_rules()
        self.pl.render()

    def class_counts(self):
        tot = {n: 0 for n in CLASS_ORDER}
        for L in self.layers:
            for k, v in L.class_counts().items():
                tot[k] += v
        return tot

    # ------------------------------------------------------------------ camera
    @property
    def cam(self):
        return self.pl.camera

    def view_state(self):
        p = np.array(self.cam.position)
        d = np.linalg.norm(p)
        lat, lon = xyz_to_lonlat(p / d)
        return float(lat), float(lon), float(d - self.R)

    def _set_view(self, direction, alt, up=None):
        direction = np.asarray(direction, float); direction /= np.linalg.norm(direction)
        alt = float(np.clip(alt, MIN_ALTITUDE_KM, MAX_ALTITUDE_KM))
        if up is None:
            up = np.array(self.cam.up)
        up = up - np.dot(up, direction) * direction
        if np.linalg.norm(up) < 1e-6:
            la, lo = xyz_to_lonlat(direction); up = north_vector(la, lo)
        up /= np.linalg.norm(up)
        self.cam.position = tuple(direction * (self.R + alt))
        self.cam.focal_point = (0, 0, 0)
        self.cam.up = tuple(up)
        self._clip()

    def _clip(self):
        d = np.linalg.norm(self.cam.position)
        self.cam.clipping_range = (max(0.02, 0.6 * (d - self.R - 4.0)), d + 20.0)

    def _on_render_start(self, *_):
        p = np.array(self.cam.position); d = np.linalg.norm(p)
        lo, hi = self.R + MIN_ALTITUDE_KM, self.R + MAX_ALTITUDE_KM
        if d < lo or d > hi:
            self.cam.position = tuple(p / d * np.clip(d, lo, hi))
        self._clip()
        try:       # rotation speed proportional to altitude -> surface follows the cursor
            st = self.pl.iren.interactor.GetInteractorStyle()
            alt = d - self.R
            st.SetMotionFactor(10.0 * 0.5 * float(np.clip(alt / (2 * self.R), 0.004, 1.0)))
            st.SetAutoAdjustCameraClippingRange(False)
        except Exception:
            pass

    def reset_view(self, render=True):
        self.cam.view_angle = 30.0
        self._set_view(lonlat_to_xyz(0, 0), 3.2 * self.R, up=np.array([0, 0, 1.0]))
        if render:
            self.pl.render()

    def level_north_up(self):
        lat, lon, alt = self.view_state()
        self._set_view(lonlat_to_xyz(lat, lon), alt, up=north_vector(lat, lon)); self.pl.render()

    def fly_to(self, lat, lon, altitude_km=None, steps=28):
        lat0, lon0, alt0 = self.view_state()
        alt1 = alt0 if altitude_km is None else altitude_km
        a, b = lonlat_to_xyz(lat0, lon0), lonlat_to_xyz(lat, lon)
        ang = np.arccos(np.clip(np.dot(a, b), -1, 1))
        up1 = north_vector(lat, lon)
        for i in range(1, steps + 1):
            t = i / steps; t = t * t * (3 - 2 * t)
            if ang < 1e-6:
                d = b
            else:
                d = (np.sin((1 - t) * ang) * a + np.sin(t * ang) * b) / np.sin(ang)
            alt = np.exp((1 - t) * np.log(max(alt0, 1)) + t * np.log(max(alt1, 1)))
            alt += min(ang * self.R * 0.5, 2500) * np.sin(np.pi * t) if steps > 1 else 0
            self._set_view(d, alt, up=(1 - t) * np.array(self.cam.up) + t * up1)
            if steps > 1:
                self.pl.render(); self._pump()
        self._set_view(b, alt1, up=up1); self.pl.render()

    def zoom(self, factor, toward=None):
        lat, lon, alt = self.view_state()
        d = lonlat_to_xyz(lat, lon)
        if toward is not None and factor > 1:
            t = 1 - 1 / factor
            tgt = lonlat_to_xyz(*toward)
            d = (1 - t) * d + t * tgt
        self._set_view(d, alt / factor); self.pl.render()

    def nudge(self, dlat_frac, dlon_frac):
        """Joystick/D-pad: move the view centre by a fraction of the visible width."""
        lat, lon, alt = self.view_state()
        width_deg = np.degrees(2 * (alt) * HALF_FOV_TAN / self.R)
        lat2 = float(np.clip(lat + dlat_frac * width_deg * 0.5, -89.9, 89.9))
        lon2 = lon + dlon_frac * width_deg * 0.5 / max(np.cos(np.radians(lat2)), 0.05)
        self._set_view(lonlat_to_xyz(lat2, lon2), alt); self.pl.render()

    def enable_style(self, joystick=False):
        (self.pl.enable_joystick_style if joystick else self.pl.enable_trackball_style)()
        if hasattr(self, "_vi"):
            self._hook_style()
        self.pl.render()

    def _hook_style(self):
        vi = self._vi
        st = vi.GetInteractorStyle()
        if st is None or getattr(self, "_hooked_style", None) is st:
            return
        self._hooked_style = st
        VTKIS_ROTATE = 1

        def start(obj, ev):
            self._press = (vi.GetEventPosition(), time.time(), obj.GetState())

        def end(obj, ev):
            if self._press is None:
                return
            (x0, y0), t0, state = self._press
            self._press = None
            x, y = vi.GetEventPosition()
            if (state == VTKIS_ROTATE and abs(x - x0) <= 3 and abs(y - y0) <= 3
                    and time.time() - t0 < 0.6 and self.on_pick):
                ll = self.screen_to_lonlat(x, y)
                if ll is not None:
                    self.on_pick(*ll)
        st.AddObserver("StartInteractionEvent", start)
        st.AddObserver("EndInteractionEvent", end)

    # ------------------------------------------------------------------ graticule + labels
    def _visible_width_km(self):
        return 2 * (self.view_state()[2]) * HALF_FOV_TAN

    def update_view_dependent(self, force=False):
        """Call from a timer (app) or manually (headless)."""
        cam = tuple(np.round(self.cam.position, 3))
        if not force and cam == self._last_cam:
            return
        self._last_cam = cam
        lat, lon, alt = self.view_state()
        W = self._visible_width_km()
        wdeg = np.degrees(W / self.R)
        spacing = next(s for s in (30, 10, 5, 2, 1, 0.5, 0.2, 0.1, 0.05) if s <= max(wdeg / 5, 0.05))
        window = None if spacing >= 10 else min(90.0, max(4 * spacing, wdeg * 1.2))
        clat = round(lat / spacing) * spacing if window else 0
        clon = round(lon / spacing) * spacing if window else 0
        key = (spacing, clat, clon, getattr(self, "grat_on", True))
        if key != self._grat_key and getattr(self, "grat_on", True) is not False:
            self._grat_key = key
            self._draw_graticule(spacing, window, clat, clon)
        self._update_labels(spacing, lat, lon, wdeg)

    def _draw_graticule(self, s, window, clat, clon):
        pts, lines = [], []
        step = min(1.0, s / 4)
        def add(arr):
            base = sum(len(p) for p in pts); pts.append(arr)
            lines.append(np.r_[len(arr), np.arange(base, base + len(arr))])
        if window is None:
            lats, lons = np.arange(-90, 90.001, s), np.arange(0, 360, s)
            la_r, lo_r = (-90, 90), (0, 360)
        else:
            la_lo, la_hi = max(-90, clat - window), min(90, clat + window)
            lats = np.arange(np.ceil(la_lo / s) * s, la_hi + 1e-9, s)
            lons = np.arange(np.ceil((clon - window) / s) * s, clon + window + 1e-9, s)
            la_r, lo_r = (la_lo, la_hi), (clon - window, clon + window)
        for la in lats:
            lo = np.arange(lo_r[0], lo_r[1] + step, step); add(lonlat_to_xyz(np.full_like(lo, la), lo, self.R + 1.6))
        for lo in lons:
            la = np.arange(la_r[0], la_r[1] + step, step); add(lonlat_to_xyz(la, np.full_like(la, lo), self.R + 1.6))
        if not pts:
            return
        poly = _line_poly(np.vstack(pts), np.concatenate(lines))
        self.pl.add_mesh(poly, color="#ffffff", opacity=0.30 if s >= 5 else 0.45, line_width=1.0,
                         lighting=False, name="graticule", pickable=False, render=False)
        self.grat_actor = self.pl.renderer.actors.get("graticule")

    def set_graticule_visible(self, on):
        self.grat_on = bool(on)
        a = self.pl.renderer.actors.get("graticule")
        if a is not None:
            a.SetVisibility(bool(on))
        if on:
            self._grat_key = None
        else:
            self.pl.remove_actor("grat_labels", render=False); self._label_key = None
        self.pl.render()

    def _update_labels(self, spacing, lat, lon, wdeg):
        # graticule labels near the view centre
        if getattr(self, "grat_on", True):
            s = spacing if spacing >= 1 else spacing
            n = 3 if wdeg < 90 else 6
            lats = np.arange(round((lat - n * s) / s) * s, lat + n * s + 1e-9, s) if wdeg < 120 else np.arange(-60, 61, 30)
            lons = np.arange(round((lon - n * s) / s) * s, lon + n * s + 1e-9, s) if wdeg < 120 else np.arange(0, 360, 30)
            lats = lats[np.abs(lats) <= 90]
            def fmt(v):
                return f"{v:g}"
            pos, txt = [], []
            clat = float(np.clip(lat, -80, 80)) if wdeg >= 120 else lat
            for la in lats:
                pos.append(lonlat_to_xyz(la, lon, self.R + 2)); txt.append(f"{fmt(abs(la))}\u00b0{'N' if la >= 0 else 'S'}")
            for lo in lons:
                ls = float(lon_signed(lo))
                pos.append(lonlat_to_xyz(clat, lo, self.R + 2)); txt.append(f"{fmt(abs(ls))}\u00b0{'E' if ls >= 0 else 'W'}")
            self.pl.add_point_labels(np.array(pos), txt, font_size=10, text_color="white", shape=None,
                                     show_points=False, always_visible=False, name="grat_labels",
                                     pickable=False, render=False, shadow=True)
        # crater labels
        if self.craters is not None and getattr(self, "crater_labels_on", True):
            W = self._visible_width_km()
            df = self.craters.df
            sel = df[(df.diameter_km >= W / 40) | df.name.isin(FAVOURITE_CRATERS)]
            cu = np.array(self.cam.position); dcam = np.linalg.norm(cu); cu = cu / dcam
            if len(sel):
                facing = lonlat_to_xyz(sel.lat.values, sel.lon360.values) @ cu > (self.R / dcam) + 0.03
                sel = sel[facing]
            if len(sel):
                self.pl.add_point_labels(lonlat_to_xyz(sel.lat.values, sel.lon360.values, self.R + 3),
                                         sel.name.tolist(), font_size=12, text_color="#9ff3ff", shape=None,
                                         show_points=False, always_visible=True, name="crater_labels",
                                         pickable=False, render=False, shadow=True)

    # ------------------------------------------------------------------ selection markers
    def set_selection(self, req_latlon, m3_latlon=None):
        self.pl.remove_actor("sel_req", render=False); self.pl.remove_actor("sel_m3", render=False)
        if req_latlon is not None:
            self.pl.add_points(lonlat_to_xyz(*req_latlon, self.R + 3.5)[None], color="#ff3030", point_size=14,
                               render_points_as_spheres=True, name="sel_req", pickable=False, render=False)
        if m3_latlon is not None:
            self.pl.add_points(lonlat_to_xyz(*m3_latlon, self.R + 3.8)[None], color="#ffffff", point_size=8,
                               render_points_as_spheres=True, name="sel_m3", pickable=False, render=False)
        self.pl.render()

    # ------------------------------------------------------------------ picking / interaction
    def screen_to_lonlat(self, x, y):
        ren = self.pl.renderer
        pts = []
        for z in (0.0, 1.0):
            ren.SetDisplayPoint(float(x), float(y), z); ren.DisplayToWorld()
            w = np.array(ren.GetWorldPoint()); pts.append(w[:3] / w[3])
        o, d = pts[0], pts[1] - pts[0]; d /= np.linalg.norm(d)
        b = np.dot(o, d); c = np.dot(o, o) - self.R ** 2; disc = b * b - c
        if disc < 0:
            return None
        t = -b - np.sqrt(disc)
        if t < 0:
            return None
        la, lo = xyz_to_lonlat(o + t * d)
        return float(la), float(lo)

    def install_interaction(self, on_pick=None, on_hover=None, pump=None):
        self.on_pick, self.on_hover = on_pick, on_hover
        if pump:
            self._pump = pump
        vi = self.pl.iren.interactor
        self._cmds = []

        def hook(event, fn, prio=0.0, abort=False):
            tag = vi.AddObserver(event, fn, prio)
            if abort:
                self._cmds.append((event, vi.GetCommand(tag)))
            return tag

        def wheel(direction):
            def f(obj, ev):
                for e, c in self._cmds:
                    if e == ev:
                        c.SetAbortFlag(1)
                x, y = vi.GetEventPosition()
                self.zoom(1.22 if direction > 0 else 1 / 1.22, toward=self.screen_to_lonlat(x, y))
            return f
        hook("MouseWheelForwardEvent", wheel(1), 10.0, True)
        hook("MouseWheelBackwardEvent", wheel(-1), 10.0, True)

        # NOTE: while a button is held the interactor style *grabs focus*, so observers on the
        # interactor never see the release.  We therefore hook the style's own Start/EndInteraction
        # events (fired for a stationary click as well) and use its state to recognise rotate gestures.
        self._vi = vi
        self._hook_style()
        last = [0.0]
        def move(obj, ev):
            if self.on_hover and time.time() - last[0] > 0.06:
                last[0] = time.time(); x, y = vi.GetEventPosition()
                self.on_hover(self.screen_to_lonlat(x, y))
        hook("MouseMoveEvent", move, 5.0)   # priority > style, no abort: rotation still works
