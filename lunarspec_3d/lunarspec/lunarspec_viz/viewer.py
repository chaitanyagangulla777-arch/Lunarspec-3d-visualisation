"""Glue: build a MoonScene from a LunarSpecSession (shared by GUI and headless modes)."""
from .craters import CraterCatalog
from .moon_scene import MoonScene
from .textures import load_texture_array


def create_scene(plotter, cfg, session=None, log=print, library="USGS", progress=None, tex_rgb="auto"):
    tex = load_texture_array(cfg, log) if isinstance(tex_rgb, str) else tex_rgb
    scene = MoonScene(plotter, cfg, tex, CraterCatalog(cfg.crater_csv), log)
    scene.maps = {}
    if session is not None:
        scene.maps[library] = session.classify_all(library, progress)
        for o in session.obs_set.observations:
            scene.add_observation_layer(o, scene.maps[library][o.name])
        scene.library = library
    return scene
