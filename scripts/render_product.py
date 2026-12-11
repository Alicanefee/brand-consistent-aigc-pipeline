"""Render the sample brand's cup in Blender: a licence-free training set for the LoRA.

    blender -b --factory-startup -P scripts/render_product.py -- <repo folder>

Writes data/raw/*.png and data/licenses.csv. These are 3D renders, not photos of a real product.
"""
import csv
import math
import random
import sys
from pathlib import Path

import bpy

ROOT = Path(sys.argv[sys.argv.index("--") + 1])
RAW = ROOT / "data" / "raw"
COUNT, SIZE, SEED = 30, 1024, 20261211
BROWN, CREAM, GREEN = "#6B3E26", "#F3E9DC", "#1F3A34"
SURFACES = [("#C89F7B", "a light wooden surface"), ("#E9E4DA", "a white stone surface"),
            ("#3A332E", "a dark slate surface"), ("#A9B4AC", "a sage green linen surface"),
            ("#B5764F", "a terracotta surface"), ("#8C8C8A", "a grey concrete surface")]
LIGHTS = [("soft window light", 3.0, 250), ("bright daylight", 1.2, 420), ("warm evening light", 0.6, 300)]
rng = random.Random(SEED)


def rgba(hex_color):
    channel = lambda c: c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4
    return (*[channel(int(hex_color[i:i + 2], 16) / 255) for i in (1, 3, 5)], 1.0)


def material(name, color, roughness=0.75, grain=0.0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nodes, links = m.node_tree.nodes, m.node_tree.links
    b = nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = rgba(color)
    b.inputs["Roughness"].default_value = roughness
    if grain:
        noise, ramp = nodes.new("ShaderNodeTexNoise"), nodes.new("ShaderNodeValToRGB")
        noise.inputs["Scale"].default_value, noise.inputs["Detail"].default_value = 6, 10
        dark = rgba(color)
        ramp.color_ramp.elements[0].color = (*[c * (1 - grain) for c in dark[:3]], 1)
        ramp.color_ramp.elements[1].color = dark
        links.new(noise.outputs["Fac"], ramp.inputs["Fac"])
        links.new(ramp.outputs["Color"], b.inputs["Base Color"])
    return m


def cup(brown, cream, green):
    """The design the LoRA must learn: brown body, dark green base band, cream inside, round handle."""
    outer = [(0.0, 0.0), (0.27, 0.0), (0.31, 0.015), (0.325, 0.06), (0.35, 0.2), (0.352, 0.205), (0.37, 0.4),
             (0.39, 0.6), (0.405, 0.75), (0.40, 0.765)]
    inner = [(0.385, 0.765), (0.378, 0.75), (0.355, 0.5), (0.32, 0.15), (0.26, 0.06), (0.0, 0.05)]
    profile, n = outer + inner, 96
    verts = [(r * math.cos(2 * math.pi * j / n), r * math.sin(2 * math.pi * j / n), z)
             for r, z in profile for j in range(n)]
    faces, mats = [], []
    for i in range(len(profile) - 1):
        z = (profile[i][1] + profile[i + 1][1]) / 2
        kind = 1 if i >= len(outer) - 1 else (2 if z < 0.203 else 0)
        for j in range(n):
            faces.append((i * n + j, i * n + (j + 1) % n, (i + 1) * n + (j + 1) % n, (i + 1) * n + j))
            mats.append(kind)
    mesh = bpy.data.meshes.new("cup")
    mesh.from_pydata(verts, [], faces)
    for m in (brown, cream, green):
        mesh.materials.append(m)
    for p, k in zip(mesh.polygons, mats):
        p.material_index, p.use_smooth = k, True
    body = bpy.data.objects.new("cup", mesh)
    bpy.context.collection.objects.link(body)
    bpy.ops.mesh.primitive_torus_add(location=(0.40, 0, 0.45), rotation=(math.pi / 2, 0, 0), major_radius=0.17,
                                     minor_radius=0.035, major_segments=96, minor_segments=32)
    handle = bpy.context.object
    handle.data.materials.append(brown)
    for p in handle.data.polygons:
        p.use_smooth = True
    # hide the part of the ring that would show inside the cup
    cutter = body.copy()
    n_cut = 64
    cut_mesh = bpy.data.meshes.new("cut")
    r0, r1, h = 0.335, 0.39, 0.80
    cv = [(r * math.cos(2 * math.pi * j / n_cut), r * math.sin(2 * math.pi * j / n_cut), z)
          for r, z in ((r0, 0.08), (r1, h)) for j in range(n_cut)]
    cf = [(j, (j + 1) % n_cut, n_cut + (j + 1) % n_cut, n_cut + j) for j in range(n_cut)]
    cf += [tuple(reversed(range(n_cut))), tuple(range(n_cut, 2 * n_cut))]
    cut_mesh.from_pydata(cv, [], cf)
    cutter = bpy.data.objects.new("cut", cut_mesh)
    bpy.context.collection.objects.link(cutter)
    cutter.hide_render = True
    mod = handle.modifiers.new("cut", "BOOLEAN")
    mod.operation, mod.object = "DIFFERENCE", cutter
    return body


def aim(obj, target):
    from mathutils import Vector
    obj.rotation_euler = (Vector(target) - obj.location).to_track_quat("-Z", "Y").to_euler()


def use_gpu(scene):
    prefs = bpy.context.preferences.addons["cycles"].preferences
    for kind in ("OPTIX", "CUDA"):
        try:
            prefs.compute_device_type = kind
            prefs.get_devices()
            if any(d.type == kind for d in prefs.devices):
                for d in prefs.devices:
                    d.use = d.type == kind
                scene.cycles.device = "GPU"
                return kind
        except TypeError:
            continue
    return "CPU"


def main():
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    print("rendering on", use_gpu(scene))
    scene.cycles.samples, scene.cycles.use_denoising = 96, True
    scene.render.resolution_x = scene.render.resolution_y = SIZE
    scene.view_settings.view_transform = "Standard"  # keeps the brand colours as given
    cup(material("brown", BROWN), material("cream", CREAM, 0.5), material("green", GREEN))
    bpy.ops.mesh.primitive_plane_add(size=40)
    floor = bpy.context.object
    sun = bpy.data.objects.new("key", bpy.data.lights.new("key", "AREA"))
    camera = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
    for o in (sun, camera):
        bpy.context.collection.objects.link(o)
    scene.camera = camera
    scene.world = bpy.data.worlds.new("w")
    scene.world.use_nodes = True
    sky = scene.world.node_tree.nodes["Background"]

    RAW.mkdir(parents=True, exist_ok=True)
    rows = []
    for i in range(COUNT):
        color, surface = SURFACES[i % len(SURFACES)]
        light, size, power = LIGHTS[(i // len(SURFACES)) % len(LIGHTS)]
        floor.data.materials.clear()
        floor.data.materials.append(material(f"floor{i}", color, 0.8, 0.35))
        warm = (1.0, 0.82, 0.62) if "warm" in light else (1.0, 0.96, 0.9)
        sky.inputs["Color"].default_value, sky.inputs["Strength"].default_value = (*warm, 1), 0.45
        a = rng.uniform(0, 2 * math.pi)
        sun.location = (3 * math.cos(a), 3 * math.sin(a), rng.uniform(2.0, 3.5))
        sun.data.energy, sun.data.size, sun.data.color = power, size, warm
        aim(sun, (0, 0, 0.3))
        # the handle points to +x; staying within 115 degrees of it keeps the handle in view
        turn, up = math.radians(rng.uniform(-115, 115)), math.radians(rng.uniform(14, 48))
        far = rng.uniform(2.1, 3.3)
        camera.location = (far * math.cos(up) * math.cos(turn), far * math.cos(up) * math.sin(turn),
                           0.38 + far * math.sin(up))
        aim(camera, (0.05, 0, 0.36))
        camera.data.lens = 50
        camera.data.dof.use_dof, camera.data.dof.focus_distance, camera.data.dof.aperture_fstop = True, far - 0.3, 0.6
        name = f"render_{i:03d}.png"
        scene.render.filepath = str(RAW / name)
        bpy.ops.render.render(write_still=True)
        view = "high angle" if up > 0.6 else "eye level"
        rows.append(dict(file=name, license="own", author="scripts/render_product.py", source_url="",
                         caption=f"on {surface}, {light}, {view}"))
    with (ROOT / "data" / "licenses.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, rows[0])
        w.writeheader()
        w.writerows(rows)


main()
