"""AC -> STJ -> AC -> STJ round trip on an installed track (skipped when AC is not installed)."""
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ac_stj.ac_import import ac_to_stj  # noqa: E402
from ac_stj.ac_export import stj_to_ac  # noqa: E402

AC = Path(os.environ.get("AC_TRACKS", "D:/Steam/steamapps/common/assettocorsa/content/tracks"))


@unittest.skipUnless((AC / "ks_vallelunga").exists(), "Assetto Corsa not installed")
class RoundTrip(unittest.TestCase):
    def test_vallelunga(self):
        a, _ = ac_to_stj(AC / "ks_vallelunga", "classic_circuit", include_raw=False)
        with tempfile.TemporaryDirectory() as d:
            root, _ = stj_to_ac(ac_to_stj(AC / "ks_vallelunga", "classic_circuit")[0], d)
            b, _ = ac_to_stj(root, "classic_circuit", include_raw=False)
        self.assertAlmostEqual(a["reference"]["length"], b["reference"]["length"], delta=2.0)
        pa = np.array(a["reference"]["centerline"]["points"])
        pb = np.array(b["reference"]["centerline"]["points"])
        dev = max(np.min(np.linalg.norm(pa - p, axis=1)) for p in pb[::10])
        self.assertLess(dev, 2.0)
        self.assertEqual(len(a["race"]["grid"]), len(b["race"]["grid"]))
        self.assertEqual(len(a["race"]["pit_boxes"]), len(b["race"]["pit_boxes"]))
        for ga, gb in zip(a["race"]["grid"], b["race"]["grid"]):
            self.assertLess(np.linalg.norm(np.array(ga["pose"]["position"]) - gb["pose"]["position"]), 0.01)


@unittest.skipUnless((AC / "ks_vallelunga").exists(), "Assetto Corsa not installed")
class MeshRoundTrip(unittest.TestCase):
    def test_meshes(self):
        from ac_stj.kn5 import Kn5Data, read_kn5
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            doc, _ = ac_to_stj(AC / "ks_vallelunga", "club_circuit", meshes=(d / "assets", "assets/", False))
            self.assertTrue(any("collision" in m["roles"] for m in doc["geometry"]["meshes"]))
            root, _ = stj_to_ac(doc, d / "ac", base_dir=d)
            import re
            src = 0
            for f in ("1.kn5", "4.kn5"):  # physics meshes also live in the layout kn5
                _, r = read_kn5(AC / "ks_vallelunga" / f, keep_geometry=True)
                src += sum(len(n.mesh["triangles"]) for n, _ in r.walk()
                           if n.mesh and "triangles" in n.mesh and re.match(r"^\d{1,2}[A-Z_\-]", n.name))
            _, r2 = read_kn5(root / "1.kn5", keep_geometry=True)
            t = lambda r: sum(len(n.mesh["triangles"]) for n, _ in r.walk() if n.mesh and "triangles" in n.mesh)
            self.assertGreater(t(r2), 0)
            self.assertAlmostEqual(t(r2), src, delta=src * 0.02)


if __name__ == "__main__":
    unittest.main()


class PacenotesRoundTrip(unittest.TestCase):
    """Rally Copilot .rc-notes <-> race.pacenotes on a synthetic file (the text layout is read from the app's source)."""
    TEXT = ('{"version":3,"items":[RouteItem(2,3,0.5,{7,3}),RouteItem(1,1,0.1,{}),RouteItem(5,6,0.25,{}),'
            'RouteItem(6,3,0.6,{}),RouteItem(3,0,0.7,{})],"metadata":{"name":"Test","author":"me"}}')

    def test_notes(self):
        import tempfile
        from ac_stj.pacenotes import export_pacenotes, import_pacenotes, parse_rc_notes

        class Rep:
            def add(self, *a):
                pass

        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / "stage.rc-notes").write_text(self.TEXT, encoding="utf-8")
            doc, raw = {}, {}
            import_pacenotes(d, 2000.0, doc, Rep(), raw)
            notes = doc["race"]["pacenotes"]["notes"]
            self.assertEqual([n["s"] for n in notes], [200.0, 500.0, 1000.0, 1200.0, 1400.0])
            self.assertEqual(notes[0]["kind"], "hairpin")
            self.assertEqual(notes[1]["kind"], "straight")
            self.assertEqual(notes[2]["modifiers"], ["caution", "long"])
            out = d / "out"
            out.mkdir()
            export_pacenotes(doc, out, 2000.0, {k.split("/")[-1]: v for k, v in raw.items()}, Rep())
            self.assertEqual((out / "stage.rc-notes").read_text(encoding="utf-8"), self.TEXT)      # unchanged -> verbatim
            doc["race"]["pacenotes"]["notes"][0]["s"] = 300.0                                          # edited -> regenerated
            export_pacenotes(doc, out, 2000.0, {k.split("/")[-1]: v for k, v in raw.items()}, Rep())
            items = parse_rc_notes((out / "stage.rc-notes").read_text(encoding="utf-8"))[0]
            self.assertAlmostEqual(items[0]["pos"], 0.15)
            self.assertEqual(len(items), 5)


def _synthetic_track(root, gates, closed=True):
    """Tiny AC track folder: ai/fast_lane.ai plus a layout kn5 with the given gate nodes {name: s along the line}."""
    import math
    from ac_stj.common import AiLine, default_extras
    from ac_stj.kn5_write import Kn5Builder, node_matrix
    (root / "ai").mkdir(parents=True)
    if closed:
        R = 200.0
        n = 200
        ang = np.arange(n) * 2 * math.pi / n
        pts = np.stack([R * np.cos(ang), np.zeros(n), R * np.sin(ang)], axis=1)
        pos = lambda s, off: ((R + off) * math.cos(s / R), 0.0, (R + off) * math.sin(s / R))
        fwd = lambda s: (-math.sin(s / R), math.cos(s / R))
    else:
        pts = np.stack([np.linspace(0, 1000, 101), np.zeros(101), np.zeros(101)], axis=1)
        pos = lambda s, off: (s, 0.0, off)
        fwd = lambda s: (1.0, 0.0)
    line = AiLine(pts)
    line.extras = default_extras(line.points, line.dist)
    line.write(root / "ai" / "fast_lane.ai")
    kb = Kn5Builder("test.fbx")
    for name, s in gates.items():
        side = {"L": -5.0, "R": 5.0}.get(name[-1], 0.0)
        kb.add_dummy(name, node_matrix(pos(s, side), fwd(s)))
    kb.write(root / "test.kn5")
    return root


class Timing(unittest.TestCase):
    def test_sectors_follow_the_start_line(self):
        with tempfile.TemporaryDirectory() as d:
            tr = _synthetic_track(Path(d) / "t", {"AC_TIME_0_L": 900, "AC_TIME_0_R": 900, "AC_TIME_1_L": 100, "AC_TIME_1_R": 100,
                                                  "AC_TIME_2_L": 950, "AC_TIME_2_R": 950})
            doc, _ = ac_to_stj(tr)
        L = doc["reference"]["length"]
        self.assertAlmostEqual(doc["timing"]["start_finish"]["s"], 900.0, delta=10)
        secs = doc["timing"]["sectors"]
        self.assertEqual(len(secs), 3)
        for sct, (a, b) in zip(secs, [(900, 950), (950, 100), (100, 900)]):
            self.assertAlmostEqual((sct["s_start"] - a + L / 2) % L - L / 2, 0.0, delta=10)
            self.assertAlmostEqual((sct["s_end"] - b + L / 2) % L - L / 2, 0.0, delta=10)

    def test_stage_gates(self):
        with tempfile.TemporaryDirectory() as d:
            tr = _synthetic_track(Path(d) / "t", {"AC_AB_START_L": 20, "AC_AB_START_R": 20, "AC_AB_FINISH_L": 980,
                                                  "AC_AB_FINISH_R": 980}, closed=False)
            doc, _ = ac_to_stj(tr)
            self.assertAlmostEqual(doc["timing"]["start"]["s"], 20.0, delta=5)
            self.assertAlmostEqual(doc["timing"]["finish"]["s"], 980.0, delta=5)
            tr2 = _synthetic_track(Path(d) / "u", {"AC_START_0": 5}, closed=False)
            doc2, rep2 = ac_to_stj(tr2)
        self.assertNotIn("start", doc2["timing"])      # no gate in the files: nothing invented
        self.assertNotIn("finish", doc2["timing"])


class Kn5Limits(unittest.TestCase):
    def test_16_bit_indices_are_refused(self):
        from ac_stj.kn5_write import Kn5Builder
        kb = Kn5Builder("x")
        mat = kb.material("m")
        n = 70000
        with self.assertRaises(ValueError):
            kb.add_mesh("big", np.zeros((n, 3)), np.zeros((n, 3)), np.zeros((n, 2)), np.arange(3), mat)
        with self.assertRaises(ValueError):
            kb.add_mesh("bad", np.zeros((3, 3)), np.zeros((3, 3)), np.zeros((3, 2)), np.array([0, 1, 5]), mat)
        kb.add_mesh("ok", np.zeros((3, 3)), np.zeros((3, 3)), np.zeros((3, 2)), np.array([0, 1, 2]), mat)


class CollisionSidedness(unittest.TestCase):
    def test_collision_is_double_sided(self):
        try:
            from pxr import Usd, UsdGeom
        except ImportError:
            self.skipTest("usd-core not installed")
        from ac_stj.kn5_write import Kn5Builder
        with tempfile.TemporaryDirectory() as d:
            tr = _synthetic_track(Path(d) / "t", {"AC_TIME_0_L": 0, "AC_TIME_0_R": 0})
            kb = Kn5Builder("test.fbx")
            mat = kb.material("m")
            v = np.array([[0, 0, 0], [10, 0, 0], [0, 0, 10]], dtype=float)
            kb.add_mesh("01ROAD001", v, np.tile([0.0, 1.0, 0.0], (3, 1)), np.zeros((3, 2)), np.array([0, 1, 2]), mat)
            kb.write(tr / "test.kn5")
            doc, _ = ac_to_stj(tr, meshes=(Path(d) / "assets", "assets/", False))
            col = next(m for m in doc["geometry"]["meshes"] if "collision" in m["roles"])
            stage = Usd.Stage.Open(str(Path(d) / col["uri"]))
            meshes = [p for p in stage.Traverse() if p.IsA(UsdGeom.Mesh)]
            self.assertTrue(meshes)
            for p in meshes:
                self.assertTrue(UsdGeom.Mesh(p).GetDoubleSidedAttr().Get())


class UsdToKn5(unittest.TestCase):
    """USD -> kn5 on a tiny stage written here (needs usd-core)."""

    def _stage(self, d, xform=None, scale=None, mat_a="body", extra=None):
        from pxr import Gf, Sdf, Usd, UsdGeom
        st = Usd.Stage.CreateNew(str(d / "m.usda"))
        UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.z)
        for name, off in (("a", 0.0), ("b", 10.0)):
            m = UsdGeom.Mesh.Define(st, f"/Stage/{name}")
            m.CreatePointsAttr([Gf.Vec3f(0, 0, 0), Gf.Vec3f(1, 0, 0), Gf.Vec3f(0, 1, 0)])
            m.CreateFaceVertexCountsAttr([3])
            m.CreateFaceVertexIndicesAttr([0, 1, 2])
            m.CreateNormalsAttr([Gf.Vec3f(0, 0, 1)] * 3)
            m.SetNormalsInterpolation("vertex")
            xf = m.AddTransformOp()
            if name == "a" and xform is not None:
                xf.Set(xform)
            elif name == "b" and scale is not None:
                xf.Set(scale)
        st.GetRootLayer().Save()
        return d / "m.usda"

    def _convert(self, d, path, extra_doc=None):
        from ac_stj.kn5_write import Kn5Builder
        from ac_stj.usd_import import usd_to_kn5

        class Rep:
            def __init__(self):
                self.rows = []

            def add(self, kind, where, msg):
                self.rows.append((kind, where, msg))
        doc = {"reference": {"centerline": {"points": [[0, 0, 0], [100, 0, 0]], "closed": False}},
               "geometry": {"meshes": [dict({"id": "v", "uri": path.name, "roles": ["visual"]}, **(extra_doc or {}))]}}
        vis, phys, rep = Kn5Builder("v"), Kn5Builder("p"), Rep()
        usd_to_kn5(doc, path.parent, {}, vis, phys, rep)
        return vis, rep

    def test_normals_follow_a_rotation_and_a_non_uniform_scale(self):
        try:
            from pxr import Gf
        except ImportError:
            self.skipTest("usd-core not installed")
        import struct
        with tempfile.TemporaryDirectory() as d:
            rot = Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d(1, 0, 0), 90))      # z-up normal turns to -y (STJ)
            scale = Gf.Matrix4d().SetScale(Gf.Vec3d(4, 1, 1))
            vis, _ = self._convert(Path(d), self._stage(Path(d), xform=rot, scale=scale))
        normals = []
        for blob in vis.children:
            name_len = struct.unpack_from("<i", blob, 4)[0]
            off = 8 + name_len + 4 + 1 + 3
            nv = struct.unpack_from("<i", blob, off)[0]
            vb = np.frombuffer(blob, dtype="<f4", count=nv * 11, offset=off + 4).reshape(nv, 11)
            normals.append(vb[0, 3:6])
        for n in normals:
            self.assertAlmostEqual(float(np.linalg.norm(n)), 1.0, places=4)
        # mesh a: +z (STJ) turned by 90 deg about x -> STJ -y -> AC +z; mesh b: +z stays, scaled 4x in x -> AC +y, still unit length
        self.assertTrue(any(n[2] > 0.99 for n in normals), normals)
        self.assertTrue(any(n[1] > 0.99 for n in normals), normals)

    def test_layout_only_mesh_is_not_written(self):
        try:
            from pxr import Gf  # noqa: F401
        except ImportError:
            self.skipTest("usd-core not installed")
        with tempfile.TemporaryDirectory() as d:
            vis, rep = self._convert(Path(d), self._stage(Path(d)), {"layout_only": True})
        self.assertEqual(len(vis.children), 0)
        self.assertTrue(any(r[0] == "dropped" for r in rep.rows))

    def test_same_material_name_different_content_stays_apart(self):
        from ac_stj.kn5_write import Kn5Builder
        kb = Kn5Builder("x")
        a = kb.material_full("body", "ksPerPixel", {"ksDiffuse": 0.3}, {"txDiffuse": "a.png"})
        b = kb.material_full("body", "ksPerPixel", {"ksDiffuse": 0.3}, {"txDiffuse": "b.png"})
        c = kb.material_full("body", "ksPerPixel", {"ksDiffuse": 0.3}, {"txDiffuse": "a.png"})
        self.assertNotEqual(a, b)
        self.assertEqual(a, c)
