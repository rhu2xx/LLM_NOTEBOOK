"""Run with: uv run python -m unittest discover -s tests."""

import base64
from io import StringIO
import json
import re
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from sphinx.application import Sphinx
from sphinx.errors import ExtensionError

from _extensions.excalidraw_pages import render_scene


class ExcalidrawPagesTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = self.root / "docs" / "nested" / "diagram.excalidraw"
        self.source.parent.mkdir(parents=True)
        self.scene = {
            "type": "excalidraw",
            "elements": [{"type": "text", "text": "中文 </script>"}],
            "files": {"image": {"dataURL": "data:image/png;base64,AAAA"}},
        }
        self.source.write_text(json.dumps(self.scene), encoding="utf-8")

    def render(self):
        return render_scene(self.source.read_text(encoding="utf-8"), self.source.stem)

    def test_scene_round_trip_and_read_only(self):
        page = self.render()
        match = re.search(r'atob\("([^"]+)"\)', page)
        assert match is not None
        encoded = match.group(1)
        self.assertEqual(json.loads(base64.b64decode(encoded)), self.scene)
        self.assertNotIn("中文 </script>", page)
        self.assertIn("viewModeEnabled: true", page)
        self.assertIn("scrollToContent: true", page)
        self.assertNotIn("__SCENE__", page)

    def test_title_is_escaped(self):
        self.assertIn(
            "<title>&lt;diagram&amp;&gt;</title>",
            render_scene(json.dumps(self.scene), "<diagram&>"),
        )

    def test_invalid_json_fails_build(self):
        self.source.write_text("{", encoding="utf-8")
        with self.assertRaises(ExtensionError):
            self.render()

    def test_invalid_scene_fails_build(self):
        self.source.write_text('{"elements": []}', encoding="utf-8")
        with self.assertRaises(ExtensionError):
            self.render()

    def test_invalid_app_state_and_files(self):
        for key in ["appState", "files"]:
            scene = {**self.scene, key: []}
            with self.subTest(key=key), self.assertRaises(ExtensionError):
                render_scene(json.dumps(scene), "diagram")

    def test_sphinx_navigation_and_incremental_rebuild(self):
        """Exercise real source discovery, parsing, navigation, and HTML output."""
        (self.root / "conf.py").write_text(
            "extensions = ['_extensions.excalidraw_pages']\n"
            "root_doc = 'index'\n"
            "exclude_patterns = ['_build']\n",
            encoding="utf-8",
        )
        (self.root / "index.rst").write_text(
            "Book\n====\n\n.. toctree::\n\n   docs/nested/diagram\n",
            encoding="utf-8",
        )
        output = self.root / "_build" / "html"
        warnings = StringIO()
        app = Sphinx(
            srcdir=self.root,
            confdir=self.root,
            outdir=output,
            doctreedir=self.root / "_build" / "doctrees",
            buildername="html",
            status=StringIO(),
            warning=warnings,
            freshenv=True,
        )
        app.build()
        self.assertEqual(app.statuscode, 0, warnings.getvalue())
        self.assertNotIn("nonexisting document", warnings.getvalue())
        self.assertIn("docs/nested/diagram", app.env.found_docs)
        self.assertEqual(app.env.titles["docs/nested/diagram"].astext(), "diagram")
        index = (output / "index.html").read_text(encoding="utf-8")
        self.assertIn('href="docs/nested/diagram.html"', index)
        page = output / "docs" / "nested" / "diagram.html"
        first = page.read_text(encoding="utf-8")
        self.assertIn("<iframe", first)
        self.assertIn('title="diagram"', first)
        self.assertIn('href="../../index.html"', first)
        self.scene["elements"] = []
        self.source.write_text(json.dumps(self.scene), encoding="utf-8")
        app.build()
        self.assertNotEqual(page.read_text(encoding="utf-8"), first)


if __name__ == "__main__":
    unittest.main()
