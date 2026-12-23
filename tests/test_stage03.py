import unittest
from contextlib import chdir
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import streamlit as st
from PIL import Image
from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / "app.py"


class AppTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(chdir(self.enterContext(TemporaryDirectory())))
        st.cache_resource.clear()
        self.addCleanup(st.cache_resource.clear)
        self.app = AppTest.from_file(str(APP), default_timeout=10)

    def test_missing_resources(self):
        self.app.run()
        self.assertIn("prepare_data", self.app.code[0].value)
        Path("data/database").mkdir(parents=True)
        Path("data/database/a.jpg").touch()
        self.app.run()
        self.assertIn("train_vocabulary", self.app.code[0].value)
        Path("artifacts").mkdir()
        Path("artifacts/visual_vocabulary.joblib").touch()
        self.app.run()
        self.assertIn("build_index", self.app.code[0].value)
        Path("artifacts/database.csv").write_text("wrong header")
        with patch("src.search.load_vocabulary"):
            self.app.run()
        self.assertIn("id,image_path,vector", self.app.error[0].value)
        self.assertFalse(self.app.exception)

    def test_search_and_reruns(self):
        Path("artifacts").mkdir()
        Path("artifacts/visual_vocabulary.joblib").touch()
        Path("artifacts/database.csv").touch()
        Path("data/database").mkdir(parents=True)
        path = Path("data/database/a.png")
        Image.new("RGB", (40, 40)).save(path)
        engine = Mock(metadata=[(9, str(path))])
        engine.search.return_value = [(9, str(path), 0.25)]
        app = self.app
        with patch("src.search.load_search", return_value=engine) as load:
            app.run()
            self.assertTrue(app.button[0].disabled)
            image = ("a.png", path.read_bytes(), "image/png")
            app.file_uploader[0].set_value(image).run()
            engine.search.assert_not_called()
            self.assertEqual(app.number_input[0].value, 1)
            app.button[0].click().run()
            self.assertIn("75.0%", app.markdown[-1].value)
            app.file_uploader[0].set_value(("bad.jpg", b"bad", "image/jpeg")).run()
            self.assertTrue(app.error)
            self.assertFalse(app.subheader)
            app.file_uploader[0].set_value(image).run()
            engine.search.return_value = [(9, "missing.png", 0.25)]
            app.button[0].click().run()
            self.assertIn("missing.png", app.error[0].value)
            self.assertFalse(app.subheader)
            self.assertFalse(app.exception)
            load.assert_called_once()
