import io
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from scripts.prepare_data import prepare, select_images
from scripts.train_vocabulary import collect_descriptors, sample_descriptors
from src.features import extract_sift, read_rgb


class Stage01Tests(unittest.TestCase):
    def test_exif_and_rgb(self):
        image = Image.new("L", (30, 20))
        exif = Image.Exif()
        exif[274] = 6
        stream = io.BytesIO()
        image.save(stream, format="JPEG", exif=exif)
        rgb = read_rgb(stream)
        self.assertEqual(rgb.shape, (30, 20, 3))
        self.assertEqual(rgb.dtype, np.uint8)

    def test_sift(self):
        rgb = np.random.default_rng(42).integers(256, size=(160, 160, 3), dtype=np.uint8)
        rows = extract_sift(rgb)
        self.assertGreater(len(rows), 0)
        self.assertEqual(rows.shape[1], 128)
        self.assertEqual(rows.dtype, np.float32)
        self.assertTrue(np.isfinite(rows).all())
        self.assertEqual(extract_sift(np.zeros_like(rgb)).shape, (0, 128))

    def test_selection_and_insufficient_descriptors(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "bad.jpg").write_bytes(b"broken")
            (root / "annotation.xml").write_text("<xml/>")
            for name, color in zip("abcd", ("red", "red", "blue", "green")):
                Image.new("RGB", (50, 50), color).save(root / f"{name}.png")
            seen = set()
            valid = select_images(root, seen)
            self.assertEqual(len(valid), 3)
            self.assertEqual(select_images(root, seen), [])
            sample = select_images(root, set(), 2)
            self.assertEqual(len(sample), 2)
            self.assertEqual(sample, select_images(root, set(), 2))
            with self.assertRaisesRegex(ValueError, "512"):
                collect_descriptors(root)

    def test_database_minimum(self):
        with self.assertRaisesRegex(ValueError, "1000"):
            prepare(Path("."), Path("."), 1000, False)

    def test_sampling(self):
        rows = np.arange(600).reshape(100, 6)
        self.assertIs(sample_descriptors(rows), rows)
        sample = sample_descriptors(rows, 20)
        np.testing.assert_array_equal(sample, sample_descriptors(rows, 20))
        self.assertEqual(len(np.unique(sample, axis=0)), 20)
