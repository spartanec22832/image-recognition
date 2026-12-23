import csv
import json
import unittest
from contextlib import chdir
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from scripts import build_index
from src.encoder import encode_image, load_vocabulary
from src.search import DATABASE, HEADER, INDEX, ImageSearch, read_index


class EncoderTests(unittest.TestCase):
    @patch("src.encoder.extract_sift")
    def test_histogram(self, extract):
        extract.return_value = np.ones((5, 128), dtype=np.float32)
        vocabulary = Mock()
        vocabulary.predict.return_value = [511, 0, 511, 0, 511]
        vector = encode_image(np.zeros((10, 10, 3), dtype=np.uint8), vocabulary)
        vocabulary.predict.assert_called_once_with(extract.return_value)
        expected = np.zeros(512)
        expected[[0, 511]] = [2, 3]
        np.testing.assert_allclose(vector, expected / np.sqrt(13))
        self.assertEqual(vector.dtype, np.float32)
        self.assertTrue(np.isfinite(vector).all())
        self.assertAlmostEqual(np.linalg.norm(vector), 1, places=6)

    def test_no_descriptors(self):
        vocabulary = Mock()
        self.assertIsNone(encode_image(np.zeros((50, 50, 3), np.uint8), vocabulary))
        vocabulary.predict.assert_not_called()

    @patch("src.encoder.joblib.load")
    def test_wrong_vocabulary(self, load):
        for size, width in [(511, 128), (512, 64)]:
            load.return_value = Mock(n_clusters=size, n_features_in_=width)
            with self.assertRaises(ValueError):
                load_vocabulary(Path(__file__))


class IndexTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(chdir(self.enterContext(TemporaryDirectory())))
        DATABASE.mkdir(parents=True)
        INDEX.parent.mkdir()
        self.rows = []
        for i, pair in [(40, [0, 1]), (90, [1, 0]), (7, [0.6, 0.8])]:
            path = DATABASE / f"{i},test.png"
            Image.new("RGB", (50, 50)).save(path)
            self.rows.append([i, path.as_posix(), json.dumps(pair + [0] * 510)])
        self.write(self.rows)

    def write(self, rows):
        with INDEX.open("w", newline="", encoding="utf-8") as stream:
            csv.writer(stream).writerows([HEADER, *rows])

    @patch("src.search.encode_image")
    def test_neighbors_by_position(self, encode):
        encode.return_value = np.eye(1, 512, dtype=np.float32)[0]
        engine = ImageSearch(Mock())
        for k in (1, 2, 3):
            results = engine.search(Mock(), k)
            self.assertEqual([(i, p) for i, p, _ in results],
                             [(self.rows[j][0], self.rows[j][1]) for j in [1, 2, 0][:k]])
            np.testing.assert_allclose([r[2] for r in results], [0, 0.4, 1][:k])

    def test_invalid_queries(self):
        engine = ImageSearch(Mock())
        for k in (0, -1, 4, True, 1.5, "1"):
            with self.assertRaisesRegex(ValueError, "K"):
                engine.search(None, k)
        for image in (None, np.empty((0, 0, 3), np.uint8), np.zeros((50, 50, 3), np.uint8)):
            with self.assertRaises(ValueError):
                engine.search(image, 1)

    def test_bad_index(self):
        i, path, vector = self.rows[0]
        for rows in ([], [[1]], [self.rows[0], [i, *self.rows[1][1:]]],
                     [self.rows[0], [99, path, vector]], [[i, "missing.jpg", vector]],
                     [[i, str(Path(path).resolve()), vector]], [[i, str(INDEX), vector]],
                     [[i, "data/database/../../artifacts/database.csv", vector]]):
            self.write(rows)
            with self.assertRaises(ValueError):
                read_index()
        for raw in ("broken", "[1]", json.dumps([0] * 512), *(
                json.dumps([x] + [0] * 511) for x in (-1, 0.5, True, "1", np.nan, np.inf))):
            self.write([[i, path, raw]])
            with self.assertRaises(ValueError):
                read_index()
        for text in ("", "id,vector,path", 'id,image_path,vector\n1,"broken'):
            INDEX.write_text(text, encoding="utf-8")
            with self.assertRaises(ValueError):
                read_index()

    @patch("scripts.build_index.load_vocabulary")
    def test_failed_build_preserves_index(self, load):
        before = INDEX.read_bytes()
        (DATABASE / "bad.jpg").write_bytes(b"broken")
        with self.assertRaisesRegex(ValueError, "1000"):
            build_index.main()
        self.assertEqual(INDEX.read_bytes(), before)
        self.assertFalse(INDEX.with_suffix(".csv.tmp").exists())
