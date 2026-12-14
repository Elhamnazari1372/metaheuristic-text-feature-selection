import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
import tarfile
import io

import numpy as np
from feature_selection.data import read_reuters, synthetic_documents
from feature_selection.objective import decode_mask, vectorize, SVMFeatureSelection
from feature_selection.__main__ import ALGORITHMS
from niapy.task import Task


class TestFeatureSelection(unittest.TestCase):
    def test_mask(self):
        np.testing.assert_array_equal(decode_mask([.2, .9, .1, .9], 50), [0, 1, 0, 1])
        self.assertEqual(decode_mask([0, 0, 0]).sum(), 1)
        self.assertEqual(decode_mask([1, 1, 1], 33).sum(), 1)

    def test_archive_parser(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / "reuters.tar.gz"
            text = ('<REUTERS TOPICS="YES" LEWISSPLIT="TRAIN" NEWID="1">'
                    '<TOPICS><D>earn</D><D>acq</D></TOPICS><BODY>Profit &amp; growth</BODY></REUTERS>'
                    '<REUTERS TOPICS="YES" LEWISSPLIT="TEST" NEWID="2">'
                    '<TOPICS><D>earn</D></TOPICS><BODY>Heldout</BODY></REUTERS>').encode()
            with tarfile.open(path, "w:gz") as archive:
                info = tarfile.TarInfo("reut2-000.sgm")
                info.size = len(text)
                archive.addfile(info, io.BytesIO(text))
            train, test = read_reuters(path)
            self.assertEqual(len(train), 2)
            self.assertEqual({r.identifier for r in train}, {"1"})
            self.assertEqual(train[0].text, "Profit & growth")
            self.assertEqual(test[0].identifier, "2")

    def test_optimizers_and_grouped_cv(self):
        train, test = synthetic_documents()
        X, Xt, terms = vectorize(train, test)
        self.assertEqual(X.shape[1], Xt.shape[1])
        y = np.array([r.topic for r in train])
        groups = np.array([r.identifier for r in train])
        for name, cls in ALGORITHMS.items():
            with self.subTest(algorithm=name):
                problem = SVMFeatureSelection(X, y, groups, percent=50)
                for a, b in problem.splits:
                    self.assertFalse(set(groups[a]) & set(groups[b]))
                kwargs = dict(population_size=5, seed=1234)
                if name == "ga":
                    kwargs["tournament_size"] = 3
                solution, value = cls(**kwargs).run(Task(problem, max_iters=2))
                self.assertTrue(np.isfinite(value))
                self.assertEqual(decode_mask(solution, 50).sum(), int(np.ceil(len(terms)/2)))
                self.assertAlmostEqual(problem.evaluate(solution), value)


if __name__ == "__main__":
    unittest.main()
