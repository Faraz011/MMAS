import unittest

from mmas import MMAS


class APISmokeTest(unittest.TestCase):
    def test_mmas_class_init(self):
        mmas = MMAS(".")
        self.assertIsNotNone(mmas)

    def test_get_mert_columns_smoke(self):
        mmas = MMAS(".")

        class DummyDF:
            columns = ["MERT_Emb_0", "foo", "MERT_Emb_12"]

        cols = mmas.get_mert_columns(DummyDF())
        self.assertEqual(cols, ["MERT_Emb_0", "MERT_Emb_12"])


if __name__ == "__main__":
    unittest.main()
