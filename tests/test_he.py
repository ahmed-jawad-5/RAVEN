"""Tests on the project's real weights. Run from the project folder:  python -m unittest discover -s tests -v
Uses temporary keys and folders; your keys/ and fl/ are not touched."""
import shutil
import tempfile
import unittest
from pathlib import Path

import joblib
import numpy as np
import tenseal as ts

from he import crypto, keys

ROOT = Path(__file__).resolve().parent.parent


class TestHE(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp())
        keys.generate(cls.tmp / "keys")
        cls.secret, cls.info = keys.load_secret(cls.tmp / "keys")
        keys.server_kit(cls.tmp / "keys", cls.tmp / "server")
        cls.public, _ = keys.load_public(cls.tmp / "server")
        clf = joblib.load(ROOT / "Model" / "svm.pkl")
        cls.n_features = clf.coef_.shape[1]
        rng = np.random.default_rng(42)
        # svm.pkl plus small noise gives four different, realistically sized models
        cls.models = {k: (clf.coef_ + rng.normal(0, 0.01, clf.coef_.shape),
                          clf.intercept_ + rng.normal(0, 0.01, 1)) for k in (1, 2, 3, 4)}
        cls.rows = {1: 1766, 2: 2194, 3: 1797, 4: 1765}
        cls.paths = {k: cls.update(k) for k in cls.models}

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp)

    @classmethod
    def update(cls, k, name=None, **change):
        args = dict(coef=cls.models[k][0], intercept=cls.models[k][1], n=cls.rows[k], member_id=k,
                    fl_round=1, attacks="spelling", settings_id="same")
        args.update(change)
        return crypto.encrypt_update(cls.tmp / (name or f"u{k}.enc"), cls.secret, cls.info, **args)

    def agg(self, paths=None, **kw):
        args = dict(fl_round=1, nodes=[1, 2, 3, 4], out_path=self.tmp / "g.enc")
        args.update(kw)
        return crypto.aggregate(paths or self.paths, self.public, self.info, **args)

    def decrypt(self, **kw):
        args = dict(fl_round=1, n_features=self.n_features)
        args.update(kw)
        return crypto.decrypt_global(self.tmp / "g.enc", self.secret, self.info, **args)

    def test_round_trip(self):
        _, chunks = crypto.read_enc(self.paths[1])
        back = np.concatenate([ts.ckks_vector_from(self.secret, c).decrypt() for c in chunks])
        self.assertLess(np.abs(back[:self.n_features] - self.models[1][0][0]).max(), 1e-5)

    def test_matches_plaintext_fedavg(self):
        for weighting in ("n", "uniform"):
            self.agg(weighting=weighting)
            coef, intercept, meta = self.decrypt(npz_path=self.tmp / "g.npz")
            w = [self.rows[k] if weighting == "n" else 1 for k in (1, 2, 3, 4)]
            for got, i in ((coef, 0), (intercept, 1)):
                want = sum(s * self.models[k][i] for s, k in zip(w, (1, 2, 3, 4))) / sum(w)
                self.assertLess(np.abs(got - want).max(), 1e-5)
            self.assertEqual(meta["total_n"], sum(self.rows.values()))
            saved = np.load(self.tmp / "g.npz")
            self.assertEqual(saved["coef"].shape, (1, self.n_features))
            self.assertEqual(int(saved["fl_round"]), 1)

    def test_server_cannot_decrypt(self):
        self.assertFalse(self.public.has_secret_key())
        _, chunks = crypto.read_enc(self.paths[1])
        with self.assertRaises(ValueError):
            ts.ckks_vector_from(self.public, chunks[0]).decrypt()

    def test_server_folder_with_secret_is_rejected(self):
        with self.assertRaises(RuntimeError):
            keys.load_public(self.tmp / "keys")
        with self.assertRaises(RuntimeError):
            crypto.aggregate(self.paths, self.secret, self.info, fl_round=1, nodes=[1, 2, 3, 4],
                             out_path=self.tmp / "x.enc")

    def test_bad_inputs_rejected(self):
        cases = {"round": dict(fl_round=2), "member": dict(member_id=3), "settings": dict(settings_id="other"),
                 "features": dict(coef=self.models[2][0][:, :100])}
        for name, change in cases.items():
            with self.subTest(name), self.assertRaises(ValueError):
                self.agg({**self.paths, 2: self.update(2, f"bad_{name}.enc", **change)})
        with self.assertRaises(ValueError):
            self.agg(nodes=[1, 2])
        with self.assertRaises(ValueError):
            self.update(1, "nan.enc", intercept=np.array([np.nan]))

    def test_other_key_rejected(self):
        keys.generate(self.tmp / "keys2")
        ctx2, info2 = keys.load_secret(self.tmp / "keys2")
        self.agg()
        with self.assertRaises(ValueError):
            crypto.decrypt_global(self.tmp / "g.enc", ctx2, info2, fl_round=1, n_features=self.n_features)
        other = crypto.encrypt_update(self.tmp / "k2.enc", ctx2, info2, coef=self.models[2][0],
                                      intercept=self.models[2][1], n=10, member_id=2, fl_round=1,
                                      attacks="x", settings_id="same")
        with self.assertRaises(ValueError):
            self.agg({**self.paths, 2: other})

    def test_wrong_round_on_decrypt(self):
        self.agg()
        with self.assertRaises(ValueError):
            self.decrypt(fl_round=2)

    def test_key_bundle(self):
        out = keys.export_bundle("correct horse battery", self.tmp / "keys", self.tmp / "b.raven")
        with self.assertRaises(ValueError):
            keys.import_bundle(out, "wrong passphrase!!", self.tmp / "imp")
        info = keys.import_bundle(out, "correct horse battery", self.tmp / "imp")
        self.assertEqual(info["key_id"], self.info["key_id"])
        self.assertTrue(keys.load_secret(self.tmp / "imp")[0].has_secret_key())


if __name__ == "__main__":
    unittest.main()
