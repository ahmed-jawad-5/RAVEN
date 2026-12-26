"""Compare encrypted FedAvg with plaintext FedAvg on real node updates.

  python tests/compare_fedavg.py --updates FOLDER [--round 1] [--out comparison_report.md]

FOLDER holds the four PLAINTEXT update_round<R>_node<K>.npz files. This is a team validation
step on one trusted laptop, not part of the private protocol: collect the files only if the
team agrees. Temporary keys are used.
"""
import argparse
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import joblib
import numpy as np
import pandas as pd

import config
from attacker import run_attack
from he import crypto, keys

NODES = [1, 2, 3, 4]
ATTACKS = ["spelling", "code_switching", "homoglyph"]


class Linear:
    """Gives run_attack() the two methods it needs."""
    def __init__(self, w, b):
        self.w, self.b = w, b

    def decision_function(self, X):
        return np.asarray(X @ self.w.T).ravel() + self.b[0]

    def predict(self, X):
        return (self.decision_function(X) > 0).astype(int)


def evaluate(model, test):
    from Model.preprocess import clean_text
    clf, tfidf = model
    X = tfidf.transform([clean_text(t) for t in test["text"]])
    scores, pred = clf.decision_function(X), clf.predict(X)
    correct = pred == test["label"].values
    result = {"clean accuracy": correct.mean()}
    for name in ATTACKS:
        wins = 0
        for (sid, row), ok in zip(test.iterrows(), correct):
            if ok:
                res = run_attack(model, row["text"], int(row["label"]), name, sid)
                wins += bool(res and res["success"])
        result[f"{name} attack success rate"] = wins / correct.sum()
    return scores, pred, result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--updates", required=True)
    p.add_argument("--round", type=int, default=1)
    p.add_argument("--out", default="comparison_report.md")
    p.add_argument("--repeats", type=int, default=20)
    a = p.parse_args()

    ups = {k: np.load(Path(a.updates) / f"update_round{a.round}_node{k}.npz") for k in NODES}
    n = {k: int(ups[k]["n"]) for k in NODES}
    share = {k: n[k] / sum(n.values()) for k in NODES}
    plain_w = sum(share[k] * ups[k]["coef"] for k in NODES)
    plain_b = sum(share[k] * ups[k]["intercept"] for k in NODES)
    n_features = plain_w.shape[1]

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        keys.generate(tmp / "keys")
        secret, info = keys.load_secret(tmp / "keys")
        keys.server_kit(tmp / "keys", tmp / "server")
        public, _ = keys.load_public(tmp / "server")
        t_enc, t_agg, t_dec, t_plain = [], [], [], []
        for _ in range(a.repeats):
            paths = {}
            for k in NODES:
                t = time.perf_counter()
                paths[k] = crypto.encrypt_update(
                    tmp / f"u{k}.enc", secret, info, coef=ups[k]["coef"], intercept=ups[k]["intercept"],
                    n=n[k], member_id=k, fl_round=a.round, attacks=str(ups[k]["attacks"]), settings_id="compare")
                t_enc.append(time.perf_counter() - t)
            t = time.perf_counter()
            crypto.aggregate(paths, public, info, fl_round=a.round, nodes=NODES, out_path=tmp / "g.enc")
            t_agg.append(time.perf_counter() - t)
            t = time.perf_counter()
            w, b, _ = crypto.decrypt_global(tmp / "g.enc", secret, info, fl_round=a.round, n_features=n_features)
            t_dec.append(time.perf_counter() - t)
            t = time.perf_counter()
            sum(share[k] * ups[k]["coef"] for k in NODES)
            t_plain.append(time.perf_counter() - t)
        up_kb = np.mean([paths[k].stat().st_size for k in NODES]) / 1024
        down_kb = (tmp / "g.enc").stat().st_size / 1024
        plain_kb = np.mean([(Path(a.updates) / f"update_round{a.round}_node{k}.npz").stat().st_size for k in NODES]) / 1024

    want = np.concatenate([plain_w[0], plain_b])
    diff = np.abs(np.concatenate([w[0], b]) - want)
    tfidf = joblib.load(config.TFIDF_PATH)
    test = pd.read_csv(config.TEST_CSV, index_col="id", encoding="utf-8")
    s_p, y_p, r_p = evaluate((Linear(plain_w, plain_b), tfidf), test)
    s_e, y_e, r_e = evaluate((Linear(w, b), tfidf), test)

    ms = lambda x: f"{np.median(x) * 1000:.2f} ms"
    lines = [
        f"# Plaintext vs encrypted FedAvg, round {a.round}", "",
        f"Nodes {NODES}, rows {n} (total {sum(n.values())}), {n_features} weights + 1 bias.", "",
        "## Numerical error", "", "| Measure | Value |", "|---|---|",
        f"| Maximum absolute error | {diff.max():.3e} |",
        f"| Mean absolute error | {diff.mean():.3e} |",
        f"| Relative error (L2 norm of difference / norm of plaintext) | {np.linalg.norm(diff) / np.linalg.norm(want):.3e} |",
        f"| Maximum element-wise relative error (\\|w\\| > 1e-3 only) | {(diff[np.abs(want) > 1e-3] / np.abs(want[np.abs(want) > 1e-3])).max():.3e} |",
        "", "## Test-set behaviour", "", "| Measure | Plaintext | Encrypted |", "|---|---|---|",
        *[f"| {m} | {r_p[m]:.4%} | {r_e[m]:.4%} |" for m in r_p],
        "", f"Different predictions: **{int((y_p != y_e).sum())} of {len(test)}**. "
            f"Maximum decision-score difference: {np.abs(s_p - s_e).max():.3e}. "
            f"Smallest absolute plaintext score: {np.abs(s_p).min():.3e}.",
        "", f"## Cost (median of {a.repeats} runs on this machine)", "", "| Step | Value |", "|---|---|",
        f"| Encrypt, per node | {ms(t_enc)} |",
        f"| Server aggregation, 4 nodes (includes file read and write) | {ms(t_agg)} |",
        f"| Decrypt global model (includes file read) | {ms(t_dec)} |",
        f"| Plaintext weighted average, for reference | {ms(t_plain)} |",
        f"| Upload per node | {up_kb:.0f} KB (plaintext npz: {plain_kb:.0f} KB) |",
        f"| Download per node | {down_kb:.0f} KB |", ""]
    Path(a.out).write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
