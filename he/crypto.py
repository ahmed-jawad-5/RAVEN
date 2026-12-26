"""he/crypto.py - encrypt node updates, aggregate them encrypted, decrypt the global model.

A .enc file is a NumPy zip archive (loaded with allow_pickle=False) holding JSON metadata
and the CKKS ciphertexts. Metadata is NOT encrypted: member id, round, row count, attack
names, key id and settings fingerprint are visible to the server.

Encrypted payload: [ coef (n_features) | intercept | fl_round | 1.0 ]
The last two values are checked after decryption to catch mixed-up rounds or wrong weights.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import tenseal as ts

from he.keys import SLOTS

FORMAT = 1


def file_checksum(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


def fingerprint(*items):
    """Short hash of arrays / strings / numbers, used to compare team-wide settings."""
    h = hashlib.sha256()
    for item in items:
        if isinstance(item, np.ndarray):
            h.update(np.ascontiguousarray(item, dtype="<f8").tobytes())
        else:
            h.update(json.dumps(item, sort_keys=True).encode())
        h.update(b"|")
    return h.hexdigest()[:16]


def _write(path, meta, chunks):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {f"ct{i}": np.frombuffer(c, dtype=np.uint8) for i, c in enumerate(chunks)}
    with open(path, "wb") as f:                      # file object: keeps the .enc extension
        np.savez(f, meta=np.array(json.dumps(meta)), **arrays)
    return path


def read_enc(path):
    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(str(z["meta"]))
        chunks = [z[f"ct{i}"].tobytes() for i in range(meta["n_chunks"])]
    return meta, chunks


def encrypt_update(path, ctx, key_info, *, coef, intercept, n, member_id, fl_round,
                   attacks, settings_id):
    """Called on a node. coef has shape (1, n_features), intercept shape (1,)."""
    coef, intercept = np.asarray(coef, float), np.asarray(intercept, float)
    if coef.ndim != 2 or coef.shape[0] != 1 or intercept.shape != (1,):
        raise ValueError("expected coef (1, n_features) and intercept (1,)")
    if not (np.isfinite(coef).all() and np.isfinite(intercept).all()):
        raise ValueError("NaN or inf in weights; refusing to encrypt")
    if int(n) <= 0:
        raise ValueError("n must be positive")
    vec = np.concatenate([coef[0], intercept, [float(fl_round), 1.0]])
    chunks = [ts.ckks_vector(ctx, vec[i:i + SLOTS].tolist()).serialize()
              for i in range(0, vec.size, SLOTS)]
    meta = {"format": FORMAT, "kind": "update", "key_id": key_info["key_id"],
            "fl_round": int(fl_round), "member_id": int(member_id), "n": int(n),
            "attacks": str(attacks), "n_features": int(coef.shape[1]),
            "n_chunks": len(chunks), "settings_id": settings_id}
    return _write(path, meta, chunks)


def aggregate(paths, ctx, key_info, *, fl_round, nodes, out_path, weighting="n", min_nodes=3):
    """Called on the server: sum_i (n_i / sum n) * Enc(model_i). No decryption happens."""
    if ctx.has_secret_key():
        raise RuntimeError("aggregate() must run without the secret key")
    nodes = sorted(nodes)
    if len(set(nodes)) != len(nodes) or len(nodes) < min_nodes:
        raise ValueError(f"need at least {min_nodes} different nodes, got {nodes}")
    if weighting not in ("n", "uniform"):
        raise ValueError("weighting must be 'n' or 'uniform'")
    updates = {}
    for k in nodes:
        meta, chunks = read_enc(paths[k])
        problems = []
        if meta.get("format") != FORMAT or meta.get("kind") != "update":
            problems.append("not a node update")
        if meta["key_id"] != key_info["key_id"]:
            problems.append(f"encrypted with another key ({meta['key_id']})")
        if meta["fl_round"] != fl_round:
            problems.append(f"file is for round {meta['fl_round']}")
        if meta["member_id"] != k:
            problems.append(f"file says node {meta['member_id']}")
        if meta["n"] <= 0:
            problems.append("n is not positive")
        if problems:
            raise ValueError(f"node {k}: " + "; ".join(problems))
        updates[k] = (meta, chunks)
    for field in ("n_features", "n_chunks", "settings_id"):
        values = {k: m[field] for k, (m, _) in updates.items()}
        if len(set(values.values())) != 1:
            raise ValueError(f"nodes disagree on {field}: {values}")

    total_n = sum(m["n"] for m, _ in updates.values())
    total = None
    for k in nodes:
        meta, chunks = updates[k]
        share = meta["n"] / total_n if weighting == "n" else 1 / len(nodes)
        scaled = [ts.ckks_vector_from(ctx, c) * share for c in chunks]
        total = scaled if total is None else [a + b for a, b in zip(total, scaled)]

    first = updates[nodes[0]][0]
    meta = {"format": FORMAT, "kind": "global", "key_id": key_info["key_id"],
            "fl_round": fl_round, "nodes": nodes, "total_n": total_n, "weighting": weighting,
            "rows_per_node": {str(k): updates[k][0]["n"] for k in nodes},
            "attacks_per_node": {str(k): updates[k][0]["attacks"] for k in nodes},
            "n_features": first["n_features"], "n_chunks": first["n_chunks"],
            "settings_id": first["settings_id"]}
    _write(out_path, meta, [c.serialize() for c in total])
    return meta


def decrypt_global(enc_path, ctx, key_info, *, fl_round, n_features, npz_path=None):
    """Called on a node. Returns (coef, intercept, meta); optionally writes global_round<R>.npz."""
    meta, chunks = read_enc(enc_path)
    if meta.get("format") != FORMAT or meta.get("kind") != "global":
        raise ValueError("not an encrypted global model")
    if meta["key_id"] != key_info["key_id"]:
        raise ValueError(f"encrypted with another key ({meta['key_id']}), you have {key_info['key_id']}")
    if meta["fl_round"] != fl_round or meta["n_features"] != n_features:
        raise ValueError(f"expected round {fl_round} / {n_features} features, file has "
                         f"round {meta['fl_round']} / {meta['n_features']}")
    vec = np.concatenate([ts.ckks_vector_from(ctx, c).decrypt() for c in chunks])
    if vec.size != n_features + 3:
        raise ValueError("unexpected payload size")
    if abs(vec[-1] - 1.0) > 1e-3 or abs(vec[-2] - fl_round) > 1e-3:
        raise ValueError(f"payload check failed (round {vec[-2]:.4f}, weight sum {vec[-1]:.4f}): "
                         "mixed rounds, wrong key or altered aggregation")
    coef, intercept = vec[:n_features].reshape(1, -1), vec[n_features:n_features + 1].copy()
    if not (np.isfinite(coef).all() and np.isfinite(intercept).all()):
        raise ValueError("NaN or inf in the decrypted model")
    if npz_path:                                     # same keys as the plaintext FedAvg export
        np.savez(npz_path, coef=coef, intercept=intercept, fl_round=fl_round,
                 nodes=",".join(map(str, meta["nodes"])), total_n=meta["total_n"])
    return coef, intercept, meta
