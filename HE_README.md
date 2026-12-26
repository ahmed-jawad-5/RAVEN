# RAVEN with single-key homomorphic encryption (CKKS, TenSEAL)

## Flow
    node: retrain.ipynb ──► fl/update_round<R>_node<K>.enc ──► server: aggregation_round1.ipynb
    node: decrypt_global.ipynb ◄── fl/global_round<R>.enc ◄──┘

Server: one laptop with the public key only. Nodes: members 1-4, all with the same secret key.
The same files are used for every round; only `ROUND` / `FL_ROUND` changes.

## 1. Install (every laptop, Windows PowerShell, Python 3.12)
    cd C:\Users\User\Downloads\RAVEN
    py -3.12 -m venv .venv
    Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
    .\.venv\Scripts\Activate.ps1
    python -m pip install --upgrade pip
    pip install -r requirements.txt
    python -m ipykernel install --user --name raven --display-name "RAVEN (py3.12)"
    python -c "import tenseal, sklearn; print(tenseal.__version__, sklearn.__version__)"   # 0.3.18 1.8.0
    python -m unittest discover -s tests -v                                              # 8 tests, all ok

Linux server: `python3.12 -m venv .venv && source .venv/bin/activate`, then the same pip commands.
Open notebooks with `jupyter lab` and pick the kernel "RAVEN (py3.12)".

All laptops need byte-identical `Model/tfidf.pkl`, `Model/svm.pkl`, `data/train.csv`, `data/test.csv`
and the same code.

## 2. Keys (once, before round 1)
On **node 1** only:

    python -m he.keys generate
    python -m he.keys export        # asks for a passphrase (12+ characters) -> keys\node_key_bundle.raven
    python -m he.keys server-kit    # -> server_kit\  (public context + key info, no secret)

- Send `node_key_bundle.raven` to nodes 2, 3, 4 (USB or direct message). **Never to the server.**
- Tell them the passphrase separately (in person or by phone), not in the same chat.
- Avoid a group chat or repository that the server member can read.
- Send the two files in `server_kit\` to the server member.

On **nodes 2, 3, 4**:

    python -m he.keys import path\to\node_key_bundle.raven
    python -m he.keys info          # key_id must be the same on all four

Then delete the received bundle. Never commit `keys/` (it is in `.gitignore`).

## 3. Server setup
Copy the project without `data/`, create `keys\`, and put the two `server_kit` files in it.
Delete from the server's `fl/` every old `update_round*.npz` and `global_round*.npz`
(the notebook refuses to run while they are there).

## 4. One round
### Each node (K = 1, 2, 3, 4)
1. In `retrain.ipynb`, Cell 1, set only: `PROJECT_DIR`, `MEMBER_ID = K`, `ATTACKS`, `ADV_FILE`.
   `FL_ROUND` is 1 now. Leave all team-wide settings alone.
2. Run all cells. The last one must print `OK`.
3. Send the server `fl/update_round1_nodeK.enc` and the printed checksum. Nothing else.

### Server
1. Put the four `.enc` files in `fl/`.
2. In `aggregation_round1.ipynb` set `PROJECT_DIR` and `ROUND = 1`. Run all cells.
3. Send `fl/global_round1.enc` and its checksum to all four nodes.

### Each node again
1. Put `global_round1.enc` in `fl/`.
2. In `decrypt_global.ipynb` set `PROJECT_DIR`, `MEMBER_ID`, `ROUND = 1`. Run all cells.
   This writes `fl/global_round1.npz`, `Model/svm_global_round1.pkl` and `fl/history.csv`.

## 5. Rounds 2 to 11
Same steps with `FL_ROUND = R` (node), `ROUND = R` (server and decrypt). Keep
`global_round<R-1>.enc` in `fl/`: round R starts from it. Do not generate a new key between rounds.

## 6. Threat model
**Protected:** an honest-but-curious server, one that follows the protocol but looks at what it
receives, cannot read node weights, node bias or the global model.

**Not protected**
- **Metadata** is visible to the server: member id, round, row count, attack names, file sizes, timing.
- **One shared key.** Any node can decrypt any update it gets hold of. Server + one node together break the privacy.
- **Nodes can infer about each other.** A node sees the average. With 4 nodes, 3 cooperating nodes can compute the 4th node's weights.
- **A malicious server** can alter, drop, replay or reweight ciphertexts. CKKS gives no integrity.
  The checks (key id, round, member, settings, payload marker) catch mistakes, not a determined attacker.
  Checksums only help if sent by a different channel from the file.
- **A malicious node** can send poisoned weights. The server can no longer inspect them.
- **Decrypted results must never go back to the server.** CKKS is approximate; sharing decryptions with
  the party that computed on the ciphertexts can leak the secret key.
- **Model leakage** from the final model (for example membership inference) is not addressed.
- **Local files** (`keys/secret_context.bin`, `fl/local/`) are unencrypted on disk. The secret context is
  as safe as the laptop.
- **Key loss or leak:** generate a new key, redistribute, and re-run the current round. Keep the old key
  if you still need to open old `.enc` files.

This is privacy protection only. It does not make the classifier more robust to attacks.

## 7. What changed
| File | Change |
|---|---|
| `he/keys.py` | new: key generation, passphrase bundle (scrypt + AES-GCM), server kit |
| `he/crypto.py` | new: encrypt, weighted aggregation on ciphertexts, decrypt, checks |
| `retrain.ipynb` | loads the key; decrypts the previous global model for round 2+; sends `.enc`; plaintext copy in `fl/local/`; `HE_NODES`; old outputs cleared |
| `aggregation_round1.ipynb` | rewritten as a server-only notebook: public key, checks, encrypted FedAvg |
| `decrypt_global.ipynb` | new: the old server notebook's evaluation, `.pkl` export and history, now on a node |
| `tests/test_he.py`, `tests/compare_fedavg.py` | new |
| `requirements.txt` | adds tenseal, cryptography, matplotlib, ipykernel, jupyterlab |
| `.gitignore` | new: keys, bundles, plaintext updates |
| `fl/update_round1_node2.npz` | moved to `fl/local/` |

Unchanged: `attacker.py`, `evaluation.py`, `config.py`, `attacks/`, `Model/preprocess.py`, data, TF-IDF, SVM.

**No longer possible on the server:** the update-size / cosine diagnostics, per-node evaluation and the
NaN check on received weights. Nodes check for NaN before encrypting and after decrypting, and each
node's own report has its before/after results.

CKKS settings: degree 8192, coefficient bits [60, 40, 40, 60], scale 2^40 (within the 218-bit limit for
128-bit security). 10,000 weights + bias + 2 check values use 3 ciphertexts.
