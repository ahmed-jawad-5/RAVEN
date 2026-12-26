"""he/keys.py - create, distribute and load the CKKS keys.

  python -m he.keys generate          one node only, once: creates keys/
  python -m he.keys export            same node: passphrase-protected bundle for the other nodes
  python -m he.keys import FILE       other nodes: unpack the bundle into keys/
  python -m he.keys server-kit        same node: folder for the server (public context only)
  python -m he.keys info              show which key this laptop has
"""
import argparse
import getpass
import hashlib
import json
import os
import secrets
import shutil
import sys
from pathlib import Path

import tenseal as ts
from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

KEY_DIR = Path(__file__).resolve().parent.parent / "keys"
SECRET_FILE, PUBLIC_FILE, INFO_FILE = "secret_context.bin", "public_context.bin", "key_info.json"
BUNDLE_FILE = "node_key_bundle.raven"
MAGIC = b"RAVENKEY1"

# 8192 allows up to 218 coefficient bits at 128-bit security; 60+40+40+60 = 200.
# One 40-bit level is used by the server's multiplication with n_i / sum(n).
POLY_DEGREE = 8192
COEFF_BITS = [60, 40, 40, 60]
SCALE_BITS = 40
SLOTS = POLY_DEGREE // 2


def generate(key_dir=KEY_DIR, force=False):
    key_dir = Path(key_dir)
    if (key_dir / SECRET_FILE).exists() and not force:
        raise FileExistsError(f"{key_dir / SECRET_FILE} already exists. A new key makes old "
                              "encrypted files unreadable; use --force only if you mean it.")
    ctx = ts.context(ts.SCHEME_TYPE.CKKS, poly_modulus_degree=POLY_DEGREE,
                     coeff_mod_bit_sizes=COEFF_BITS)
    ctx.global_scale = 2 ** SCALE_BITS
    # Add and multiply-by-plaintext need neither Galois nor relinearisation keys.
    opts = dict(save_public_key=True, save_galois_keys=False, save_relin_keys=False)
    secret = ctx.serialize(save_secret_key=True, **opts)
    public = ctx.serialize(save_secret_key=False, **opts)
    info = {"key_id": secrets.token_hex(8),
            "public_sha256": hashlib.sha256(public).hexdigest(),
            "scheme": "CKKS", "poly_modulus_degree": POLY_DEGREE,
            "coeff_mod_bit_sizes": COEFF_BITS, "scale_bits": SCALE_BITS}
    key_dir.mkdir(parents=True, exist_ok=True)
    (key_dir / SECRET_FILE).write_bytes(secret)
    (key_dir / PUBLIC_FILE).write_bytes(public)
    (key_dir / INFO_FILE).write_text(json.dumps(info, indent=2))
    try:
        os.chmod(key_dir / SECRET_FILE, 0o600)
    except OSError:
        pass                                   # Windows: rely on the user-profile permissions
    return info


def load_info(key_dir=KEY_DIR):
    return json.loads((Path(key_dir) / INFO_FILE).read_text())


def load_public(key_dir=KEY_DIR):
    """For the server. Refuses to continue if a secret key is anywhere near."""
    key_dir = Path(key_dir)
    if (key_dir / SECRET_FILE).exists() or (key_dir / BUNDLE_FILE).exists():
        raise RuntimeError(f"Secret key material found in {key_dir}. The server must never have it.")
    data = (key_dir / PUBLIC_FILE).read_bytes()
    info = load_info(key_dir)
    if hashlib.sha256(data).hexdigest() != info["public_sha256"]:
        raise RuntimeError("public_context.bin does not match key_info.json")
    ctx = ts.context_from(data)
    if ctx.has_secret_key():
        raise RuntimeError("This 'public' context contains the secret key. Generate a new key.")
    return ctx, info


def load_secret(key_dir=KEY_DIR):
    """For the local nodes."""
    path = Path(key_dir) / SECRET_FILE
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run: python -m he.keys import <bundle>")
    ctx = ts.context_from(path.read_bytes())
    if not ctx.has_secret_key():
        raise RuntimeError(f"{path} holds no secret key")
    return ctx, load_info(key_dir)


def _wrap_key(passphrase, salt):
    return hashlib.scrypt(passphrase.encode(), salt=salt, n=2 ** 15, r=8, p=1,
                          maxmem=64 * 1024 * 1024, dklen=32)


def export_bundle(passphrase, key_dir=KEY_DIR, out=None):
    key_dir = Path(key_dir)
    out = Path(out or key_dir / BUNDLE_FILE)
    if len(passphrase) < 12:
        raise ValueError("Use a passphrase of at least 12 characters")
    parts = [(key_dir / f).read_bytes() for f in (INFO_FILE, PUBLIC_FILE, SECRET_FILE)]
    plain = b"".join(len(p).to_bytes(8, "big") + p for p in parts)
    salt, nonce = os.urandom(16), os.urandom(12)
    out.write_bytes(MAGIC + salt + nonce +
                    AESGCM(_wrap_key(passphrase, salt)).encrypt(nonce, plain, MAGIC))
    return out


def import_bundle(bundle, passphrase, key_dir=KEY_DIR):
    blob, m = Path(bundle).read_bytes(), len(MAGIC)
    if blob[:m] != MAGIC:
        raise ValueError("Not a RAVEN key bundle")
    salt, nonce, body = blob[m:m + 16], blob[m + 16:m + 28], blob[m + 28:]
    try:
        plain = AESGCM(_wrap_key(passphrase, salt)).decrypt(nonce, body, MAGIC)
    except InvalidTag:
        raise ValueError("Wrong passphrase, or the bundle was modified") from None
    key_dir = Path(key_dir)
    key_dir.mkdir(parents=True, exist_ok=True)
    pos = 0
    for name in (INFO_FILE, PUBLIC_FILE, SECRET_FILE):
        size = int.from_bytes(plain[pos:pos + 8], "big")
        (key_dir / name).write_bytes(plain[pos + 8:pos + 8 + size])
        pos += 8 + size
    try:
        os.chmod(key_dir / SECRET_FILE, 0o600)
    except OSError:
        pass
    return load_info(key_dir)


def server_kit(key_dir=KEY_DIR, out="server_kit"):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for name in (PUBLIC_FILE, INFO_FILE):
        shutil.copy(Path(key_dir) / name, out / name)
    return out


def _passphrase(confirm=False):
    value = os.environ.get("RAVEN_KEY_PASSPHRASE") or getpass.getpass("Passphrase: ")
    if confirm and not os.environ.get("RAVEN_KEY_PASSPHRASE"):
        if getpass.getpass("Repeat passphrase: ") != value:
            sys.exit("Passphrases differ")
    return value


def main():
    p = argparse.ArgumentParser(description="RAVEN CKKS key management")
    p.add_argument("command", choices=["generate", "export", "import", "server-kit", "info"])
    p.add_argument("bundle", nargs="?")
    p.add_argument("--force", action="store_true")
    a = p.parse_args()
    try:
        if a.command == "generate":
            print("Created keys/ | key_id", generate(force=a.force)["key_id"])
        elif a.command == "export":
            print("Wrote", export_bundle(_passphrase(confirm=True)))
        elif a.command == "import":
            if not a.bundle:
                sys.exit("Usage: python -m he.keys import <bundle file>")
            print("Imported key_id", import_bundle(a.bundle, _passphrase())["key_id"])
        elif a.command == "server-kit":
            print("Send the two files in", server_kit(), "to the server")
        else:
            print(json.dumps(load_info(), indent=2))
            print("secret key on this laptop:", (KEY_DIR / SECRET_FILE).exists())
    except (OSError, ValueError, RuntimeError) as e:
        sys.exit(f"ERROR: {e}")


if __name__ == "__main__":
    main()
