"""Authenticated encryption for sealed ground-truth vaults using vetted OpenSSL.

Uses LibreSSL/OpenSSL AES-256-CBC with PBKDF2-HMAC-SHA256 (200,000 iterations)
and Encrypt-then-MAC HMAC-SHA256 (independent PBKDF2-derived MAC key). Secret
material is passed only via subprocess environment variables (never CLI args),
and the previously disclosed Phase 2.5 placeholder passphrase is rejected.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import secrets
import subprocess
from pathlib import Path
from typing import Any, Dict, Optional


VAULT_FORMAT_VERSION = "SDB-VAULT-V2-OPENSSL-AES256-ETM"
PBKDF2_ITERATIONS = 200_000
DISCLOSED_FORBIDDEN_PASSPHRASES = frozenset({"SDB-PILOT-CHANGE-ME-2026"})
DEFAULT_KEYFILE_PATH = Path.home() / ".sdb_operator" / "vault.key"


def _validate_secret(secret: str) -> str:
    cleaned = secret.strip()
    if len(cleaned) < 16:
        raise ValueError("Vault secret must be at least 16 characters")
    if cleaned in DISCLOSED_FORBIDDEN_PASSPHRASES:
        raise ValueError(
            "Refusing to use previously disclosed default passphrase. "
            "Use a private secret via --keyfile, SDB_VAULT_KEYFILE, or SDB_VAULT_PASSPHRASE."
        )
    return cleaned


def resolve_operator_secret(
    passphrase: Optional[str] = None,
    keyfile: Optional[str] = None,
) -> str:
    """Resolve private operator secret from keyfile or environment (never hardcoded)."""
    kf = keyfile or os.environ.get("SDB_VAULT_KEYFILE")
    if kf:
        p = Path(kf).expanduser()
        if not p.exists():
            raise FileNotFoundError(f"Operator keyfile not found: {p}")
        return _validate_secret(p.read_text(encoding="utf-8"))

    pw = passphrase or os.environ.get("SDB_VAULT_PASSPHRASE")
    if pw:
        return _validate_secret(pw)

    if DEFAULT_KEYFILE_PATH.exists():
        return _validate_secret(DEFAULT_KEYFILE_PATH.read_text(encoding="utf-8"))

    raise ValueError(
        "No private vault secret configured. Provide --keyfile, set SDB_VAULT_KEYFILE "
        "or SDB_VAULT_PASSPHRASE, or run experiments/rotate_vault_secret.py."
    )


def generate_private_keyfile(keyfile_path: Path = DEFAULT_KEYFILE_PATH) -> Path:
    """Create a 256-bit random keyfile outside the repository with 0700/0600 permissions."""
    keyfile_path = keyfile_path.expanduser()
    keyfile_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(keyfile_path.parent, 0o700)
    except OSError:
        pass
    secret_hex = secrets.token_hex(32)
    keyfile_path.write_text(secret_hex + "\n", encoding="utf-8")
    try:
        os.chmod(keyfile_path, 0o600)
    except OSError:
        pass
    return keyfile_path


def _derive_subkeys(secret: str, mac_salt: bytes) -> tuple[str, bytes]:
    """Derive independent encryption passphrase material and HMAC-SHA256 key."""
    master = hashlib.pbkdf2_hmac(
        "sha256", secret.encode("utf-8"), mac_salt, PBKDF2_ITERATIONS, dklen=64
    )
    enc_pass_hex = master[:32].hex()
    mac_key = master[32:]
    return enc_pass_hex, mac_key


def encrypt_vault_json(payload: Dict[str, Any], passphrase: str) -> Dict[str, str]:
    """Encrypt a JSON-serializable dict via vetted OpenSSL AES-256-CBC + HMAC-SHA256."""
    secret = _validate_secret(passphrase)
    plaintext = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    mac_salt = os.urandom(16)
    enc_pass_hex, mac_key = _derive_subkeys(secret, mac_salt)

    env = dict(os.environ)
    env["SDB_OPENSSL_PASS"] = enc_pass_hex
    proc = subprocess.run(
        [
            "openssl",
            "enc",
            "-aes-256-cbc",
            "-pbkdf2",
            "-iter",
            str(PBKDF2_ITERATIONS),
            "-salt",
            "-pass",
            "env:SDB_OPENSSL_PASS",
        ],
        input=plaintext,
        capture_output=True,
        env=env,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"OpenSSL encryption failed: {proc.stderr.decode('utf-8', 'replace')}")

    ciphertext = proc.stdout
    tag = hmac.new(mac_key, mac_salt + ciphertext, hashlib.sha256).digest()
    return {
        "format": VAULT_FORMAT_VERSION,
        "cipher": "openssl-aes-256-cbc-pbkdf2-sha256-etm",
        "pbkdf2_iterations": str(PBKDF2_ITERATIONS),
        "mac_salt_b64": base64.b64encode(mac_salt).decode("ascii"),
        "ciphertext_b64": base64.b64encode(ciphertext).decode("ascii"),
        "hmac_sha256_b64": base64.b64encode(tag).decode("ascii"),
    }


def decrypt_vault_json(envelope: Dict[str, str], passphrase: str) -> Dict[str, Any]:
    """Verify HMAC-SHA256 tag (Encrypt-then-MAC) before invoking OpenSSL decryption."""
    if envelope.get("format") != VAULT_FORMAT_VERSION:
        raise ValueError(f"Unsupported vault format: {envelope.get('format')}")
    secret = _validate_secret(passphrase)
    mac_salt = base64.b64decode(envelope["mac_salt_b64"])
    ciphertext = base64.b64decode(envelope["ciphertext_b64"])
    expected_tag = base64.b64decode(envelope["hmac_sha256_b64"])

    enc_pass_hex, mac_key = _derive_subkeys(secret, mac_salt)
    actual_tag = hmac.new(mac_key, mac_salt + ciphertext, hashlib.sha256).digest()
    if not hmac.compare_digest(actual_tag, expected_tag):
        raise ValueError("Vault authentication failed: invalid secret or tampered file")

    env = dict(os.environ)
    env["SDB_OPENSSL_PASS"] = enc_pass_hex
    proc = subprocess.run(
        [
            "openssl",
            "enc",
            "-d",
            "-aes-256-cbc",
            "-pbkdf2",
            "-iter",
            str(PBKDF2_ITERATIONS),
            "-salt",
            "-pass",
            "env:SDB_OPENSSL_PASS",
        ],
        input=ciphertext,
        capture_output=True,
        env=env,
        check=False,
    )
    if proc.returncode != 0:
        raise ValueError("OpenSSL decryption failed: invalid secret or corrupted ciphertext")
    return json.loads(proc.stdout.decode("utf-8"))


def save_encrypted_vault(path: Path, payload: Dict[str, Any], passphrase: str) -> str:
    """Save encrypted vault to disk with owner-only permissions (0600) and return SHA-256."""
    path.parent.mkdir(parents=True, exist_ok=True)
    envelope = encrypt_vault_json(payload, passphrase)
    raw = json.dumps(envelope, indent=2, sort_keys=True).encode("utf-8")
    path.write_bytes(raw)
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass
    return hashlib.sha256(raw).hexdigest()


def load_encrypted_vault(path: Path, passphrase: str) -> Dict[str, Any]:
    envelope = json.loads(path.read_text(encoding="utf-8"))
    return decrypt_vault_json(envelope, passphrase)
