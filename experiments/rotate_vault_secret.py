"""Operator-only script to rotate the sealed vault secret and re-freeze manifests.

Generates a fresh 256-bit private keyfile outside the repository
(default: ~/.sdb_operator/vault.key with 0700 dir / 0600 file permissions),
re-encrypts results/phase2_5/blind_pilot/sealed_vault.enc using vetted OpenSSL
AES-256-CBC + PBKDF2-HMAC-SHA256 + Encrypt-then-MAC HMAC-SHA256, and updates
the frozen SHA-256 manifest in experiments/protocol_v2_5_frozen.json.

Never prints secret material to stdout or stderr.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from environments.vault_crypto import (
    DEFAULT_KEYFILE_PATH,
    generate_private_keyfile,
    resolve_operator_secret,
)
from experiments.phase25_calibration_and_prep import (
    PROTOCOL_FROZEN_PATH,
    build_frozen_blind_pilot,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Rotate sealed vault secret (vetted OpenSSL AES-256-CBC + HMAC-SHA256) and re-freeze manifest."
    )
    parser.add_argument(
        "--keyfile",
        default=str(DEFAULT_KEYFILE_PATH),
        help="Path to private keyfile outside the repository (default: ~/.sdb_operator/vault.key).",
    )
    parser.add_argument(
        "--reuse-existing",
        action="store_true",
        help="Reuse existing keyfile/env secret instead of generating a new random key.",
    )
    args = parser.parse_args()

    kf_path = Path(args.keyfile).expanduser()
    if args.reuse_existing:
        secret = resolve_operator_secret(keyfile=str(kf_path) if kf_path.exists() else None)
    else:
        generate_private_keyfile(kf_path)
        secret = resolve_operator_secret(keyfile=str(kf_path))

    blind_pilot = build_frozen_blind_pilot(vault_passphrase=secret, active_budget=4)

    if not PROTOCOL_FROZEN_PATH.exists():
        raise SystemExit(f"Frozen protocol not found: {PROTOCOL_FROZEN_PATH}")

    proto = json.loads(PROTOCOL_FROZEN_PATH.read_text(encoding="utf-8"))
    proto["protocol_version"] = "2.5.1-frozen-openssl-vault"
    proto["vault_cipher"] = "openssl-aes-256-cbc-pbkdf2-sha256-etm"
    proto["blind_pilot_manifest"]["encrypted_vault_sha256"] = blind_pilot["encrypted_vault_sha256"]
    proto["blind_pilot_manifest"]["packet_sha256"] = blind_pilot["packet_sha256"]
    PROTOCOL_FROZEN_PATH.write_text(json.dumps(proto, indent=2, sort_keys=True), encoding="utf-8")

    print(
        json.dumps(
            {
                "status": "VAULT_ROTATED_AND_REFROZEN",
                "vault_cipher": "openssl-aes-256-cbc-pbkdf2-sha256-etm",
                "keyfile_location": str(kf_path),
                "encrypted_vault_sha256": blind_pilot["encrypted_vault_sha256"],
                "leakage_audit_passed": blind_pilot["leakage_audit"]["all_leakage_checks_passed"],
                "protocol_file": "experiments/protocol_v2_5_frozen.json",
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
