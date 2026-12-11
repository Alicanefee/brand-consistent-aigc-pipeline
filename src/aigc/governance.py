"""Invisible watermark and C2PA content credentials.

Order matters: watermark (changes pixels) -> save -> C2PA sign (hashes the file). Any change
to the file after signing makes the credential invalid.
"""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
from PIL import Image

WATERMARK = b"KMRL"  # 32 bits
METHOD = "dwtDctSvd"


def add_watermark(image: Image.Image, payload: bytes = WATERMARK, method: str = METHOD) -> Image.Image:
    from imwatermark import WatermarkEncoder
    enc = WatermarkEncoder()
    enc.set_watermark("bytes", payload)
    bgr = np.asarray(image.convert("RGB"))[:, :, ::-1].copy()
    return Image.fromarray(enc.encode(bgr, method)[:, :, ::-1].copy())


def read_watermark(image: Image.Image, length: int = len(WATERMARK), method: str = METHOD) -> bytes:
    from imwatermark import WatermarkDecoder
    bgr = np.asarray(image.convert("RGB"))[:, :, ::-1].copy()
    return bytes(WatermarkDecoder("bytes", 8 * length).decode(bgr, method))


def bit_accuracy(found: bytes, expected: bytes = WATERMARK) -> float:
    """1.0 = perfect, about 0.5 = random."""
    a, b = (np.unpackbits(np.frombuffer(x, dtype=np.uint8)) for x in (found, expected))
    return float((a == b).mean())


def make_test_certificates(folder: str | Path) -> tuple[Path, Path]:
    """Self-made CA + signing certificate, for DEMO use. Validators will call it untrusted."""
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    cert_path, key_path = folder / "chain.pem", folder / "signing.key"
    if cert_path.exists() and key_path.exists():
        return cert_path, key_path
    now = datetime.now(timezone.utc)

    def name(cn):
        return x509.Name([x509.NameAttribute(NameOID.ORGANIZATION_NAME, "Kumrel Kahve (fictional, test only)"),
                          x509.NameAttribute(NameOID.COMMON_NAME, cn)])

    def usage(ca):
        return x509.KeyUsage(digital_signature=not ca, key_cert_sign=ca, crl_sign=ca, content_commitment=False,
                             key_encipherment=False, data_encipherment=False, key_agreement=False,
                             encipher_only=False, decipher_only=False)

    ca_key, key = ec.generate_private_key(ec.SECP256R1()), ec.generate_private_key(ec.SECP256R1())
    ski = x509.SubjectKeyIdentifier.from_public_key(ca_key.public_key())

    def base(cn, pub, days):
        return (x509.CertificateBuilder().subject_name(name(cn)).issuer_name(name("Test CA")).public_key(pub)
                .serial_number(x509.random_serial_number()).not_valid_before(now - timedelta(days=1))
                .not_valid_after(now + timedelta(days=days)))

    ca = (base("Test CA", ca_key.public_key(), 730)
          .add_extension(x509.BasicConstraints(ca=True, path_length=0), True)
          .add_extension(usage(ca=True), True).add_extension(ski, False).sign(ca_key, hashes.SHA256()))
    leaf = (base("Test signer", key.public_key(), 365)
            .add_extension(x509.BasicConstraints(ca=False, path_length=None), True)
            .add_extension(usage(ca=False), True)
            .add_extension(x509.ExtendedKeyUsage([ExtendedKeyUsageOID.EMAIL_PROTECTION]), False)
            .add_extension(x509.AuthorityKeyIdentifier.from_issuer_subject_key_identifier(ski), False)
            .add_extension(x509.SubjectKeyIdentifier.from_public_key(key.public_key()), False)
            .sign(ca_key, hashes.SHA256()))
    pem = serialization.Encoding.PEM
    cert_path.write_bytes(leaf.public_bytes(pem) + ca.public_bytes(pem))
    key_path.write_bytes(key.private_bytes(pem, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()))
    return cert_path, key_path


def sign_c2pa(source: str | Path, dest: str | Path, model: str, certs: str | Path = "certs") -> None:
    import c2pa
    cert, key = make_test_certificates(certs)
    manifest = {
        "claim_generator_info": [{"name": "brand-consistent-aigc-pipeline", "version": "0.1.0"}],
        "title": Path(dest).name,
        "assertions": [{"label": "c2pa.actions.v2", "data": {"actions": [{
            "action": "c2pa.created",
            "digitalSourceType": "http://cv.iptc.org/newscodes/digitalsourcetype/trainedAlgorithmicMedia",
            "softwareAgent": {"name": model}}]}}],
    }
    info = c2pa.C2paSignerInfo(alg=b"es256", sign_cert=cert.read_bytes(), private_key=key.read_bytes(), ta_url=None)
    Path(dest).unlink(missing_ok=True)
    with c2pa.Signer.from_info(info) as signer, c2pa.Builder(json.dumps(manifest)) as builder:
        builder.sign_file(str(source), str(dest), signer)


def read_c2pa(path: str | Path) -> dict | None:
    """None if there is no credential; otherwise its state, problems and manifest."""
    import c2pa
    reader = c2pa.Reader.try_create(str(path))
    if reader is None:
        return None
    with reader:
        results = reader.get_validation_results() or {}
        failures = (results.get("activeManifest") or {}).get("failure", [])
        return {"state": reader.get_validation_state(), "problems": [f.get("code") for f in failures],
                "manifest": reader.get_active_manifest()}
