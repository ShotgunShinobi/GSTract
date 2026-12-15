"""Signed e-invoice QR codes (R9).

An e-invoice QR code carries a JWT signed by the Invoice Registration Portal
(IRP). Its payload holds both GSTINs, the invoice number, type and date, the
invoice value, item count, main HSN code and the IRN. We verify the signature
against public keys kept in config (they can change), then compare the payload
with the extracted fields.

The benchmark signs its synthetic QR codes with a synthetic key pair that
lives in config/irp_keys/. Real IRP public keys can be dropped in the same
folder; every *.pem public key there is tried.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import jwt
from cryptography.hazmat.primitives import serialization

PACKAGE_KEYS_DIR = Path(__file__).resolve().parent.parent / "config" / "irp_keys"
# Public keys tried by R9. GSTRACT_IRP_KEYS_DIR points at a folder of real IRP public keys in deployment.
KEYS_DIR = Path(os.environ.get("GSTRACT_IRP_KEYS_DIR") or PACKAGE_KEYS_DIR)
SYNTHETIC_PRIVATE_KEY = PACKAGE_KEYS_DIR / "synthetic_irp_private.pem"  # the generator always signs with this

DOC_TYPES = {"tax_invoice": "INV", "credit_note": "CRN", "bill_of_supply": "INV"}


def make_irn(supplier_gstin: str, fy: str, doc_type: str, doc_no: str) -> str:
    """IRN: SHA-256 over supplier GSTIN, financial year, document type and number."""
    return hashlib.sha256(f"{supplier_gstin}{fy}{doc_type}{doc_no}".encode()).hexdigest()


def financial_year(day: dt.date) -> str:
    start = day.year if day.month >= 4 else day.year - 1
    return f"{start}-{str(start + 1)[-2:]}"


def build_payload(*, seller_gstin: str, buyer_gstin: str | None, doc_no: str, doc_type: str, doc_date: dt.date,
                  total_value: float, item_count: int, main_hsn: str, irn: str, irn_date: dt.datetime) -> dict:
    data = {
        "SellerGstin": seller_gstin,
        "BuyerGstin": buyer_gstin or "URP",
        "DocNo": doc_no,
        "DocTyp": doc_type,
        "DocDt": doc_date.strftime("%d/%m/%Y"),
        "TotInvVal": round(total_value, 2),
        "ItemCnt": item_count,
        "MainHsnCode": main_hsn,
        "Irn": irn,
        "IrnDt": irn_date.strftime("%Y-%m-%d %H:%M:%S"),
    }
    return {"data": json.dumps(data, separators=(",", ":")), "iss": "NIC"}


def sign_payload(payload: dict, private_key_pem: bytes | None = None) -> str:
    key = private_key_pem or SYNTHETIC_PRIVATE_KEY.read_bytes()
    return jwt.encode(payload, key, algorithm="RS256", headers={"kid": "synthetic-irp-1"})


@lru_cache(maxsize=1)
def public_keys() -> tuple:
    keys = []
    for p in sorted(KEYS_DIR.glob("*.pem")):
        raw = p.read_bytes()
        if b"PRIVATE KEY" in raw:
            priv = serialization.load_pem_private_key(raw, password=None)
            keys.append(priv.public_key())
        else:
            keys.append(serialization.load_pem_public_key(raw))
    return tuple(keys)


@dataclass
class QRVerification:
    signature_valid: bool
    data: dict | None
    error: str | None = None


def verify_qr(token: str) -> QRVerification:
    token = token.strip()
    unverified = None
    try:
        unverified = jwt.decode(token, options={"verify_signature": False})
    except jwt.PyJWTError as e:
        return QRVerification(False, None, f"not a JWT: {e}")
    data = _data(unverified)
    for key in public_keys():
        try:
            claims = jwt.decode(token, key, algorithms=["RS256"], options={"verify_aud": False})
            return QRVerification(True, _data(claims))
        except jwt.InvalidSignatureError:
            continue
        except jwt.PyJWTError as e:
            return QRVerification(False, data, str(e))
    return QRVerification(False, data, "signature does not verify against any configured IRP key")


def _data(claims: dict) -> dict | None:
    raw = claims.get("data")
    if isinstance(raw, str):
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return None
    return raw if isinstance(raw, dict) else None


def ensure_synthetic_key() -> None:
    """Create the synthetic IRP key pair if missing (it is committed, so this is a fallback)."""
    if SYNTHETIC_PRIVATE_KEY.exists():
        return
    from cryptography.hazmat.primitives.asymmetric import rsa

    PACKAGE_KEYS_DIR.mkdir(parents=True, exist_ok=True)
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    SYNTHETIC_PRIVATE_KEY.write_bytes(
        key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption())
    )
    public_keys.cache_clear()
