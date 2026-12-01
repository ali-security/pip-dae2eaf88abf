"""Regression tests for CVE-2024-39689 (GHSA-248v-346w-9cwc).

The vendored certifi bundle must no longer trust the "GLOBALTRUST 2020"
root certificate, which was distrusted following Mozilla's investigation
of the e-commerce monitoring GmbH CA.
"""

from __future__ import annotations

import hashlib
import ssl
from typing import List

from pip._vendor import certifi

GLOBALTRUST_2020_LABEL = "GLOBALTRUST 2020"
GLOBALTRUST_2020_SHA256 = (
    "9a296a5182d1d451a2e37f439b74daafa267523329f90f9a0d2007c334e23c9a"
)


def _load_vendored_ca_certs() -> List[bytes]:
    """Load the vendored bundle the way pip's TLS stack does and return
    the DER encoding of every trusted certificate."""
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    ctx.load_verify_locations(cafile=certifi.where())
    return ctx.get_ca_certs(binary_form=True)


def test_vendored_certifi_does_not_trust_globaltrust_2020() -> None:
    fingerprints = {
        hashlib.sha256(der).hexdigest() for der in _load_vendored_ca_certs()
    }
    assert GLOBALTRUST_2020_SHA256 not in fingerprints


def test_vendored_certifi_contents_omit_globaltrust_2020() -> None:
    assert GLOBALTRUST_2020_LABEL not in certifi.contents()


def test_vendored_certifi_bundle_still_loads() -> None:
    ders = _load_vendored_ca_certs()
    assert len(ders) > 100
    assert certifi.contents().count("-----BEGIN CERTIFICATE-----") == len(ders)
