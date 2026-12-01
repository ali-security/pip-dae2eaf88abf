"""Regression tests for security fixes carried by the vendored requests.

CVE-2024-35195: once a request to a host was made with ``verify=False``, a
``requests.Session`` kept handing out connections from the same urllib3
connection pool to later requests to that host, even when those requested
certificate verification, because the pool key ignored the TLS settings.
"""

import ipaddress
import os
import socketserver
import ssl
import threading
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any, Iterator, NamedTuple, Optional, Tuple

import pytest

from pip._internal.network.session import PipSession
from pip._vendor import requests
from pip._vendor.requests.adapters import HTTPAdapter
from pip._vendor.urllib3.exceptions import InsecureRequestWarning

HOST = "127.0.0.1"
BODY = b"ok"
TIMEOUT = 10

pytestmark = pytest.mark.filterwarnings(
    f"ignore::{InsecureRequestWarning.__module__}.{InsecureRequestWarning.__name__}"
)


def _write_self_signed_cert(directory: Path, name: str) -> Tuple[str, str]:
    """Write a self-signed certificate valid for 127.0.0.1 and its key.

    Returns the paths of the certificate (usable as a CA bundle) and the key.
    """
    # Delay the import requiring cryptography, like the cert_factory fixture.
    from cryptography import x509
    from cryptography.hazmat.backends import default_backend
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import rsa
    from cryptography.x509.oid import NameOID

    key = rsa.generate_private_key(
        public_exponent=65537, key_size=2048, backend=default_backend()
    )
    subject = issuer = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, name)])
    now = datetime.now(timezone.utc)
    cert = (
        x509.CertificateBuilder()
        .subject_name(subject)
        .issuer_name(issuer)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - timedelta(days=1))
        .not_valid_after(now + timedelta(days=10))
        .add_extension(
            x509.SubjectAlternativeName(
                [x509.DNSName(name), x509.IPAddress(ipaddress.ip_address(HOST))]
            ),
            critical=False,
        )
        .sign(key, hashes.SHA256(), default_backend())
    )
    cert_path = os.path.join(str(directory), f"{name}-cert.pem")
    key_path = os.path.join(str(directory), f"{name}-key.pem")
    with open(cert_path, "wb") as f:
        f.write(cert.public_bytes(serialization.Encoding.PEM))
    with open(key_path, "wb") as f:
        f.write(
            key.private_bytes(
                encoding=serialization.Encoding.PEM,
                format=serialization.PrivateFormat.TraditionalOpenSSL,
                encryption_algorithm=serialization.NoEncryption(),
            )
        )
    return cert_path, key_path


class _OkHandler(BaseHTTPRequestHandler):
    # HTTP/1.1 keeps the connection alive, so the client pools and reuses it.
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:
        pass

    def do_GET(self) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/plain")
        self.send_header("Content-Length", str(len(BODY)))
        self.end_headers()
        self.wfile.write(BODY)


class _LocalHTTPSServer(socketserver.ThreadingMixIn, HTTPServer):
    daemon_threads = True

    def __init__(self, ssl_context: ssl.SSLContext) -> None:
        self.ssl_context = ssl_context
        super().__init__((HOST, 0), _OkHandler)

    def server_bind(self) -> None:
        # HTTPServer.server_bind() resolves the bound address through
        # socket.getfqdn(), a reverse-DNS lookup that can stall on some hosts.
        socketserver.TCPServer.server_bind(self)
        self.server_name = HOST
        self.server_port = self.server_address[1]

    def get_request(self) -> Tuple[Any, Any]:
        sock, addr = super().get_request()
        sock.settimeout(TIMEOUT)
        # Handshake in the request thread (see finish_request), so a client
        # rejecting the certificate never blocks the accept loop.
        tls_sock = self.ssl_context.wrap_socket(
            sock, server_side=True, do_handshake_on_connect=False
        )
        return tls_sock, addr

    def finish_request(self, request: Any, client_address: Any) -> None:
        try:
            request.do_handshake()
        except OSError:
            # Expected when the client verifies, and rejects, our certificate.
            return
        super().finish_request(request, client_address)

    def handle_error(self, request: Any, client_address: Any) -> None:
        # Connections dropped by the client are expected; keep output clean.
        pass


class _Certs(NamedTuple):
    server_cert: str
    server_key: str
    other_ca: str


class _Server(NamedTuple):
    url: str
    server_cert: str
    other_ca: str


@pytest.fixture(scope="module")
def certs(tmp_path_factory: pytest.TempPathFactory) -> _Certs:
    directory = tmp_path_factory.mktemp("vendored-requests-certs")
    server_cert, server_key = _write_self_signed_cert(directory, "server")
    # A valid CA bundle that did not issue the server certificate.
    other_ca, _ = _write_self_signed_cert(directory, "other")
    return _Certs(server_cert, server_key, other_ca)


@pytest.fixture
def https_server(certs: _Certs) -> Iterator[_Server]:
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.load_cert_chain(certs.server_cert, certs.server_key)
    server = _LocalHTTPSServer(ctx)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield _Server(
            f"https://{HOST}:{server.server_port}/",
            certs.server_cert,
            certs.other_ca,
        )
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=TIMEOUT)


def _make_session(kind: str, tmp_path: Path) -> requests.Session:
    session: requests.Session
    if kind == "requests":
        session = requests.Session()
    elif kind == "pip":
        session = PipSession()
    else:
        session = PipSession(cache=os.path.join(str(tmp_path), "cache"))
    # Keep the environment (proxies, REQUESTS_CA_BUNDLE, ...) out of the tests.
    session.trust_env = False
    return session


SESSION_KINDS = ["requests", "pip", "pip-cache"]


@pytest.mark.parametrize("kind", SESSION_KINDS)
def test_unverified_connection_not_reused_for_verified_request(
    https_server: _Server, kind: str, tmp_path: Path
) -> None:
    with _make_session(kind, tmp_path) as session:
        r1 = session.get(https_server.url, verify=False, timeout=TIMEOUT)
        assert r1.status_code == 200
        assert r1.content == BODY

        # The default (verify=True) must not reuse the unverified connection:
        # the self-signed server certificate has to be rejected.
        with pytest.raises(requests.exceptions.SSLError):
            session.get(https_server.url, timeout=TIMEOUT)


@pytest.mark.parametrize("kind", SESSION_KINDS)
def test_unverified_connection_not_reused_for_custom_ca_bundle(
    https_server: _Server, kind: str, tmp_path: Path
) -> None:
    with _make_session(kind, tmp_path) as session:
        r1 = session.get(https_server.url, verify=False, timeout=TIMEOUT)
        assert r1.status_code == 200

        with pytest.raises(requests.exceptions.SSLError):
            session.get(
                https_server.url, verify=https_server.other_ca, timeout=TIMEOUT
            )


@pytest.mark.parametrize("kind", SESSION_KINDS)
def test_custom_ca_connection_not_reused_for_other_ca_bundle(
    https_server: _Server, kind: str, tmp_path: Path
) -> None:
    with _make_session(kind, tmp_path) as session:
        r1 = session.get(
            https_server.url, verify=https_server.server_cert, timeout=TIMEOUT
        )
        assert r1.status_code == 200

        # Neither the default CA bundle nor an unrelated one trusts the server.
        with pytest.raises(requests.exceptions.SSLError):
            session.get(https_server.url, timeout=TIMEOUT)
        with pytest.raises(requests.exceptions.SSLError):
            session.get(
                https_server.url, verify=https_server.other_ca, timeout=TIMEOUT
            )


def test_verified_request_after_unverified_one_still_succeeds(
    https_server: _Server,
) -> None:
    with requests.Session() as session:
        session.trust_env = False
        r1 = session.get(https_server.url, verify=False, timeout=TIMEOUT)
        assert r1.status_code == 200
        r2 = session.get(
            https_server.url, verify=https_server.server_cert, timeout=TIMEOUT
        )
        assert r2.status_code == 200
        assert r2.content == BODY
        # And going back to verify=False keeps working too.
        r3 = session.get(https_server.url, verify=False, timeout=TIMEOUT)
        assert r3.status_code == 200


def _prepared(url: str) -> requests.PreparedRequest:
    return requests.Request("GET", url).prepare()


@pytest.mark.parametrize(
    "verify, expected_cert_reqs",
    [
        (True, "CERT_REQUIRED"),
        (False, "CERT_NONE"),
        (None, "CERT_NONE"),
    ],
)
def test_pool_key_attributes_verify_bool(
    verify: Optional[bool], expected_cert_reqs: str
) -> None:
    adapter = HTTPAdapter()
    host_params, pool_kwargs = adapter.build_connection_pool_key_attributes(
        _prepared("HTTPS://Example.COM:8443/simple/"), verify
    )
    assert host_params == {"scheme": "https", "host": "example.com", "port": 8443}
    assert pool_kwargs == {"cert_reqs": expected_cert_reqs}


def test_pool_key_attributes_verify_ca_bundle_file(tmp_path: Path) -> None:
    bundle = os.path.join(str(tmp_path), "bundle.pem")
    with open(bundle, "w"):
        pass
    _, pool_kwargs = HTTPAdapter().build_connection_pool_key_attributes(
        _prepared("https://example.com/"), bundle
    )
    assert pool_kwargs == {"cert_reqs": "CERT_REQUIRED", "ca_certs": bundle}


def test_pool_key_attributes_verify_ca_dir(tmp_path: Path) -> None:
    ca_dir = str(tmp_path)
    _, pool_kwargs = HTTPAdapter().build_connection_pool_key_attributes(
        _prepared("https://example.com/"), ca_dir
    )
    assert pool_kwargs == {"cert_reqs": "CERT_REQUIRED", "ca_cert_dir": ca_dir}


@pytest.mark.parametrize(
    "cert, expected",
    [
        (None, {}),
        ("client.pem", {"cert_file": "client.pem"}),
        (
            ("client.crt", "client.key"),
            {"cert_file": "client.crt", "key_file": "client.key"},
        ),
    ],
)
def test_pool_key_attributes_client_cert(cert: Any, expected: Any) -> None:
    _, pool_kwargs = HTTPAdapter().build_connection_pool_key_attributes(
        _prepared("https://example.com/"), True, cert
    )
    assert pool_kwargs == {"cert_reqs": "CERT_REQUIRED", **expected}


@pytest.mark.parametrize("proxies", [None, {"https": "http://proxy.invalid:3128"}])
def test_connection_pools_are_keyed_on_tls_settings(
    proxies: Any, tmp_path: Path
) -> None:
    bundle = os.path.join(str(tmp_path), "bundle.pem")
    with open(bundle, "w"):
        pass
    adapter = HTTPAdapter()
    request = _prepared("https://example.com/simple/")

    def pool(verify: Any, cert: Any = None) -> Any:
        return adapter.get_connection_with_tls_context(
            request, verify, proxies=proxies, cert=cert
        )

    unverified = pool(False)
    verified = pool(True)
    custom_ca = pool(bundle)
    client_cert = pool(True, ("client.crt", "client.key"))

    pools = [unverified, verified, custom_ca, client_cert]
    assert len({id(p) for p in pools}) == len(pools)
    assert unverified.cert_reqs == "CERT_NONE"
    assert verified.cert_reqs == "CERT_REQUIRED"
    assert custom_ca.ca_certs == bundle

    # Identical TLS settings still share a pool.
    assert pool(False) is unverified
    assert pool(True) is verified
    assert pool(bundle) is custom_ca


def test_get_connection_with_tls_context_invalid_port() -> None:
    request = _prepared("https://example.com:1/")
    request.url = "https://example.com:notaport/"
    with pytest.raises(requests.exceptions.InvalidURL):
        HTTPAdapter().get_connection_with_tls_context(request, True)
