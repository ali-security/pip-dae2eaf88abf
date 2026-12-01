"""Regression tests for security fixes carried by the vendored urllib3.

CVE-2023-45803: on a ``303 See Other`` redirect urllib3 switched the request
method to GET but kept forwarding the original request body and its
content-specific headers to the redirect target.

CVE-2024-37891: on a cross-origin redirect urllib3 stripped the
``Authorization`` and ``Cookie`` headers but kept forwarding the
``Proxy-Authorization`` header to the redirect target.
"""

import json
import socketserver
import threading
import urllib.parse
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any, Dict, Iterator, Tuple, Type

import pytest

from pip._vendor.urllib3 import HTTPConnectionPool, PoolManager, ProxyManager
from pip._vendor.urllib3._collections import HTTPHeaderDict
from pip._vendor.urllib3.util.retry import Retry

SECRET_BODY = b"password=hunter2&token=s3cr3t"

CONTENT_SPECIFIC_HEADERS = {
    "Content-Encoding": "identity",
    "Content-Language": "en",
    "Content-Location": "/original",
    "Content-Type": "application/x-www-form-urlencoded",
    "Digest": "sha-256=X48E9qOokqqrvdts8nOJRJN3OWDUoyWxBf7kbu9DBPE=",
    "Last-Modified": "Wed, 21 Oct 2015 07:28:00 GMT",
}

OTHER_HEADERS = {
    "X-Custom-Header": "kept",
    "Accept": "application/json",
}


class _RedirectHandler(BaseHTTPRequestHandler):
    """Redirect ``/redirect-<status>`` to ``/echo``, which echoes the request."""

    def log_message(self, format: str, *args: Any) -> None:
        pass

    def _read_body(self) -> bytes:
        length = int(self.headers.get("Content-Length") or 0)
        if length:
            return self.rfile.read(length)
        return b""

    def _handle(self) -> None:
        # Always consume the request body so the socket is clean on close.
        body = self._read_body()
        if self.path.startswith("/redirect-"):
            status = int(self.path[len("/redirect-") :])
            self.send_response(status)
            self.send_header("Location", "/echo")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return

        payload = json.dumps(
            {
                "method": self.command,
                "headers": dict(self.headers.items()),
                "body": body.decode("latin-1"),
            }
        ).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    do_GET = _handle
    do_POST = _handle
    do_PUT = _handle


class _LocalHTTPServer(socketserver.ThreadingMixIn, HTTPServer):
    daemon_threads = True

    def server_bind(self) -> None:
        # HTTPServer.server_bind() resolves the bound address through
        # socket.getfqdn(), a reverse-DNS lookup that can stall on some hosts.
        socketserver.TCPServer.server_bind(self)
        self.server_name = "127.0.0.1"
        self.server_port = self.server_address[1]


def _serve(handler: Type[BaseHTTPRequestHandler]) -> Iterator[_LocalHTTPServer]:
    server = _LocalHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=10)


@pytest.fixture
def redirect_server() -> Iterator[_LocalHTTPServer]:
    yield from _serve(_RedirectHandler)


def _echo(response: Any) -> Dict[str, Any]:
    assert response.status == 200
    return json.loads(response.data.decode("utf-8"))


def _assert_body_and_content_headers_dropped(echo: Dict[str, Any]) -> None:
    assert echo["method"] == "GET"
    assert echo["body"] == ""
    received = HTTPHeaderDict(echo["headers"])
    for name in CONTENT_SPECIFIC_HEADERS:
        assert name not in received, name
    assert "Content-Length" not in received
    for name, value in OTHER_HEADERS.items():
        assert received.get(name) == value, name


def test_prepare_for_method_change_removes_content_headers() -> None:
    headers = HTTPHeaderDict(CONTENT_SPECIFIC_HEADERS)
    headers["content-length"] = str(len(SECRET_BODY))
    headers.update(OTHER_HEADERS)

    result = headers._prepare_for_method_change()

    assert result is headers
    assert sorted(result.keys()) == sorted(OTHER_HEADERS)
    for name, value in OTHER_HEADERS.items():
        assert result[name] == value


def test_prepare_for_method_change_without_content_headers() -> None:
    headers = HTTPHeaderDict(OTHER_HEADERS)
    assert dict(headers._prepare_for_method_change()) == OTHER_HEADERS


def test_connection_pool_303_redirect_drops_body_and_content_headers(
    redirect_server: _LocalHTTPServer,
) -> None:
    request_headers = {**CONTENT_SPECIFIC_HEADERS, **OTHER_HEADERS}
    original_headers = dict(request_headers)
    with HTTPConnectionPool("127.0.0.1", redirect_server.server_port) as pool:
        response = pool.urlopen(
            "POST",
            "/redirect-303",
            body=SECRET_BODY,
            headers=request_headers,
            timeout=10,
        )
    _assert_body_and_content_headers_dropped(_echo(response))
    # The caller's headers mapping must not be modified.
    assert request_headers == original_headers


def test_connection_pool_303_redirect_drops_form_fields(
    redirect_server: _LocalHTTPServer,
) -> None:
    with HTTPConnectionPool("127.0.0.1", redirect_server.server_port) as pool:
        response = pool.request(
            "POST",
            "/redirect-303",
            fields={"password": "hunter2"},
            timeout=10,
        )
    echo = _echo(response)
    assert echo["method"] == "GET"
    assert echo["body"] == ""
    assert "Content-Type" not in HTTPHeaderDict(echo["headers"])


def test_connection_pool_303_redirect_keeps_pool_default_headers(
    redirect_server: _LocalHTTPServer,
) -> None:
    pool_headers = {"Content-Type": "text/plain", "X-Custom-Header": "kept"}
    with HTTPConnectionPool(
        "127.0.0.1", redirect_server.server_port, headers=pool_headers
    ) as pool:
        response = pool.urlopen("POST", "/redirect-303", body=SECRET_BODY, timeout=10)
        echo = _echo(response)
        assert echo["method"] == "GET"
        assert echo["body"] == ""
        received = HTTPHeaderDict(echo["headers"])
        assert "Content-Type" not in received
        assert received.get("X-Custom-Header") == "kept"
    # The pool-level default headers must not be modified.
    assert pool_headers == {"Content-Type": "text/plain", "X-Custom-Header": "kept"}


def test_pool_manager_303_redirect_drops_body_and_content_headers(
    redirect_server: _LocalHTTPServer,
) -> None:
    url = f"http://127.0.0.1:{redirect_server.server_port}/redirect-303"
    request_headers = {**CONTENT_SPECIFIC_HEADERS, **OTHER_HEADERS}
    original_headers = dict(request_headers)
    with PoolManager() as http:
        response = http.urlopen(
            "POST", url, body=SECRET_BODY, headers=request_headers, timeout=10
        )
    _assert_body_and_content_headers_dropped(_echo(response))
    assert request_headers == original_headers


def test_pool_manager_303_redirect_drops_form_fields(
    redirect_server: _LocalHTTPServer,
) -> None:
    url = f"http://127.0.0.1:{redirect_server.server_port}/redirect-303"
    with PoolManager() as http:
        response = http.request("POST", url, fields={"password": "hunter2"}, timeout=10)
    echo = _echo(response)
    assert echo["method"] == "GET"
    assert echo["body"] == ""
    assert "Content-Type" not in HTTPHeaderDict(echo["headers"])


@pytest.mark.parametrize("use_pool_manager", [False, True])
def test_307_redirect_keeps_method_and_body(
    redirect_server: _LocalHTTPServer, use_pool_manager: bool
) -> None:
    # 307 requires the method and body to be preserved; only 303 changes them.
    headers = {"Content-Type": "text/plain", "X-Custom-Header": "kept"}
    if use_pool_manager:
        url = f"http://127.0.0.1:{redirect_server.server_port}/redirect-307"
        with PoolManager() as http:
            response = http.urlopen(
                "POST", url, body=SECRET_BODY, headers=headers, timeout=10
            )
    else:
        with HTTPConnectionPool("127.0.0.1", redirect_server.server_port) as pool:
            response = pool.urlopen(
                "POST", "/redirect-307", body=SECRET_BODY, headers=headers, timeout=10
            )
    echo = _echo(response)
    assert echo["method"] == "POST"
    assert echo["body"] == SECRET_BODY.decode("latin-1")
    received = HTTPHeaderDict(echo["headers"])
    assert received.get("Content-Type") == "text/plain"
    assert received.get("X-Custom-Header") == "kept"


SENSITIVE_HEADERS = {
    "Authorization": "Basic dXNlcjpwYXNzd29yZA==",
    "Proxy-Authorization": "Basic cHJveHk6czNjcjN0",
    "Cookie": "session=s3cr3t",
}


class _HeaderEchoHandler(BaseHTTPRequestHandler):
    """``/redirect?status=<code>&target=<url>`` redirects to ``target``; any
    other path echoes the request target and headers back as JSON.

    Request targets in absolute form are accepted as well, so the server also
    works as a plain HTTP forward proxy.
    """

    def log_message(self, format: str, *args: Any) -> None:
        pass

    def do_GET(self) -> None:
        url = urllib.parse.urlsplit(self.path)
        if url.path == "/redirect":
            query = urllib.parse.parse_qs(url.query)
            self.send_response(int(query["status"][0]))
            self.send_header("Location", query["target"][0])
            self.send_header("Content-Length", "0")
            self.end_headers()
            return

        payload = json.dumps(
            {"target": self.path, "headers": dict(self.headers.items())}
        ).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


@pytest.fixture
def origin_server() -> Iterator[_LocalHTTPServer]:
    yield from _serve(_HeaderEchoHandler)


@pytest.fixture
def other_origin_server() -> Iterator[_LocalHTTPServer]:
    yield from _serve(_HeaderEchoHandler)


def _base_url(server: _LocalHTTPServer) -> str:
    return f"http://127.0.0.1:{server.server_port}"


def _follow_redirect(
    http: PoolManager,
    origin_url: str,
    target_url: str,
    headers: Dict[str, str],
    status: int = 302,
    **urlopen_kw: Any,
) -> Tuple[str, HTTPHeaderDict]:
    """Request ``origin_url``/redirect, which redirects to ``target_url``, and
    return the request target and the headers the redirect target received."""
    response = http.request(
        "GET",
        f"{origin_url}/redirect",
        fields={"status": str(status), "target": target_url},
        headers=headers,
        timeout=10,
        **urlopen_kw,
    )
    # Only the redirect target answers 200, so the redirect was followed.
    echo = _echo(response)
    return echo["target"], HTTPHeaderDict(echo["headers"])


def test_retry_default_remove_headers_on_redirect() -> None:
    assert "Proxy-Authorization" in Retry.DEFAULT_REMOVE_HEADERS_ON_REDIRECT
    expected = {"authorization", "proxy-authorization", "cookie"}
    assert Retry().remove_headers_on_redirect == expected
    # PoolManager falls back to these when it is not handed a Retry instance.
    assert Retry.DEFAULT.remove_headers_on_redirect == expected
    assert Retry.from_int(5).remove_headers_on_redirect == expected
    assert Retry().new(redirect=2).remove_headers_on_redirect == expected


@pytest.mark.parametrize("status", [301, 302, 303, 307, 308])
@pytest.mark.parametrize("lowercase", [False, True], ids=["canonical", "lowercase"])
def test_cross_origin_redirect_strips_proxy_authorization(
    origin_server: _LocalHTTPServer,
    other_origin_server: _LocalHTTPServer,
    status: int,
    lowercase: bool,
) -> None:
    # Same host, different port: a different origin for urllib3.
    headers = {**SENSITIVE_HEADERS, "X-Other": "kept"}
    if lowercase:
        headers = {name.lower(): value for name, value in headers.items()}
    with PoolManager() as http:
        target, received = _follow_redirect(
            http,
            _base_url(origin_server),
            f"{_base_url(other_origin_server)}/headers",
            headers,
            status=status,
        )
    assert target == "/headers"
    assert received["Host"] == f"127.0.0.1:{other_origin_server.server_port}"
    for name in SENSITIVE_HEADERS:
        assert name not in received, name
    assert received.get("X-Other") == "kept"


def test_same_origin_redirect_keeps_proxy_authorization(
    origin_server: _LocalHTTPServer,
) -> None:
    with PoolManager() as http:
        target, received = _follow_redirect(
            http,
            _base_url(origin_server),
            f"{_base_url(origin_server)}/headers",
            {**SENSITIVE_HEADERS, "X-Other": "kept"},
        )
    assert target == "/headers"
    assert received["Host"] == f"127.0.0.1:{origin_server.server_port}"
    for name, value in SENSITIVE_HEADERS.items():
        assert received.get(name) == value, name
    assert received.get("X-Other") == "kept"


def test_cross_origin_redirect_without_header_removal_keeps_proxy_authorization(
    origin_server: _LocalHTTPServer,
    other_origin_server: _LocalHTTPServer,
) -> None:
    with PoolManager() as http:
        target, received = _follow_redirect(
            http,
            _base_url(origin_server),
            f"{_base_url(other_origin_server)}/headers",
            dict(SENSITIVE_HEADERS),
            retries=Retry(remove_headers_on_redirect=[]),
        )
    assert target == "/headers"
    assert received["Host"] == f"127.0.0.1:{other_origin_server.server_port}"
    for name, value in SENSITIVE_HEADERS.items():
        assert received.get(name) == value, name


def test_cross_origin_redirect_with_custom_header_removal(
    origin_server: _LocalHTTPServer,
    other_origin_server: _LocalHTTPServer,
) -> None:
    with PoolManager() as http:
        target, received = _follow_redirect(
            http,
            _base_url(origin_server),
            f"{_base_url(other_origin_server)}/headers",
            {"X-API-Secret": "foo", **SENSITIVE_HEADERS},
            retries=Retry(remove_headers_on_redirect=["X-API-Secret"]),
        )
    assert target == "/headers"
    assert received["Host"] == f"127.0.0.1:{other_origin_server.server_port}"
    assert "X-API-Secret" not in received
    for name, value in SENSITIVE_HEADERS.items():
        assert received.get(name) == value, name


def test_proxy_manager_cross_origin_redirect_keeps_proxy_credentials(
    origin_server: _LocalHTTPServer,
) -> None:
    # The proxy's own credentials are re-added by ProxyManager on every hop,
    # so stripping Proxy-Authorization from the request headers on a
    # cross-origin redirect must not stop them from reaching the proxy.
    proxy_auth = SENSITIVE_HEADERS["Proxy-Authorization"]
    with ProxyManager(
        _base_url(origin_server), proxy_headers={"Proxy-Authorization": proxy_auth}
    ) as http:
        target, received = _follow_redirect(
            http,
            "http://origin.invalid",
            "http://other.invalid/headers",
            {"Authorization": SENSITIVE_HEADERS["Authorization"]},
        )
    # Requests to a plain HTTP proxy use the absolute-form request target.
    assert target == "http://other.invalid/headers"
    assert "Authorization" not in received
    assert received.get("Proxy-Authorization") == proxy_auth
