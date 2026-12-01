"""Regression tests for security fixes carried by the vendored urllib3.

CVE-2023-45803: on a ``303 See Other`` redirect urllib3 switched the request
method to GET but kept forwarding the original request body and its
content-specific headers to the redirect target.
"""

import json
import socketserver
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any, Dict, Iterator

import pytest

from pip._vendor.urllib3 import HTTPConnectionPool, PoolManager
from pip._vendor.urllib3._collections import HTTPHeaderDict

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


@pytest.fixture
def redirect_server() -> Iterator[_LocalHTTPServer]:
    server = _LocalHTTPServer(("127.0.0.1", 0), _RedirectHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=10)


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
