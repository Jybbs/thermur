"""
Holds `Served`, one file a test serves over HTTP on the loopback address,
answering range requests with an entity tag and the file's size, or with
neither as the Apache server the WRF-SFIRE dataset publishes through does,
behind a redirect from another path, failing the requests a case lines up,
and printing the traceback of a failure in a handler before the case ends
unless the client closed or reset the connection.
"""

from collections.abc import Iterator
from contextlib      import contextmanager, suppress
from http.server     import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib         import Path
from pydantic        import BaseModel
from threading       import Thread
from typing          import Literal


class Served(BaseModel, extra="forbid", use_attribute_docstrings=True):
    """
    One file served at `/files/<name>` and redirected to from
    `/moved/<name>`, beside each range the server sent and the failures it
    has yet to answer with.
    """

    path: Path
    """
    The file served.
    """

    etag: str | None = '"sample"'
    """
    The revision served for HEAD and GET, or `None` to send no `ETag`.
    """

    faults: list[
        Literal[
            "cut", "dropped", "merged", "missing", "shifted", "short",
            "stalled", "throttled", "unavailable", "whole", "wrong-total"
        ]
    ] = []
    """
    Faults to serve in successive GET responses, where `stalled` sends only
    the first byte of the body and holds the connection open until the client
    closes it, failing the case where `timeout` passes first.
    """

    fragment: int = 0
    """
    The most bytes sent at once, zero for the whole body.
    """

    kept_alive: int = 100
    """
    The most requests one connection answers before the server closes it,
    100 by default, as Apache's `MaxKeepAliveRequests` sets it.
    """

    loop: bool = False
    """
    Whether the redirect sends the client to the same address.
    """

    opened: int = 0
    """
    The count of connections the server accepted.
    """

    requests: list[str] = []
    """
    The `Range` header of each request answered with no fault, recorded
    before the body is written.
    """

    sent: list[tuple[int, int]] = []
    """
    The offset and the length of each range sent whole, in the order sent,
    recorded before the body is written.
    """

    totals: bool = True
    """
    Whether the `Content-Range` of a single range states the file's size
    rather than `*`, which the `wrong-total` fault overrides.
    """

    validators: list[str | None] = []
    """
    Each range request's precondition.
    """

    @property
    def bytes_sent(self) -> int:
        """
        Sums the lengths of every range sent whole.
        """
        return sum(length for _, length in self.sent)

    @contextmanager
    def serving(self) -> Iterator[str]:
        """
        Serves the file from a thread for the length of the block, and waits
        on leaving it for each connection's thread to end.

        Yields:
            The address the file is redirected to from, under the loopback
            address and the port the system chose.
        """
        served = self

        class Handler(BaseHTTPRequestHandler):
            """
            Answers each request for the file, its range, or its redirect,
            keeping the connection open between requests as HTTP/1.1 does.
            """

            protocol_version = "HTTP/1.1"
            timeout          = 5
            """
            The longest the handler waits on a read or a write, in seconds,
            before it closes the connection with nothing printed, as Apache's
            `KeepAliveTimeout` sets it by default, so a connection a case
            leaves open ends before `serving` waits on its thread.
            """

            def do_GET(self):
                """
                Answers with the range the request names, or with a
                multipart body holding each range it names in the reverse
                order, each part's `Content-Range` in the form the dataset's
                server writes it, with no unit and no total, or with the
                fault lined up next.
                """
                if self.moved():
                    return

                data   = served.path.read_bytes()
                header = self.headers["Range"]
                spans  = [
                    (int(start), min(int(end), len(data) - 1))
                    for start, end in (
                        span.split("-") for span in (
                            header.removeprefix("bytes=")
                                  .split(",")
                        )
                    )
                ]
                fault          = served.faults.pop(0) if served.faults else None
                self.answered += 1
                served.validators.append(self.headers.get("If-Match"))
                statuses = {"missing": 404, "throttled": 429, "unavailable": 503}
                if fault in statuses:
                    self.send_error(statuses[fault])
                    return

                (first, last), *rest = spans
                body, kind           = (
                    (
                        b"".join(
                            b"\r\n--parts\r\nContent-Range: %d-%d/*\r\n\r\n" % span
                            + data[span[0] : span[1] + 1]
                            for span in (
                                [(first, spans[-1][1])]
                                if fault == "merged"
                                else reversed(spans[fault == "dropped" :])
                            )
                        ) + b"\r\n--parts--\r\n",
                        "multipart/byteranges; boundary=parts"
                    )
                    if rest
                    else (
                        data if fault == "whole" else data[first : last + 1],
                        "application/octet-stream"
                    )
                )

                if fault == "short":
                    body = body[:-1]
                if fault == "shifted":
                    first += 1
                    last  += 1
                self.send_response(200 if fault == "whole" else 206)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Content-Type", kind)
                self.tagged()
                if not rest:
                    stated = served.totals or fault == "wrong-total"
                    total  = len(data) + (fault == "wrong-total") if stated else "*"
                    self.send_header("Content-Range", f"bytes {first}-{last}/{total}")
                if fault == "cut" or self.answered == served.kept_alive:
                    self.close_connection = True
                    self.send_header("Connection", "close")
                self.end_headers()
                if fault == "cut":
                    self.wfile.write(body[: len(body) // 2])
                    return

                if fault == "stalled":
                    self.wfile.write(body[:1])
                    self.wfile.flush()
                    try:
                        self.connection.recv(1)
                    except TimeoutError as error:
                        raise AssertionError(
                            "The client held a stalled connection open past "
                            f"{self.timeout} s"
                        ) from error
                    self.close_connection = True
                    return

                if fault is None:
                    served.requests.append(header)
                    served.sent.extend((start, end - start + 1) for start, end in spans)
                width = served.fragment or len(body)
                for first in range(0, len(body), width):
                    self.wfile.write(body[first:first + width])

            def do_HEAD(self):
                """
                Answers with the size of the file, or with its redirect.
                """
                if self.moved():
                    return

                self.send_response(200)
                self.tagged()
                self.send_header("Content-Length", str(served.path.stat().st_size))
                self.end_headers()

            def handle(self):
                """
                Answers each request over the connection until either end
                closes it, ending with nothing printed where the client
                resets the connection or closes it while the server writes.
                """
                with suppress(ConnectionError):
                    super().handle()

            def log_message(self, *_: object):
                """
                Writes nothing, leaving the output of a case to the case.
                """

            def moved(self) -> bool:
                """
                Redirects a request for `/moved/<name>` to `/files/<name>`.

                Returns:
                    Whether the request was redirected.
                """
                if not self.path.startswith("/moved/"):
                    return False

                self.send_response(302)
                self.send_header(
                    "Location",
                    self.path if served.loop else self.path.replace(
                        "/moved/",
                        "/files/"
                    )
                )
                self.send_header("Content-Length", "0")
                self.end_headers()
                return True

            def setup(self):
                """
                Counts the connection the server accepted, and the requests
                answered over it from none, before the handler reads from
                it.
                """
                self.answered  = 0
                served.opened += 1
                super().setup()

            def tagged(self):
                """
                Sends the `ETag` header, where the file is served with one.
                """
                if served.etag is not None:
                    self.send_header("ETag", served.etag)

        with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
            server.daemon_threads = False
            thread                = Thread(target=server.serve_forever)
            thread.start()
            try:
                yield f"http://127.0.0.1:{server.server_port}/moved/{self.path.name}"
            finally:
                server.shutdown()
                thread.join()
