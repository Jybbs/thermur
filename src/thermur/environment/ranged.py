"""
Holds the reader `thermur cut sample` opens a netCDF classic file through
over HTTP, meaning `Remote`, the file's address and the requests reading it,
`Header` and `Layout`, its header and the place of each variable in it, and
`RangedArray` and `RangedBackend`, through which xarray reads only the bytes
each selection covers.

The header follows the netCDF classic and 64-bit offset formats, per
https://docs.unidata.ucar.edu/nug/current/file_format_specifications.html,
and the backend follows xarray's guide to adding one, per
https://docs.xarray.dev/en/stable/internals/how-to-add-new-backend.html.
"""

from collections.abc    import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses        import dataclass
from email              import message_from_bytes
from email.message      import Message
from email.policy       import HTTP
from http.client        import HTTPConnection, HTTPException, HTTPSConnection
from importlib.metadata import version
from io                 import BufferedReader, RawIOBase
from math               import prod
from numpy              import (
    arange, array, diff, dtype, empty, flatnonzero, frombuffer, ndarray, split, unique
)
from pydantic        import BaseModel, InstanceOf, PrivateAttr
from queue           import Empty, SimpleQueue
from re              import fullmatch
from struct          import calcsize, unpack
from threading       import Lock
from time            import sleep
from typing          import Any, BinaryIO, Self
from urllib.parse    import urljoin, urlsplit
from xarray          import Dataset, Variable, decode_cf
from xarray.backends import BackendArray, BackendEntrypoint
from xarray.core     import indexing

from thermur.environment.schemas import Count, Positive


class Remote(BaseModel, extra="forbid", frozen=True, use_attribute_docstrings=True):
    """
    A file served over HTTP, read in byte ranges packed into pieces, which a
    pool of threads requests over connections kept open between requests.
    """

    url: str
    """
    The address the file is read from, once every redirect is followed.
    """

    _closed : bool = PrivateAttr(default=False)
    _idle   : SimpleQueue[HTTPConnection] = PrivateAttr(default_factory=SimpleQueue)
    _lock   : Lock = PrivateAttr(default_factory=Lock)
    _pool   : ThreadPoolExecutor | None = PrivateAttr(default=None)

    attempts: Count = 3
    """
    The most times one request is sent before its failure is raised.
    """

    connections: Count = 16
    """
    The most requests sent at once, each over a connection of its own.
    """

    etag: str = ""
    """
    The strong entity tag every range must match, or empty where the server
    sends none and the caller checks what it reads against a digest of its
    own.
    """

    piece_bytes: Count = 4 * 2**20
    """
    The most bytes one request covers.
    """

    range_chars: Count = 8000
    """
    The longest `Range` header one request carries, in characters, under the
    8190 bytes Apache's `LimitRequestFieldSize` allows a header by default.
    """

    size: int = 0
    """
    The byte length of the pinned file.
    """

    timeout_s: Positive = 30.0
    """
    The longest a request waits on the connection or on one read, in seconds.
    """

    @property
    def header(self) -> Header:
        """
        Reads the file's header through a buffered reader over the ranges it
        covers, which fetches it in one request where it fits the buffer.
        """
        with BufferedReader(RemoteFile(remote=self)) as stream:
            return Header.from_file(stream)

    @property
    def headers(self) -> dict[str, str]:
        """
        Names the client in every request as the package at its installed
        version, such as `thermur/0.1.0`.
        """
        return {"User-Agent": f"thermur/{version('thermur')}"}

    @property
    def idle(self) -> SimpleQueue[HTTPConnection]:
        """
        Holds connections ready for another request.
        """
        return self._idle

    @property
    def pool(self) -> ThreadPoolExecutor:
        """
        Shares one pool across all variables, including concurrent first
        reads.
        """
        with self._lock:
            if self._closed:
                raise ValueError("The remote file is closed")
            if self._pool is None:
                self._pool = ThreadPoolExecutor(self.connections)
            return self._pool

    @property
    def tags(self) -> list[str]:
        """
        Lists the `ETag` headers an answer for the pinned file carries, none
        where the server sends no tag.
        """
        return [self.etag] if self.etag else []

    def close(self):
        """
        Stops the workers, if started, and closes the idle connections.
        """
        with self._lock:
            if self._closed:
                return
            self._closed = True
        if self._pool is not None:
            self._pool.shutdown()
        while True:
            try:
                self.idle.get_nowait().close()
            except Empty:
                return

    def confirmed(self, data: bytes) -> bytes:
        """
        Passes `data` on once it has arrived, first asking for the length of
        a file served with no tag again.

        Raises:
            ValueError: Where that length is no longer `size`.
        """
        if not self.etag:
            status, headers, _ = self.request()
            if status != 200 or content_length(headers) != self.size:
                raise ValueError(f"'{self.url}' no longer serves {self.size} bytes")
        return data

    def fetch(self, pieces: list[tuple[int, int]]) -> bytes:
        """
        Reads each requested piece in order, including pieces coalesced into
        one part. A part must cover the entire piece.
        """
        if self._closed or not self.size:
            raise ValueError("No open revision for the range request")
        ranges = ",".join(
            f"{offset}-{offset + length - 1}" for offset, length in pieces
        )
        _, headers, body = self.request(ranges)
        if any(
            coding.lower() != "identity"
            for coding in headers.get_all("Content-Encoding", [])
        ):
            raise ValueError("The server compressed the requested range")
        if headers.get_all("ETag", []) != self.tags:
            raise ValueError("Missing or changed ETag for the requested revision")
        if headers.get_content_type() == "multipart/byteranges":
            message = message_from_bytes(
                f"Content-Type: {headers['Content-Type']}\r\n\r\n".encode() + body,
                policy = HTTP
            )
            if message.defects or "Content-Range" in headers:
                raise ValueError("Invalid multipart range response")
            parts = [self.part(
                part.get_payload(decode=True),
                part,
                multipart = True
            ) for part in message.iter_parts()]
            # A nested part must not hide a longer overlap farther on.
            left, held = 0, b""
            for start, data in sorted(parts):
                shared = held[start - left:start - left + len(data)]
                if not data.startswith(shared):
                    raise ValueError("Conflicting bytes in overlapping ranges")
                if len(shared) < len(data):
                    left, held = start, data
        else:
            parts = [self.part(body, headers)]

        found = []
        for offset, length in pieces:
            for start, data in parts:
                if start <= offset and offset + length <= start + len(data):
                    found.append(data[offset - start:offset - start + length])
                    break
            else:
                raise ValueError(
                    f"'{self.url}' sent no part holding the range from byte {offset}"
                )
        return b"".join(found)

    @classmethod
    def from_url(cls, url: str, *, pinned: bool = False) -> Self:
        """
        Follows at most five redirects with HEAD and pins the final address
        and size, beside the strong validator where the server sends one,
        before any worker can request a range.

        Args:
            url: The address the file is served at.
            pinned: Whether the caller checks what it reads against a digest
                    of its own, which a file served with no `ETag` takes.

        Raises:
            ValueError: Where the file is served with a weak tag or several,
                        or with none while `pinned` is false.
        """
        for _ in range(6):
            status, headers, _ = cls(url=url).request()
            if status == 200:
                tags = headers.get_all("ETag", [])
                if tags and (
                    len(tags) != 1 or not fullmatch(r'"[!#-~\x80-\xff]*"', tags[0])
                ):
                    raise ValueError("Ranged reads accept only one strong ETag")
                if not tags and not pinned:
                    raise ValueError(
                        f"'{url}' sends no entity tag and no digest pins what is read "
                        "from it, so a replacement would go unnoticed. To pin it, cut "
                        "from a whole copy matching its publisher's checksum and "
                        "record the digest that cut prints as `Sample.window_digest`"
                    )
                return cls(etag="".join(tags), url=url, size=content_length(headers))
            if not headers.get("Location"):
                raise ValueError("Missing redirect location")
            url = urljoin(url, headers["Location"])
        raise HTTPException("Too many redirects")

    def packed(self, ranges: Iterable[tuple[int, int]]) -> list[list[tuple[int, int]]]:
        """
        Cuts `ranges`, each an offset and a length, into pieces of at most
        `piece_bytes`, and packs the pieces in order into requests holding
        at most `piece_bytes` between them and a `Range` header of at most
        `range_chars`.

        Returns:
            The pieces of each request, each an offset and a length.
        """
        requests: list[list[tuple[int, int]]] = []
        for offset, length in (
            (offset + start, min(self.piece_bytes, length - start))
            for offset, length in ranges
            for start in range(0, length, self.piece_bytes)
        ):
            chars = len(f"{offset}-{offset + length - 1},")
            if (
                not requests
                or size + length > self.piece_bytes
                or used + chars  > self.range_chars
            ):
                requests.append([])
                size = used = 0
            requests[-1].append((offset, length))
            size += length
            used += chars

        return requests

    def part(
        self,
        data      : bytes,
        headers   : Message,
        *,
        multipart : bool = False
    ) -> tuple[int, bytes]:
        """
        Checks the inclusive endpoints, total and any part-specific tag.
        Apache can omit the unit and give an unknown total in multipart
        responses, and a server sending no tag can leave the total of
        a single range unknown too. The pinned size still bounds every
        endpoint.
        """
        spans = headers.get_all("Content-Range", [])
        if len(spans) != 1 or not isinstance(data, bytes):
            raise ValueError(f"Invalid Content-Range {spans!r}")
        unit  = "(?i:bytes )?" if multipart else "(?i:bytes )"
        match = fullmatch(unit + r"([0-9]+)-([0-9]+)/([0-9]+|[*])", spans[0])
        if not match or self.etag and not multipart and match[3] == "*":
            raise ValueError(f"Invalid Content-Range {spans!r}")
        start, end = int(match[1]), int(match[2])
        if (
            not start <= end < self.size
            or match[3] != "*" and int(match[3]) != self.size
            or end - start + 1 != len(data)
        ):
            raise ValueError(
                f"Content-Range {spans[0]} disagrees with {len(data)} bytes "
                f"or file size {self.size}"
            )
        if headers.get_all("ETag", []) not in ([], self.tags):
            raise ValueError("The range belongs to another revision")
        return start, data

    def read(self, ranges: Iterable[tuple[int, int]]) -> bytes:
        """
        Reads `ranges`, each an offset and a length, as the requests
        `packed` makes of them, sent through `pool`, and with no tag, asks
        for the file's length again once every range has arrived.

        Returns:
            The bytes of each range, in the order `ranges` gives them.
        """
        return self.confirmed(
            b"".join(self.pool.map(self.fetch, self.packed(ranges)))
        )

    def request(self, ranges: str | None = None) -> tuple[int, Message, bytes]:
        """
        Requests the header or the ranges from this address. Retry
        connection failures, short transfers and transient statuses with
        bounded backoff.
        """
        address = urlsplit(self.url)
        if address.scheme not in ("http", "https") or not address.netloc:
            raise ValueError(f"Invalid HTTP address {self.url!r}")

        headers = self.headers
        if ranges is not None:
            headers["Range"] = f"bytes={ranges}"
            if self.etag:
                headers["If-Match"] = self.etag
        try:
            connection = self.idle.get_nowait()
        except Empty:
            connection = (
                HTTPSConnection if address.scheme == "https" else HTTPConnection
            )(
                address.netloc,
                timeout = self.timeout_s
            )

        for attempt in range(self.attempts):
            try:
                connection.request(
                    "HEAD" if ranges is None else "GET",
                    address._replace(fragment="", netloc="", scheme="").geturl() or "/",
                    headers = headers
                )
                with connection.getresponse() as response:
                    status = response.status
                    if status == 206 and ranges is not None:
                        body = response.read()
                        if not body:
                            raise HTTPException("Empty range response")
                        with self._lock:
                            if self._closed:
                                connection.close()
                            else:
                                self.idle.put(connection)
                        return status, response.headers, body

                    connection.close()
                    if ranges is None and status in (200, 301, 302, 303, 307, 308):
                        return status, response.headers, b""
                    if status == 200:
                        raise ValueError(
                            f"'{self.url}' answered a range request with "
                            "status 200 rather than 206"
                        )
                    error = HTTPException(
                        f"'{self.url}' answered with status {status} {response.reason}"
                    )
            except (HTTPException, OSError) as failure:
                connection.close()
                error = failure
            else:
                if status not in (408, 425, 429, 500, 502, 503, 504):
                    raise error
            if attempt + 1 == self.attempts:
                raise error
            sleep(min(0.1 * 2**attempt, 2.0))


class Layout(BaseModel, extra="forbid", frozen=True, use_attribute_docstrings=True):
    """
    One variable of a netCDF classic file as its header places it, its
    values written in row-major order, one record after another where it
    runs along the record dimension.
    """

    attributes: dict[str, Any]
    """
    The variable's attributes, each in the form netCDF4-python reads it.
    """

    begin: int
    """
    The offset of the variable's first value, in bytes from the start of the
    file.
    """

    dimensions: tuple[str, ...]
    """
    The names of the variable's dimensions, in order.
    """

    dtype: InstanceOf[dtype]
    """
    The big-endian type of each value as the file stores it.
    """

    record: bool
    """
    Whether the variable runs along the record dimension, its first.
    """

    shape: tuple[int, ...]
    """
    The size of each dimension, the record dimension's being the count of
    records written.
    """

    stride: int
    """
    The bytes from the start of one record of the variable to the start of
    the next, zero where it holds no record.
    """

    @property
    def native(self) -> dtype:
        """
        Reads the type of each value in the byte order of the machine.
        """
        return self.dtype.newbyteorder("=")

    def values(
        self,
        key  : tuple[int | slice, ...],
        *,
        read : Callable[[list[tuple[int, int]]], bytes]
    ) -> ndarray:
        """
        Reads the values `key` selects, one integer or slice for each
        dimension, through `read`, which takes one range for each run of
        adjacent values selected in each record, as an offset and a length,
        and returns their bytes one after another.

        Returns:
            The values selected, in the byte order of the machine.
        """
        records, inner = (key[0], key[1:]) if self.record else (None, key)
        block          = self.shape[self.record :]
        picked         = arange(prod(block)).reshape(block)[inner]
        starts         = arange(self.shape[0])[records] if self.record else array(0)
        if not (picked.size and starts.size):
            return empty(starts.shape + picked.shape, self.native)

        (kept, inverse), size = unique(picked, return_inverse=True), self.dtype.itemsize
        runs = split(kept, flatnonzero(diff(kept) != 1) + 1)
        data = read(
            [
                (self.begin + start * self.stride + int(run[0]) * size, run.size * size)
                for start in starts.ravel().tolist()
                for run in runs
            ]
        )
        expected = starts.size * kept.size * size
        if len(data) != expected:
            raise ValueError(f"Expected {expected} array bytes, received {len(data)}")
        return frombuffer(data, self.dtype).reshape(
            starts.size,
            kept.size
        )[:, inverse].reshape(
            starts.shape + picked.shape
        ).astype(self.native)


class Header(BaseModel, extra="forbid", frozen=True, use_attribute_docstrings=True):
    """
    The header of a netCDF classic or 64-bit offset file, holding its global
    attributes, its dimensions, and the layout of each variable.
    """

    attributes: dict[str, Any]
    """
    The file's global attributes, each in the form netCDF4-python reads it.
    """

    dimensions: dict[str, int]
    """
    The size of each dimension by its name, the record dimension's being the
    count of records written.
    """

    variables: dict[str, Layout]
    """
    The layout of each variable by its name, in the order the file lists
    them.
    """

    @classmethod
    def from_file(cls, file: BinaryIO) -> Self:
        """
        Parses the header at the start of `file`, the record dimension being
        the one the header gives a size of zero.

        Each record holds every record variable's values for that record,
        each padded to four bytes unless only one variable runs along the
        record dimension.

        Raises:
            ValueError: Where `file` opens on neither the classic nor the
                        64-bit offset format's magic number, naming what it
                        opens on.
        """
        magic, count = unpack(">4sI", file.read(8))
        if magic not in (b"CDF\x01", b"CDF\x02"):
            raise ValueError(
                f"The file opens on {magic!r} rather than the magic number of the "
                "netCDF classic or 64-bit offset format"
            )

        offset = ">Q" if magic == b"CDF\x02" else ">I"
        sizes  = listed(file, lambda: (string(file), integer(file)))
        header = cls(
            attributes = dict(listed(file, lambda: attribute(file))),
            dimensions = {key: size or count for key, size in sizes},
            variables  = {
                key: Layout(
                    attributes = attrs,
                    begin      = begin,
                    dimensions = tuple(dimension for dimension, _ in dimensions),
                    dtype      = kind,
                    record     = bool(dimensions) and not dimensions[0][1],
                    shape      = tuple(size or count for _, size in dimensions),
                    stride     = 0
                )
                for key, dimensions, attrs, kind, _, begin in listed(
                    file = file,
                    item = lambda: (
                        string(file),
                        [sizes[integer(file)] for _ in range(integer(file))],
                        dict(listed(file, lambda: attribute(file))),
                        typed(integer(file)),
                        integer(file),
                        unpack(offset, file.read(calcsize(offset)))[0]
                    )
                )
            }
        )
        records = [
            prod(layout.shape[1:]) * layout.dtype.itemsize
            for layout in header.variables.values()
            if layout.record
        ]
        stride = (
            records[0]
            if len(records) == 1
            else sum(-(-size // 4) * 4 for size in records)
        )
        return header.model_copy(
            update = {
                "variables": {
                    key: layout.model_copy(update={"stride": stride * layout.record})
                    for key, layout in header.variables.items()
                }
            }
        )


@dataclass(frozen=True)
class RangedArray(BackendArray):
    """
    One variable of a `Remote` file as xarray reads it lazily, each
    selection read as `Layout.values` reads it.
    """

    layout: Layout
    """
    The variable's place in the file.
    """

    remote: Remote
    """
    The file the variable is read from.
    """

    def __getitem__(self, key: indexing.ExplicitIndexer) -> ndarray:
        """
        Reads the values `key` selects, reading the integers and slices of
        an outer or vectorized key from the file and applying the rest in
        memory, through `explicit_indexing_adapter`.
        """
        return indexing.explicit_indexing_adapter(
            key,
            self.shape,
            indexing.IndexingSupport.BASIC,
            lambda basic: self.layout.values(basic, read=self.remote.read)
        )

    @property
    def dtype(self) -> dtype:
        """
        Reads the type of each value in the byte order of the machine.
        """
        return self.layout.native

    @property
    def shape(self) -> tuple[int, ...]:
        """
        Reads the size of each dimension.
        """
        return self.layout.shape


class RangedBackend(BackendEntrypoint):
    """
    The xarray backend opening a netCDF classic file served over HTTP,
    passed to `open_dataset` as its `engine`, which decodes the file as it
    decodes one the `netcdf4` engine opens.
    """

    description = "Opens a netCDF classic file over HTTP, reading byte ranges"

    def open_dataset(
        self,
        filename_or_obj : str,
        *,
        drop_variables  : str | Iterable[str] | None = None,
        pinned          : bool = False
    ) -> Dataset:
        """
        Opens the file at the address `filename_or_obj` names, reading
        its header and leaving every value unread until a caller reads it,
        taking `pinned` as `Remote.from_url` does.
        """
        remote = Remote.from_url(filename_or_obj, pinned=pinned)
        try:
            header  = remote.header
            dataset = decode_cf(
                Dataset(
                    {
                        key: Variable(
                            layout.dimensions,
                            indexing.LazilyIndexedArray(
                                RangedArray(layout=layout, remote=remote)
                            ),
                            layout.attributes
                        )
                        for key, layout in header.variables.items()
                    },
                    attrs = header.attributes
                ),
                drop_variables = drop_variables
            )
            dataset.set_close(remote.close)
            return dataset
        except BaseException:
            remote.close()
            raise


@dataclass
class RemoteFile(RawIOBase):
    """
    A `Remote` file read from its start as a stream, each read requesting
    the range it fills.
    """

    remote: Remote
    """
    The file read.
    """

    position: int = 0
    """
    The offset the next read starts at.
    """

    def readable(self) -> bool:
        """
        Reports that the stream reads.
        """
        return True

    def readinto(self, buffer: memoryview) -> int:
        """
        Fills `buffer` from `position`, or as much of it as the file holds.

        Returns:
            The count of bytes read.
        """
        length = min(len(buffer), self.remote.size - self.position)
        if length <= 0:
            return 0
        data                = self.remote.fetch([(self.position, length)])
        buffer[: len(data)] = data
        self.position      += len(data)
        return len(data)


def attribute(file: BinaryIO) -> tuple[str, Any]:
    """
    Reads one attribute from `file`, its text as a string with every null
    byte dropped and its numbers as an array in the byte order of the
    machine, or as a scalar where it holds one, as netCDF4-python reads it.
    """
    key, kind, count = string(file), typed(integer(file)), integer(file)
    raw = file.read(-(-count * kind.itemsize // 4) * 4)[: count * kind.itemsize]
    if kind.char == "S":
        return key, raw.decode(errors="replace").replace("\x00", "")

    values = frombuffer(raw, kind).astype(kind.newbyteorder("="))
    return key, values[0] if count == 1 else values


def content_length(headers: Message) -> int:
    """
    Reads the one decimal `Content-Length` of `headers`, raising
    `ValueError` where there is none.
    """
    sizes = headers.get_all("Content-Length", [])
    if len(sizes) != 1 or not sizes[0].isdecimal():
        raise ValueError("Missing or invalid Content-Length")
    return int(sizes[0])


def integer(file: BinaryIO) -> int:
    """
    Reads one unsigned 32-bit big-endian integer from `file`.
    """
    return unpack(">I", file.read(4))[0]


def listed[T](file: BinaryIO, item: Callable[[], T]) -> list[T]:
    """
    Reads one list of the header from `file`, its tag and its count followed
    by each item `item` reads, the count being zero for an absent list.
    """
    integer(file)
    return [item() for _ in range(integer(file))]


def string(file: BinaryIO) -> str:
    """
    Reads one name from `file`, its length followed by its UTF-8 bytes
    padded to four.
    """
    length = integer(file)
    return file.read(-(-length // 4) * 4)[:length].decode()


def typed(code: int) -> dtype:
    """
    Reads the big-endian type the netCDF type `code` names, from `NC_BYTE`
    at 1 through `NC_DOUBLE` at 6.
    """
    return dtype((">i1", "S1", ">i2", ">i4", ">f4", ">f8")[code - 1])
