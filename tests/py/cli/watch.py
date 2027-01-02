"""
Pins `thermur watch`, meaning the flight it flies for the Lookout and how it
lays it out, the files and the flight its server answers with, the page it
opens, and its exit where the clone holds no built site.
"""

from concurrent.futures import CancelledError, ThreadPoolExecutor
from json               import loads
from numpy              import arange
from pathlib            import Path
from pytest             import CaptureFixture, MonkeyPatch, fixture, mark, param, raises
from socket             import socketpair
from threading          import Event
from xarray             import Dataset

from thermur.cli                import app, watch
from thermur.controller.schemas import Radio
from thermur.pipeline.graph     import Graph
from thermur.pipeline.settings  import Settings
from thermur.repo.checkout      import Checkout


@fixture
def graph(monkeypatch: MonkeyPatch) -> list[Graph]:
    """
    Stands in for computing the graph, recording each graph asked for its
    frames and answering with two frames of three seeds, whose values count
    up from zero in single precision, as the graph's do, for the flock its
    settings size.

    Returns:
        Each graph computed, in order.
    """
    graphs: list[Graph] = []

    def compute(self: Graph, *steps: str) -> dict[str, Dataset]:
        """
        Records the graph and lays out the frames its plan sizes.
        """
        graphs.append(self)
        shape  = (3, 2, self.settings.plan.drones, 3)
        values = (arange(0, 36 * shape[2], 2).reshape(shape) / 1000).astype("float32")
        axes   = ("seed", "time", "drone", "axis")
        return {
            step: Dataset({"positions": (axes, values), "velocities": (axes, -values)})
            for step in steps
        }

    monkeypatch.setattr(Graph, "compute", compute)
    return graphs


@fixture
def clone(monkeypatch: MonkeyPatch, tmp_path: Path) -> Path:
    """
    Points the graph `thermur watch` builds at a clone in `tmp_path`.

    Returns:
        The clone's root.
    """
    monkeypatch.setattr(
        watch,
        "Graph",
        lambda settings: Graph(checkout=Checkout(root=tmp_path), settings=settings)
    )
    return tmp_path


def served(handler: type, request: bytes, **keywords: object) -> bytes:
    """
    Answers `request` through `handler` over a pair of joined sockets,
    without a server listening on any address.

    Returns:
        The bytes the handler wrote back, headers and body.
    """
    asking, answering = socketpair()
    received          = []
    with asking, ThreadPoolExecutor(1) as reader, answering:
        asking.sendall(request)
        asking.shutdown(1)
        # An answer past the socket's buffer blocks the handler until it is read.
        reader.submit(received.extend, iter(lambda: asking.recv(65536), b""))
        handler(answering, ("watch", 0), None, **keywords)
    return b"".join(received)


def test_a_browser_leaving_before_its_flight_raises_nothing(
    graph    : list[Graph],
    tmp_path : Path
):
    """
    Asserts that a flight whose browser has closed the connection is still
    flown, and that the answer failing to send raises nothing in the server.
    """
    asking, answering = socketpair()
    with answering:
        with asking:
            asking.sendall(b"GET /flight?drones=20 HTTP/1.0\r\n\r\n")
        watch.Watching(
            answering,
            ("watch", 0),
            None,
            directory = str(tmp_path),
            flights   = watch.Flights(),
            graph     = Graph(settings=Settings())
        )

    assert len(graph) == 1


def test_a_flight_is_flown_from_one_seed_and_laid_out_flat(graph: list[Graph]):
    """
    Asserts that the flight flies the size it is given from one seed under
    the graph's other settings, and lays out the first seed's frames flat,
    rounded to the centimeter, beside the size and the seconds between two
    frames.
    """
    start = Graph(settings=Settings(plan=Settings().plan.changed(spacing_m=30.0)))

    assert loads(watch.flown(8, start)) == {
        "drones"     : 8,
        "frame_s"    : start.settings.plan.frame_s,
        "roost_m"    : list(start.settings.roost.center_m),
        "spacing_m"  : start.settings.plan.spacing_m,
        "positions"  : [round(k / 500, 2) for k in range(48)],
        "velocities" : [-round(k / 500, 2) for k in range(48)]
    }
    assert [done.settings.plan for done in graph] == [
        start.settings.plan.changed(drones=8, seeds=1)
    ]


@mark.parametrize(
    ("neighbors", "superseded", "status"),
    [
        param(25, False, b"400", id="refused-by-the-plan"),
        param(7, True, b"409", id="superseded")
    ]
)
def test_the_server_answers_a_flight_it_cannot_fly_with_its_status(
    graph       : list[Graph],
    monkeypatch : MonkeyPatch,
    neighbors   : int,
    status      : bytes,
    superseded  : bool,
    tmp_path    : Path
):
    """
    Asserts that a size inside the server's limits is answered with a 400
    where the plan refuses the flock, and with a 409 where a newer request
    supersedes it, computing no graph either way.
    """
    flights = watch.Flights()

    def obsolete(drones: int, graph: Graph) -> bytes:
        """
        Cancels the flight as a newer request does.
        """
        raise CancelledError

    if superseded:
        monkeypatch.setattr(flights, "run", obsolete)
    settings = Settings(
        plan  = Settings().plan.changed(drones=50, neighbors=neighbors),
        radio = Radio(slots=32)
    )

    assert served(
        flights   = flights,
        handler   = watch.Watching,
        directory = str(tmp_path),
        request   = b"GET /flight?drones=20 HTTP/1.0\r\n\r\n",
        graph     = Graph(settings=settings)
    ).startswith(b"HTTP/1.0 " + status)
    assert not graph


def test_only_the_latest_waiting_flight_runs(monkeypatch: MonkeyPatch):
    """
    Asserts that of two sizes arriving while a flight runs, only the last
    starts once it ends, and the obsolete size never runs the graph.
    """
    flights = watch.Flights()
    graph   = Graph()
    started = Event()
    release = Event()
    calls   = []

    def held(drones: int, graph: Graph) -> bytes:
        """
        Keeps the first flight running until a later request supersedes
        its successor.
        """
        calls.append(drones)
        started.set()
        assert release.wait(10)
        return b"done"

    monkeypatch.setattr(watch, "flown", held)
    with ThreadPoolExecutor(3) as pool:
        first = pool.submit(flights.run, 20, graph)
        try:
            assert started.wait(5)
            second = pool.submit(flights.run, 30, graph)
            with flights.changed:
                assert flights.changed.wait_for(lambda: flights.latest == 2, timeout=5)
            last = pool.submit(flights.run, 3000, graph)
            with raises(CancelledError):
                second.result(timeout=5)
            assert not first.done()
            assert calls == [20]
        finally:
            release.set()
        assert first.result() == last.result() == b"done"
    assert calls == [20, 3000]


def test_the_server_answers_the_flight_a_file_and_a_clean_address(
    graph    : list[Graph],
    tmp_path : Path
):
    """
    Asserts that the server answers `/flight` with the flight of the size
    its `drones` names as JSON, that same flight where `fire=1` asks for the
    fire, a 400 where `drones` names no one whole number from 20 to 5,000,
    a file of the site with that file, and a page's address without its
    `.html` with that page.
    """
    (tmp_path / "methods").mkdir()
    (tmp_path / "methods/lookout.html").write_text("<p>Lookout</p>")
    keywords = {
        "directory" : str(tmp_path),
        "graph"     : Graph(settings=Settings()),
        "flights"   : watch.Flights()
    }

    def answer(path: str) -> tuple[bytes, bytes]:
        """
        Splits the server's answer to a request for `path`.
        """
        head, _, body = served(
            watch.Watching,
            f"GET {path} HTTP/1.0\r\n\r\n".encode(),
            **keywords
        ).partition(b"\r\n\r\n")
        return head, body

    flight = answer("/flight?drones=20")
    page   = answer("/methods/lookout.html")

    assert b"application/json" in flight[0]
    assert loads(flight[1])["drones"] == 20
    assert [graph_.settings.plan.drones for graph_ in graph] == [20]
    assert all(
        answer(f"/flight{query}")[0].startswith(b"HTTP/1.0 400")
        for query in (
            "", "?drones=", "?drones=0", "?drones=many", "?drones=-3",
            "?drones=3", "?drones=19", "?drones=5001", "?drones=20&drones=30",
            "?drones=" + "9" * 5000
        )
    )
    assert len(graph) == 1
    assert page[0].startswith(b"HTTP/1.0 200") and page[1] == b"<p>Lookout</p>"
    assert answer("/methods/lookout")[1] == page[1]
    assert answer("/flight?drones=20&fire=1")[1] == flight[1]
    assert graph[-1].settings == graph[0].settings


@mark.parametrize(
    ("drones", "status", "queued"),
    [
        param(19, b"400", [], id="below-the-limits"),
        param(20, b"200", [20], id="the-fewest"),
        param(5000, b"200", [5000], id="the-most"),
        param(5001, b"400", [], id="above-the-limits")
    ]
)
def test_the_server_queues_only_a_size_inside_its_limits(
    drones      : int,
    monkeypatch : MonkeyPatch,
    queued      : list[int],
    status      : bytes,
    tmp_path    : Path
):
    """
    Asserts that a size from 20 to 5,000 reaches the flight, and that one
    outside them is refused before any flight is queued.
    """
    sizes: list[int] = []

    def recorded(drones: int, graph: Graph) -> bytes:
        """
        Records the size in place of flying it.
        """
        sizes.append(drones)
        return b"{}"

    monkeypatch.setattr(watch, "flown", recorded)

    assert served(
        directory = str(tmp_path),
        flights   = watch.Flights(),
        graph     = Graph(),
        handler   = watch.Watching,
        request   = f"GET /flight?drones={drones} HTTP/1.0\r\n\r\n".encode()
    ).startswith(b"HTTP/1.0 " + status)
    assert sizes == queued


def test_watching_opens_the_lookout_on_the_served_flight(
    capsys      : CaptureFixture[str],
    clone       : Path,
    monkeypatch : MonkeyPatch
):
    """
    Asserts that `thermur watch` serves the clone's built site on the
    loopback address at the port it is given, under the settings its flags
    set, and opens the Lookout reading its flights from `/flight`.
    """
    (clone / "docs/.vitepress/dist").mkdir(parents=True)
    opened  : list[str] = []
    started : list[tuple[tuple[str, int], str, int]] = []

    class Server:
        """
        Stands in for the server, recording where it serves and what.
        """

        server_port = 8123

        def __enter__(self) -> "Server":
            return self

        def __exit__(self, *raised: object):
            pass

        def __init__(self, address: tuple[str, int], handler: object):
            started.append(
                (
                    address,
                    handler.keywords["directory"],
                    handler.keywords["graph"].settings.plan.drones
                )
            )

        def serve_forever(self):
            pass

    monkeypatch.setattr(watch, "ThreadingHTTPServer", Server)
    monkeypatch.setattr(watch, "browse", opened.append)
    app(
        ["watch", "--port", "8123", "--plan.drones", "40"],
        result_action = "return_value"
    )

    address = "http://127.0.0.1:8123/methods/lookout.html?flight=/flight"
    assert started == [(
        ("127.0.0.1", 8123),
        str(clone.resolve() / "docs/.vitepress/dist"),
        40
    )]
    assert opened == [address]
    assert capsys.readouterr().out == f"Watching at {address}\n"


@mark.usefixtures("clone")
def test_watching_with_no_built_site_exits_naming_the_build(monkeypatch: MonkeyPatch):
    """
    Asserts that `thermur watch` exits nonzero, serving nothing, where the
    clone holds no built site, naming the task that builds it.
    """
    monkeypatch.setattr(watch, "ThreadingHTTPServer", None)

    with raises(SystemExit, match="mise run site:press"):
        app(["watch"], result_action="return_value")
