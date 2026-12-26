"""
Holds `watch`, the command `thermur watch` runs, serving the built site
from the clone and opening its Lookout on flights the package flies through
its graph.
"""

from concurrent.futures import CancelledError
from contextlib         import suppress
from cyclopts           import Parameter
from functools          import partial
from http.server        import SimpleHTTPRequestHandler, ThreadingHTTPServer
from json               import dumps
from numpy              import around, asarray
from pathlib            import Path
from pydantic           import ValidationError
from threading          import Condition
from typing             import Annotated
from urllib.parse       import parse_qs, urlsplit
from webbrowser         import open as browse

from thermur.pipeline.graph    import Graph
from thermur.pipeline.settings import Settings


class Flights:
    """
    Runs one graph at a time. Only the most recent waiting request can start
    when the active flight finishes.
    """

    def __init__(self):
        """
        Starts with no flight active and no request numbered.
        """
        self.changed = Condition()
        self.active  = False
        self.latest  = 0

    def run(self, drones: int, graph: Graph) -> bytes:
        """
        Supersedes any waiting request before taking the next turn.
        """
        with self.changed:
            self.latest += 1
            ticket       = self.latest
            self.changed.notify_all()
            self.changed.wait_for(lambda: not self.active or ticket != self.latest)
            if ticket != self.latest:
                raise CancelledError
            self.active = True
        try:
            return flown(drones, graph)
        finally:
            with self.changed:
                self.active = False
                self.changed.notify_all()


class Watching(SimpleHTTPRequestHandler):
    """
    Serves the built site, and at `/flight?drones=N` the flight of `N`
    drones `flown` flies through the graph, the same with `fire=1` or
    without.
    """

    def __init__(
        self,
        *arguments : object,
        flights    : Flights,
        graph      : Graph,
        **keywords : object
    ):
        """
        Binds `flights` and `graph` before the base handler's constructor,
        which answers the request before it returns.
        """
        self.graph   = graph
        self.flights = flights
        super().__init__(*arguments, **keywords)

    def do_GET(self):
        """
        Answers `/flight` with the flight its `drones` names, the same with
        `fire=1` or without, or a 400 where `drones` names a size outside 20
        to 3,000 or a flock the plan refuses, and every other path with the
        site's file there.
        """
        address = urlsplit(self.path)
        if address.path != "/flight":
            super().do_GET()
            return
        sizes = parse_qs(address.query, keep_blank_values=True).get("drones", [])
        if len(sizes) != 1 or not (
            len(sizes[0]) <= 4 and sizes[0].isascii() and sizes[0].isdecimal()
            and 20 <= int(sizes[0]) <= 3000
        ):
            self.send_error(400, "`drones` must name one whole number from 20 to 3000")
            return
        with suppress(ConnectionError):
            try:
                body = self.flights.run(int(sizes[0]), self.graph)
            except CancelledError:
                self.send_error(409, "A newer flight was requested")
                return
            except ValidationError as error:
                self.send_error(400, error.errors()[0]["msg"])
                return
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    def translate_path(self, path: str) -> str:
        """
        Finds the file at `path`, reading a page's address without its
        `.html` as the site's clean addresses write it.
        """
        found = Path(super().translate_path(path))
        page  = found.with_name(f"{found.name}.html")
        return str(page if not found.exists() and page.is_file() else found)


def flown(drones: int, graph: Graph) -> bytes:
    """
    Flies one flight of `drones` drones from the plan's seed through
    `graph`, laid out as the Lookout replays it: the flock's size, the
    seconds between two frames, the launch spacing in meters, the roost's
    center in meters east and north, and each frame's positions and
    velocities in turn, flat and rounded to the centimeter.

    Args:
        drones: The flock's size.
        graph: The graph whose settings the flight starts from.

    Returns:
        The flight as JSON.
    """
    settings = graph.settings
    plan     = settings.plan.changed(drones=drones, seeds=1)
    frames   = graph.model_copy(
        update = {"settings": settings.model_copy(update={"plan": plan})}
    ).compute("frames")["frames"]
    return dumps(
        {
            "drones"    : drones,
            "frame_s"   : plan.frame_s,
            "roost_m"   : settings.roost.center_m,
            "spacing_m" : plan.spacing_m,
            **{
                name: around(asarray(frames[name][0], dtype=float), 2).ravel().tolist()
                for name in ("positions", "velocities")
            }
        }
    ).encode()


def watch(
    *,
    port     : int = 0,
    settings : Annotated[Settings | None, Parameter(name="*")] = None
):
    """
    Serves the site the clone built at `127.0.0.1`, opens its Lookout in
    the browser on flights the package flies through the graph, and serves
    until interrupted.

    Exits nonzero, serving nothing, where the clone holds no built site.

    Args:
        port: The port to serve on, any free one by default.
    """
    graph = Graph(settings=settings or Settings())
    built = graph.checkout.root / "docs/.vitepress/dist"
    if not built.is_dir():
        raise SystemExit(f"No built site at {built}: run `mise run site:press` first.")
    handler = partial(Watching, directory=str(built), flights=Flights(), graph=graph)
    with ThreadingHTTPServer(("127.0.0.1", port), handler) as server:
        site    = f"http://127.0.0.1:{server.server_port}"
        address = f"{site}/methods/lookout.html?flight=/flight"
        print(f"Watching at {address}")
        browse(address)
        server.serve_forever()
