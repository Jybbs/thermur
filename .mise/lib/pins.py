"""
Checks the tools mise resolves against every exact pin in the project.
"""

from json       import loads
from pathlib    import Path
from subprocess import PIPE, run
from tomllib    import load


def project_pins() -> dict[str, str]:
    """
    Rejects missing, extra, or changed versions before auditing the tools or
    checking their release dates. A disabled tool disappears from both the
    project listing and the audit.
    """
    with Path(".mise/config.toml").open("rb") as manifest:
        pins = {
            name: pin if isinstance(pin, str) else pin["version"]
            for name, pin in load(manifest)["tools"].items()
        }
    listing = run(["mise", "ls", "--project", "--json"], stdout=PIPE, text=True)
    if listing.returncode:
        raise SystemExit(listing.returncode)
    resolved = {
        name: [tool["version"] for tool in versions]
        for name, versions in loads(listing.stdout).items()
    }
    expected = {name: [version] for name, version in pins.items()}
    if not pins or resolved != expected:
        raise SystemExit(
            f"mise ls disagrees with .mise/config.toml: expected {expected}, "
            f"resolved {resolved}"
        )
    return pins


if __name__ == "__main__":
    for name, version in project_pins().items():
        print(f"{name}@{version}")
