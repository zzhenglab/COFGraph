"""Run the published shell examples in one fresh workspace."""

import re
import shlex
from pathlib import Path

from cofgraph.cli import main

ROOT = Path(__file__).resolve().parents[1]


def test_documented_commands(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for name in ("README.md", "docs/cli.md", "docs/tutorial.md"):
        text = (ROOT / name).read_text(encoding="utf-8")
        for block in re.findall(r"```sh\n(.*?)```", text, flags=re.DOTALL):
            for line in block.splitlines():
                if not line.startswith("cofgraph ") or "lab.csv" in line:
                    continue
                command = [
                    str(ROOT / arg) if arg.startswith("examples/") else arg
                    for arg in shlex.split(line)[1:]
                ]
                assert main(command) == 0, line
    assert (tmp_path / "outputs" / "units.csv").is_file()
