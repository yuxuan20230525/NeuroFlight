"""Collate dependency licenses from locked local sources without network access."""
from pathlib import Path
import os
import sys
import json
import tomllib

root = Path(__file__).resolve().parents[1]
output = Path(sys.argv[1])
output.mkdir(exist_ok=True)
registry = Path(os.getenv("CARGO_HOME", Path.home() / ".cargo")) / "registry/src"
packages = tomllib.loads((root / "desktop/Cargo.lock").read_text())["package"]
lines = []
for package in packages:
    if "source" not in package:
        continue
    name = package["name"] + "-" + package["version"]
    folder = next(registry.glob("*/" + name), None)
    if folder:
        metadata = tomllib.loads((folder / "Cargo.toml").read_text())["package"]
        lines.append(f"{name} {metadata.get('license','see license file')}")
        for file in folder.iterdir():
            if file.name.upper().startswith(("LICENSE", "COPYING", "NOTICE")) and file.is_file():
                (output / (name + "-" + file.name)).write_bytes(file.read_bytes())
for module in ("react", "react-dom", "three", "scheduler"):
    source = root / "frontend/node_modules" / module
    metadata = json.loads((source / "package.json").read_text())
    lines.append(module + " " + metadata["version"] + " " + metadata["license"])
    (output / (module + "-LICENSE")).write_bytes((source / "LICENSE").read_bytes())
(output / "dependencies.txt").write_text("\n".join(sorted(lines)) + "\n")
