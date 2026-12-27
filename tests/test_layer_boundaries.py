"""Public dependencies are one way, including imports inside functions."""
import ast
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1] / "src" / "neuroflight"


@pytest.mark.parametrize("layer,forbidden", [
    ("sim", {"envs", "training", "desktop", "sdk", "workbench"}),
    ("envs", {"training", "desktop", "workbench", "sdk"}),
    ("training", {"desktop", "workbench", "sdk"}),
    ("workbench", {"desktop"}),
    ("sdk", {"desktop", "workbench"}),
])
def test_import_boundaries(layer, forbidden):
    for path in (ROOT / layer).rglob("*.py"):
        for statement in ast.walk(ast.parse(path.read_text())):
            if isinstance(statement, ast.ImportFrom):
                module = statement.module or ""
                if statement.level:
                    prefix = ".".join(path.relative_to(ROOT.parent).parts[:-statement.level])
                    module = (prefix + "." + module).rstrip(".")
                modules = [module + "." + alias.name for alias in statement.names]
            elif isinstance(statement, ast.Import):
                modules = [a.name for a in statement.names]
            else:
                continue
            for module in modules:
                if module.startswith("neuroflight."):
                    assert module.split(".")[1] not in forbidden, (path, statement.lineno, module)


def test_direct_sdk_does_not_load_learners():
    subprocess.run([sys.executable, "-B", "-c", """
import sys
from neuroflight.sdk import make_env, YAW_PREVIEW
with make_env(goal_task_v2={'unified':{}}, reference_observation_version=YAW_PREVIEW) as env:
    assert env.reset(seed=42)[0].shape == (32,)
for module in ('torch', 'stable_baselines3', 'fastapi', 'neuroflight.training.manager'):
    assert module not in sys.modules, module
"""], check=True)
