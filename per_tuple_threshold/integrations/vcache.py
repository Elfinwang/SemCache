"""Load vCache's numerical estimator without optional serving dependencies.

The upstream package initializer imports vLLM. Extracting its numerical classes
from the source AST keeps calibration usable in CPU and macOS environments.
"""

from __future__ import annotations

import ast
import hashlib
import sys
import types
from pathlib import Path


def load_estimator():
    """Load upstream numerical classes without optional serving backends."""
    name = "vcache.vcache_policy.strategies.verified"
    if name in sys.modules:
        return sys.modules[name]
    path = (
        Path(__file__).resolve().parents[2]
        / "vcache/vcache_policy/strategies/verified.py"
    )
    source = path.read_text()
    tree = ast.parse(source, filename=str(path))
    allowed = {
        "logging",
        "os",
        "queue",
        "random",
        "threading",
        "time",
        "concurrent",
        "enum",
        "typing",
        "numpy",
        "statsmodels",
        "scipy",
        "sklearn",
        "typing_extensions",
    }
    nodes = [
        ast.ImportFrom(
            module="__future__", names=[ast.alias(name="annotations")], level=0
        )
    ]
    for node in tree.body:
        if isinstance(node, ast.Import) and all(
            a.name.split(".")[0] in allowed for a in node.names
        ):
            nodes.append(node)
        elif (
            isinstance(node, ast.ImportFrom)
            and (node.module or "").split(".")[0] in allowed
        ):
            nodes.append(node)
        elif isinstance(node, ast.ClassDef) and node.name in {"_Action", "_Algorithm"}:
            nodes.append(node)
    module = types.ModuleType(name)
    module.__file__ = str(path)
    exec(
        compile(
            ast.fix_missing_locations(ast.Module(body=nodes, type_ignores=[])),
            str(path),
            "exec",
        ),
        module.__dict__,
    )
    sys.modules[name] = module
    module.source_sha256 = hashlib.sha256(source.encode()).hexdigest()
    return module
