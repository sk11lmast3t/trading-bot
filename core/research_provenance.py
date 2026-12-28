"""Identity metadata for new local research artifacts."""
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
import platform
import sys

import numpy as np
import pandas as pd


def research_identity(splits, params, costs, source_paths, *, seed, window, source_root="."):
    """Hash the immutable data actually validated and the relevant source files."""
    data = {}
    for symbol, split in sorted(splits.items()):
        if split.snapshot is None:
            raise ValueError("research provenance requires an immutable snapshot")
        data[symbol] = sha256(split.snapshot).hexdigest()
    sources = {str(p): sha256((Path(source_root) / p).read_bytes()).hexdigest()
               for p in sorted(map(str, source_paths))}
    return {"data_sha256": data, "source_sha256": sources,
            "parameters": asdict(params), "costs": asdict(costs),
            "seed": seed, "window": [str(x) for x in window],
            "versions": {"python": platform.python_version(),
                         "python_implementation": platform.python_implementation(),
                         "platform": platform.platform(), "machine": platform.machine(),
                         "numpy": np.__version__, "pandas": pd.__version__},
            "environment": {"executable_basename": Path(sys.executable).name}}
