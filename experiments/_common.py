"""Shared helpers for experiment scripts: paths, output folders, run logs."""
from __future__ import annotations

import json
import os
import platform
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

# scikit-learn >= 1.10 announces that LogisticRegression's C becomes alpha = 1/C in 1.14.
# Results are unchanged; requirements.txt pins scikit-learn < 1.14 until the code is migrated.
warnings.filterwarnings('ignore', category=FutureWarning, module='sklearn')

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
DATA_DIR = ROOT / 'data'
# Override with MDQ_RESULTS_DIR, e.g. when the repository sits in a deep folder on Windows
# and result paths would exceed the 260-character limit.
RESULTS_DIR = Path(os.environ.get('MDQ_RESULTS_DIR', ROOT / 'results'))


def output_dir(name: str) -> Path:
    d = RESULTS_DIR / name
    for sub in ['', 'predictions', 'logs']:
        (d / sub).mkdir(parents=True, exist_ok=True)
    return d


class RunLog:
    """Collects configuration, versions and timing; written as logs/run_log.json."""

    def __init__(self, out: Path, config: dict):
        import numpy, scipy, sklearn, torch
        try:
            import pennylane
            pl = pennylane.__version__
        except ImportError:
            pl = None
        self.out, self.t0 = out, time.time()
        self.log = {'started_utc': datetime.now(timezone.utc).isoformat(), 'config': config,
                    'python': platform.python_version(), 'platform': platform.platform(),
                    'versions': {'numpy': numpy.__version__, 'scipy': scipy.__version__,
                                 'sklearn': sklearn.__version__, 'torch': torch.__version__,
                                 'pennylane': pl}}
        (out / 'config.json').write_text(json.dumps(config, indent=2))

    def __setitem__(self, k, v):
        self.log[k] = v

    def save(self):
        self.log['finished_utc'] = datetime.now(timezone.utc).isoformat()
        self.log['wall_seconds'] = round(time.time() - self.t0, 1)
        (self.out / 'logs' / 'run_log.json').write_text(json.dumps(self.log, indent=2, default=str))
