"""HPC launcher: run bloomwatch/experiment.py with Kaggle-style header settings from a JSON file.

  python3 hpc_run.py settings.json      # {"STAGE": ..., "DETERMINISTIC": true, ..., "C5_JOBS_FILE": "jobs.json"}

Same mechanism as the Kaggle kernels (header globals before the script), so the configs and run names are identical.
"""
import hashlib
import json
import sys
from pathlib import Path

settings = json.loads(Path(sys.argv[1]).read_text())
jobs_file = settings.pop('C5_JOBS_FILE', None)
if jobs_file:
    settings['C5_JOBS'] = json.loads(Path(jobs_file).read_text())
script = Path(__file__).resolve().parents[2] / 'bloomwatch' / 'experiment.py'
source = script.read_text()
settings['SCRIPT_SHA256'] = hashlib.sha256(source.encode()).hexdigest()
exec(compile(source, str(script), 'exec'), {'__name__': '__main__', '__file__': str(script), **settings})
