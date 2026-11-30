"""Write Kaggle kernel folders for the Check-in 5 stages (private, account irasharma).

Each folder = checkin5_experiment.py with header lines prepended (the stage and every decision taken by the
earlier stages: BAND_SET, C5_ENCODER, C5_PATCH/CROPS/BATCH, C5_EPOCHS, seeds, deadline) + kernel-metadata.json.

  uv run python scripts/kaggle/make_kernels.py bandinfo
  uv run python scripts/kaggle/make_kernels.py smoke
  uv run python scripts/kaggle/make_kernels.py encsel --set BAND_SET=no_B4B5 C5_EPOCHS=20 DEADLINE_MIN=100

Push:  uv run kaggle kernels push -p kernels/<name> [--accelerator NvidiaTeslaT4] -t <seconds>
"""
import argparse
import ast
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE = (HERE.parents[1] / 'bloomwatch' / 'experiment.py').read_text()
OWNER = 'irasharma'
DATASETS = ['irasharma/bloom-fivelakesimages-atm-clean-data', 'irasharma/bloomwatch-checkin5-manifests']
KERNELS = {
    'bandinfo': dict(STAGE='BANDINFO', RUN_TAG='main'),
    'smoke': dict(STAGE='C5SMOKE', RUN_TAG='main', DETERMINISTIC=True, DEADLINE_MIN=60),
    'encsel': dict(STAGE='ENCSEL', RUN_TAG='main', DETERMINISTIC=True),
    'crop': dict(STAGE='CROP', RUN_TAG='main', DETERMINISTIC=True),
    'loss': dict(STAGE='LOSS', RUN_TAG='main', DETERMINISTIC=True),
    'sparse_ta': dict(STAGE='SPARSE_TA', RUN_TAG='main', DETERMINISTIC=True),
    'sparse_resume': dict(STAGE='C5RESUME', RUN_TAG='main', DETERMINISTIC=True, C5_RESUME_OF='SPARSE_TA'),
    'confirm': dict(STAGE='C5RESUME', RUN_TAG='main', DETERMINISTIC=True, C5_RESUME_OF='CONFIRM'),
    'seeds': dict(STAGE='C5RESUME', RUN_TAG='main', DETERMINISTIC=True, C5_RESUME_OF='SEEDS'),
    # Nov 26: half of the last dense L1 + H2/H3 shard (with its own L1 Baselines, so it pairs on T4 only)
    'l1b': dict(STAGE='C5RESUME', RUN_TAG='main', DETERMINISTIC=True, C5_RESUME_OF='LOSS'),
}
GPU = {name: name != 'bandinfo' for name in KERNELS}


def write_kernel(name, overrides):
    settings = dict(BAND_SET='no_B4B5', **KERNELS[name])
    settings.update(overrides)
    settings['SCRIPT_SHA256'] = hashlib.sha256(SOURCE.encode()).hexdigest()
    out = HERE / 'kernels' / name
    out.mkdir(parents=True, exist_ok=True)
    slug = 'bloomwatch-c5-' + name.replace('_', '-')
    code = f'bloomwatch_c5_{name}.py'
    header = ''.join(f'{key} = {value!r}\n' for key, value in settings.items())
    (out / code).write_text(header + SOURCE)
    (out / 'kernel-metadata.json').write_text(json.dumps({
        'id': f'{OWNER}/{slug}', 'title': slug, 'code_file': code, 'language': 'python', 'kernel_type': 'script',
        'is_private': True, 'enable_gpu': GPU[name], 'enable_internet': True, 'dataset_sources': DATASETS,
        'competition_sources': [], 'kernel_sources': []}, indent=2) + '\n')
    print(f'{out.relative_to(HERE)} -> {OWNER}/{slug}: '
          + ', '.join(f'{k}={v}' if k != 'C5_JOBS' else f'C5_JOBS=<{len(v)} jobs>' for k, v in settings.items()
                      if k != 'SCRIPT_SHA256'))
    return out


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('name', choices=sorted(KERNELS))
    parser.add_argument('--set', nargs='*', default=[], help='KEY=python-literal overrides, e.g. C5_EPOCHS=20')
    parser.add_argument('--jobs-file', help='JSON [[split, lake, cfg], ...] written into the header as C5_JOBS')
    args = parser.parse_args()
    overrides = {}
    for item in args.set:
        key, value = item.split('=', 1)
        try:
            overrides[key] = ast.literal_eval(value)
        except (ValueError, SyntaxError):
            overrides[key] = value
    if args.jobs_file:
        overrides['C5_JOBS'] = json.loads(Path(args.jobs_file).read_text())
    write_kernel(args.name, overrides)
