"""Task entry-point adapter. Training requires an explicit --execute flag."""
import argparse
from pathlib import Path
from src.pipeline import run
ROOT=Path(__file__).resolve().parents[1]
def main(default):
 p=argparse.ArgumentParser();p.add_argument('--config',default=str(ROOT/'configs'/default));p.add_argument('--data-root',default='data');p.add_argument('--output-root',default='runs');p.add_argument('--device');p.add_argument('--execute',action='store_true');a=p.parse_args()
 run(a.config,a.data_root,a.output_root,a.device,a.execute)
