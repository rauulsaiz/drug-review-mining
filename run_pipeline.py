"""Run the notebooks in order and save each one with its outputs.

    python run_pipeline.py                # 01, 02, 04 and 06: about 5 minutes on a laptop
    python run_pipeline.py 04 06          # only some notebooks, in pipeline order
    python run_pipeline.py --all          # also 03 (about 15 minutes), 05 and 07 (need the embeddings, see README.md)

03, 05 and 07 are not in the default run. A rerun of 03 gives the same k but moves 0.5-2 % of the reviews to another
cluster in Depression and Pain (numerical differences between machines), and 05 is built on the committed clusters.
"""
import argparse
import sys
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parent
NOTEBOOKS = {path.name[:2]: path for path in sorted((ROOT / 'notebooks').glob('0*.ipynb'))}
DEFAULT = ['01', '02', '04', '06']
RAW_FILES = ['drugsComTrain_raw.tsv', 'drugsComTest_raw.tsv']


def run_notebook(path):
    notebook = nbformat.read(path, as_version=4)
    client = NotebookClient(notebook, timeout=7200, kernel_name='python3', resources={'metadata': {'path': str(path.parent)}})
    try:
        client.execute()
    finally:
        nbformat.write(notebook, path)   # saved with its outputs, also when a cell fails


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('notebooks', nargs='*', help=f'numbers to run, from {list(NOTEBOOKS)} (default: {DEFAULT})')
    parser.add_argument('--all', action='store_true', help='run every notebook')
    args = parser.parse_args()

    chosen = set(NOTEBOOKS) if args.all else set(args.notebooks or DEFAULT)
    if chosen - set(NOTEBOOKS):
        parser.error(f'unknown notebooks {sorted(chosen - set(NOTEBOOKS))}; choose from {list(NOTEBOOKS)}')
    if '01' in chosen and not all((ROOT / 'data' / 'raw' / name).exists() for name in RAW_FILES):
        sys.exit(f'Put {" and ".join(RAW_FILES)} in data/raw/ (download link in README.md)')

    for number in sorted(chosen):
        path = NOTEBOOKS[number]
        print(f'{path.name}: running ...', flush=True)
        started = time.perf_counter()
        run_notebook(path)
        print(f'{path.name}: done in {time.perf_counter() - started:.0f} s', flush=True)


if __name__ == '__main__':
    main()
