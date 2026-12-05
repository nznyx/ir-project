import argparse
from pathlib import Path
import subprocess
from zipfile import ZipFile

import numpy as np
import pandas as pd


COMPETITION = 'search-project-vk-ir-hse-fall-2026'


def download(data_dir):
    files = ['objects.csv', 'vkmarco-docs.tsv', 'vkmarco-doctrain-qrels.tsv',
             'vkmarco-doctrain-queries.tsv', 'vkmarco-doceval-queries.tsv']
    if all((data_dir / name).is_file() for name in files):
        return
    data_dir.mkdir(parents=True, exist_ok=True)
    archive = data_dir / f'{COMPETITION}.zip'
    if not archive.exists():
        subprocess.run(['kaggle', 'competitions', 'download', '-c', COMPETITION,
                        '-p', str(data_dir)], check=True)
    with ZipFile(archive) as z:
        z.extractall(data_dir, members=files)


def split_queries(data_dir, seed):
    qids = pd.read_csv(data_dir / 'vkmarco-doctrain-qrels.tsv', sep=r'\s+',
                       header=None, usecols=[0])[0].unique()
    shuffled = np.random.default_rng(seed).permutation(sorted(qids))
    valid = shuffled[int(0.8 * len(shuffled)):]
    pd.Series(sorted(valid), name='QueryId').to_csv(data_dir / 'validation.csv', index=False)
    print(f'train: {len(qids) - len(valid)}, validation: {len(valid)}, seed: {seed}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('data_dir', type=Path)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    download(args.data_dir)
    split_queries(args.data_dir, args.seed)


if __name__ == '__main__':
    main()
