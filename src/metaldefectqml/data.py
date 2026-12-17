"""Load the frozen MetalDefectSSL split and cached features, with integrity checks.

The split-hash and filename checks replicate those in MetalDefectSSL notebooks 13-15, so
results here can be paired image by image with the MetalDefectSSL results.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SEED = 42
CLASS_NAMES = ['crazing', 'inclusion', 'patches', 'pitted_surface', 'rolled-in_scale', 'scratches']
CLASS_TO_ID = {n: i for i, n in enumerate(CLASS_NAMES)}
PARTITIONS = ['train', 'official_val', 'test']
EXPECTED_SIZES = {'train': 1151, 'test': 288, 'official_val': 360}
SPLIT_SHA256 = '31aa935d6ccb2609aba2ae053d07432a2902287a35e46e3cc4eeb9276a8dca2e'
REPRESENTATIONS = ['bspline10', 'edge7', 'eamsc51', 'simclr512', 'fusion563', 'edge7_simclr519',
                   'simclr512_bspline10']


def record_name(r) -> str:
    if isinstance(r, str):
        return Path(r).name
    for k in ['filename', 'file', 'path', 'image', 'name']:
        if isinstance(r.get(k), str):
            return Path(r[k]).name
    raise ValueError(f'Unsupported manifest record: {r!r}')


def label_of(filename: str) -> int:
    for c, i in CLASS_TO_ID.items():
        if Path(filename).name.startswith(c + '_'):
            return i
    raise ValueError(f'Unknown class prefix: {filename}')


def split_digest(names: dict[str, list[str]]) -> str:
    """SHA-256 exactly as computed in MetalDefectSSL (partitions train/test/official_val)."""
    payload = {p: list(names[p]) for p in ['train', 'test', 'official_val']}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def load_split(path: str | Path, seed: int = SEED, expected_sha: str | None = SPLIT_SHA256):
    """Return ({partition: filenames}, {partition: labels}) and verify the frozen split."""
    manifest = json.loads(Path(path).read_text(encoding='utf-8'))
    data = manifest[str(seed)]
    names = {p: [record_name(r) for r in data[p]] for p in PARTITIONS}
    for p in PARTITIONS:
        if expected_sha is not None:
            assert len(names[p]) == EXPECTED_SIZES[p], (p, len(names[p]))
        assert len(set(names[p])) == len(names[p]), f'duplicate filenames in {p}'
    sets = {p: set(v) for p, v in names.items()}
    assert sets['train'].isdisjoint(sets['test'])
    assert sets['train'].isdisjoint(sets['official_val'])
    assert sets['test'].isdisjoint(sets['official_val'])
    if expected_sha is not None:
        digest = split_digest(names)
        assert digest == expected_sha, f'split hash {digest[:12]} is not the frozen split {expected_sha[:12]}'
    labels = {p: np.array([label_of(n) for n in names[p]], dtype=np.int64) for p in PARTITIONS}
    return names, labels


def _load_checked(path: Path, expected_names: list[str], keys: list[str]) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=True) as z:
        got = z['filenames'].astype(str)
        assert np.array_equal(got, np.array(expected_names, dtype=str)), f'filename order mismatch in {path.name}'
        out = {k: np.asarray(z[k], dtype=np.float32) for k in keys}
    for k, v in out.items():
        assert np.isfinite(v).all(), f'non-finite values in {path.name}:{k}'
        assert len(v) == len(expected_names), f'row count mismatch in {path.name}:{k}'
    return out


@dataclass
class FeatureSet:
    names: dict[str, list[str]]
    y: dict[str, np.ndarray]
    blocks: dict[str, dict[str, np.ndarray]]   # block -> partition -> array

    def representation(self, rep: str) -> dict[str, np.ndarray]:
        """Assemble a named representation; block order matches MetalDefectSSL Experiment 15."""
        b = self.blocks
        order = {
            'bspline10': ['B10'],
            'edge7': ['E7'],
            'eamsc51': ['B10', 'E7', 'M24', 'G10'],
            'simclr512': ['S512'],
            'fusion563': ['B10', 'E7', 'M24', 'G10', 'S512'],
            'edge7_simclr519': ['E7', 'S512'],
            'simclr512_bspline10': ['S512', 'B10'],   # the METALYX 2.0 pilot's "fused" (522-D)
        }[rep]
        return {p: np.hstack([b[k][p] for k in order]) for p in PARTITIONS}


def load_features(data_dir: str | Path, split_file: str = 'splits.json',
                  expected_sha: str | None = SPLIT_SHA256) -> FeatureSet:
    d = Path(data_dir)
    names, y = load_split(d / split_file, expected_sha=expected_sha)
    tag = (expected_sha or split_digest(names))[:12]
    blocks: dict[str, dict[str, np.ndarray]] = {k: {} for k in ['B10', 'E7', 'M24', 'G10', 'S512']}
    for p in PARTITIONS:
        bs = _load_checked(d / f'bspline_{p}_claheNone.npz', names[p], ['X'])
        em = _load_checked(d / f'eamsc_blocks_{p}.npz', names[p], ['E', 'M', 'G'])
        sc = _load_checked(d / f'simclr512_{p}_{tag}.npz', names[p], ['X'])
        blocks['B10'][p], blocks['S512'][p] = bs['X'], sc['X']
        blocks['E7'][p], blocks['M24'][p], blocks['G10'][p] = em['E'], em['M'], em['G']
    dims = {'B10': 10, 'E7': 7, 'M24': 24, 'G10': 10, 'S512': 512}
    for k, dim in dims.items():
        for p in PARTITIONS:
            assert blocks[k][p].shape[1] == dim, (k, p, blocks[k][p].shape)
    return FeatureSet(names=names, y=y, blocks=blocks)
