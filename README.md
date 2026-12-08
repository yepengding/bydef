# Bydef supplementary material

Research artifact for *Bydef: Calibrating Clipping to the Privacy Budget for Byzantine-Robust Decentralized Federated Learning*.

## Reproduce the paper

Run the following commands from this directory. The reference environment is Linux x86-64, Python 3.10.19, and Poetry 2.4.1. The lock accepts Python 3.10–3.12. Only 3.10.19 was tested for this release.

```sh
poetry env use python3.10
poetry check --lock
poetry sync --with dev --extras plots
poetry run python -m pip check
poetry run python -B tools/verify.py --environment
poetry run python -B analysis/reproduce.py --output ../bydef-paper
```

The last command reads the evidence, computes the paired comparisons, and writes the following files into the chosen output directory. The provenance record contains reference hashes from the manuscript. The statistics keep the original seed pairing, confidence intervals, multiplicity adjustments, and numerical treatment of diverged runs.

## Fresh experiments

Fresh private training uses Linux, a CUDA-capable GPU and driver compatible with the locked PyTorch build, and GNU `patch` on the executable path. The historical system used an NVIDIA RTX 5090, PyTorch 2.13.0 with CUDA 13.0, and torchvision 0.28.0.

```sh
poetry run python tools/prepare_data.py --data ../bydef-data
poetry run python training/run.py factor smoke --data ../bydef-data --out ../bydef-smoke-factor
poetry run python training/run.py comparison smoke --data ../bydef-data --out ../bydef-smoke-comparison
```

The download command verifies the source or loader-file SHA-256. Use `--datasets cifar10` for the two smoke tests. For offline preparation, place the CIFAR-10 Python archive, Fashion-MNIST IDX files, or pinned FEMNIST parquet under the selected data directory and add `--offline`.

```sh
poetry run python training/run.py factor list
poetry run python training/run.py comparison list
poetry run python training/run.py factor development --data ../bydef-data --out ../bydef-dev-factor
poetry run python training/run.py comparison development --data ../bydef-data --out ../bydef-dev-comparison
poetry run python training/run.py factor full --data ../bydef-data --out ../bydef-factor
poetry run python training/run.py comparison full --data ../bydef-data --out ../bydef-comparison
poetry run python analysis/analyze_runs.py --factor-raw ../bydef-factor/raw \
    --comparison-raw ../bydef-comparison/raw --output ../bydef-fresh-results
```


## Evidence and source layout

| Directory | Contents |
|---|---|
| `evidence/` | Compressed run records for 632 factor and 920 comparison evaluations, plus 12 factor and 36 comparison development runs. |
| `analysis/` | Outcome extraction, paired statistics, table generation, figure rendering, and manuscript checks. |
| `training/` | Frozen plans and selections, shared source, study-specific changes, and fresh-run drivers. The source manifest identifies both the original and packaged code. |
| `tools/` | Dataset preparation and release verification. |


## Release validation

A clean Linux installation passed the Poetry lock and dependency checks. Offline reproduction regenerated all five figures and the body of Table V byte-for-byte against the target manuscript, and verified 142 reported values and settings. All 1,552 evaluation configurations matched the archived configurations after resolving the data and output directories. All six train/test dataset identities matched the archived values. CIFAR-10 and Fashion-MNIST were tested from downloads. The FEMNIST host was unreachable during the download test, so its loader and preprocessing were tested with the verified local copy of the pinned parquet.

Fresh CUDA checks on an RTX 5090 completed one three-round CIFAR-10 smoke test and one 200-round CIFAR-10 saturating-collusion cell for each study. The full evaluation and development matrices were not retrained during release validation. The package accepts decimal GPU temperature readings from current drivers and records the effective standalone source digest in fresh manifests.

