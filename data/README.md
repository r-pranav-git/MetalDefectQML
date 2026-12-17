# Input data

Nothing in this folder is committed: `*.npz` and `*.json` files are git-ignored. Copy these files unchanged from the MetalDefectSSL project's Google Drive folder (`MyDrive/METALYX 2.0/`):

| File to place here | Source on Drive | Content |
|---|---|---|
| `splits.json` | `QNN_outputs/METALYX_QNN_corrected_20261120_094405/audit/splits.json` | Frozen seed-42 split (key `"42"`, partitions `train`, `test`, `official_val`) |
| `simclr512_train_31aa935d6ccb.npz`, `simclr512_test_31aa935d6ccb.npz`, `simclr512_official_val_31aa935d6ccb.npz` | `Experiment_12_Unified_Comparison/features/` | SimCLR embeddings (`X`, `filenames`, `labels`, `split_sha256`, `checkpoint_sha256`) |
| `eamsc_blocks_train.npz`, `eamsc_blocks_test.npz`, `eamsc_blocks_official_val.npz` | Experiment 11 output folder | EAMSC-BS edge / multiscale / geometry blocks (`E`, `M`, `G`, `filenames`) |
| `bspline_train_claheNone.npz`, `bspline_test_claheNone.npz`, `bspline_official_val_claheNone.npz` | Experiment 11 output folder | 10-D B-spline descriptor (`X`, `filenames`) |

Optional, for X-SDD (experiment 10): the X-SDD feature caches from MetalDefectSSL Experiment 15 Part B (`Experiment_15_Fusion_Controls/features/`).

`experiments/00_data_validation.py` checks the split hash (`31aa935d6ccb…`), the filename order in every cache and the feature dimensions, and refuses to continue if anything differs.
