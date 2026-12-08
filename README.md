# PSSAL-DA

**PSSAL-DA: Physiological-Structural Prior Guided Domain Adaptation for Goji Segmentation Using Sentinel-2 Multispectral Imagery**

## Overview

PSSAL-DA is an unsupervised domain adaptation (UDA) framework for semantic segmentation of goji cultivation areas in Sentinel-2 multispectral imagery. It addresses regional and spectral-configuration differences by combining physiological, spatial-structural, semantic, and boundary cues to improve vegetation discrimination, regional integrity, and boundary delineation.

- **MPARC — Multi-Prior-Aware Representation Construction** integrates vegetation physiological responses and spatial organization into task-relevant prior representations.
- **PBCR — Prototype-Boundary Collaborative Refinement** combines cross-domain class prototypes with local boundary constraints to improve semantic consistency within regions and discrimination at class boundaries.

The framework is evaluated on cross-regional and cross-spectral transfers, with additional experiments across phenological periods and acquisition years.

![PSSAL-DA framework](assets/pssal_da_framework.png)

## NGMSeg Dataset

The **Ningxia Goji Multispectral Semantic Segmentation Dataset (NGMSeg)** is a Sentinel-2-based dataset for cross-domain semantic segmentation of goji cultivation areas in Ningxia, China.

![NGMSeg study areas](assets/ngmseg_overview.png)

### Dataset Download

- **Download** [Baidu Netdisk](https://pan.baidu.com/s/1x67lhlGHCSnA6TgiaMuA5w?pwd=fw7c)
- **Access code** `fw7c`
- **Shared folder** `mydataset`

## Installation

Run the commands from the repository root on a Linux GPU machine. The legacy HRDA environment uses Python 3.8, CUDA 11.0 PyTorch wheels, and MMCV 1.x.

```bash
conda create -n pssal-da python=3.8.5 -y
conda activate pssal-da
python -m pip install -r requirements.txt -f https://download.pytorch.org/whl/torch_stable.html
python -m pip install mmcv-full==1.3.7 -f https://download.openmmlab.com/mmcv/dist/cu110/torch1.7.0/index.html
```

For a Python 3.8 environment using CUDA 11.7 PyTorch wheels, install the alternative dependencies with `python -m pip install -r requirements-4090.txt` in a separate environment. The two requirements files are alternatives.

## Data and pretrained backbones

Place the prepared patch data under `data/ngmseg/` or set `NGMSEG_ROOT` to its absolute root. Each area/date folder contains aligned TIFFs of the same basename under `img_dir` (IRRG), `rgb_dir` (RGB), `ann_dir`, `ndvi_dir`, `ndre_dir`, and `cire_dir`. Each modality has `train/`, `val/`, and `test/` subdirectories. Keep annotation IDs 1–5. The loader reduces them to 0–4 and uses 255 as the ignore label.

| Folder under the data root | Acquisition |
| --- | --- |
| `26/` | ZN_26, September 2025 |
| `30/` | HN_30, September 2025 |
| `26_newyear_patches/` | ZN_26, September 2026 |
| `30_newyear_patches/` | HN_30, September 2026 |
| `30_3yue_patches/` | HN_30, March 2026 |

Use the original area split definitions when preparing data. The converter's raw modality folders are `irrg/`, `rgb/`, `label/`, `ndvi/`, `ndre/`, and `cire/`. For example, with raw September 2025 ZN_26 tiles in `data/raw/26/`:

```bash
python tools/convert_datasets/goji.py --area 26 --dataset_path data/raw/26 \
  --out_dir data/ngmseg/26 --clip_size 256 --stride_size 128 \
  --include_extra_indices --keep_label_values
```

Target labels support category-balanced crop selection and validation for checkpoint selection. The target training loss uses pseudo-labels. The inherited conversion uses the same scene IDs for validation and test, so these splits do not provide independent scene-level evaluation.

Obtain `mit_b5.pth` from the upstream HRDA/SegFormer ImageNet weights and `resnet101-5d3b4d8f.pth` for the configured ResNet-101 comparisons. Place them in `pretrained/` or set `PSSAL_PRETRAINED_ROOT` to their directory. The three R101 no-VI controls use MMCV's `open-mmlab://resnet101_v1c` initializer. On an offline server, override `model.backbone.pretrained` with its local equivalent through `--options`.

## Train

The Goji configs run for 20,000 iterations. Training outputs default to `work_dirs/<direction>/<config-stem>/`. Pass `--work-dir` to choose another directory. The main ablations and temporal runs validate every 1,000 iterations, maintain `latest.pth` and four best-metric checkpoints, and retain fixed snapshots at 2K, 4K and 6K. Use an explicit `--resume-from` with a compatible training checkpoint to continue an interrupted run.

```bash
python tools/train.py configs/hrda/goji26IRRG2goji30RGB_hrda_3vi_proto_struct_edge.py
```

Each ablation launcher runs HRDA + 3VI, Physiology, Structural, MPARC, Prototype, Boundary, PBCR, and Full in order.

```bash
bash scripts/train_ablation_26rgb2_30rgb_20k.sh
bash scripts/train_ablation_26irrg2_30rgb_20k.sh
bash scripts/train_ablation_30irrg2_26irrg_20k.sh
```

`bash scripts/train_comparison_20k.sh` runs the comparison configs, including spectral-input, backbone, and external UDA controls. The within-domain supervised ablations are under `configs/hrda/pssal/` and use the same training entry point.

`bash scripts/train_temporal_20k.sh` runs HRDA + 3VI and Full for both T4 (HN_30 IRRG, September 2026 to ZN_26 IRRG, September 2026) and T5 (HN_30 IRRG, March 2026 to ZN_26 IRRG, September 2025).

## Test and replay

Evaluate the latest checkpoint from a run directory, or choose a checkpoint explicitly. Use `--show-dir` to export prediction visualizations.

```bash
run=work_dirs/goji26IRRG2goji30RGB/goji26IRRG2goji30RGB_hrda_3vi_proto_struct_edge
bash test.sh "$run"
python -m tools.test configs/hrda/goji26IRRG2goji30RGB_hrda_3vi_proto_struct_edge.py \
  "$run/latest.pth" --eval mIoU --show-dir "$run/predictions" --opacity 1
python -m tools.replay_doris_mechanisms \
  configs/hrda/goji26IRRG2goji30RGB_hrda_3vi_proto_struct_edge.py --checkpoint "$run/latest.pth"
```

The test entry point evaluates the split configured in `data.test`. Mechanism replay uses a compatible saved model state and the configured validation inputs. Use `--target-filenames` to select particular TIFFs in that split.

For prototype sensitivity, run `python -m tools.run_tau_proto_sensitivity --dry-run` to check the settings. Remove `--dry-run` to train the five independent 20K configurations and collect validation mIoU. The sweep writes validation metrics to a CSV file. For compute benchmarks, run `python tools/analysis/benchmark_external_methods.py --manifest benchmark_external_methods.json --dry-run`. Set the checkpoint environment variables listed in the manifest to benchmark trained checkpoints.

## Acknowledgements and license

PSSAL-DA builds on [HRDA](https://github.com/lhoyer/HRDA), [DAFormer](https://github.com/lhoyer/DAFormer), [DACS](https://github.com/vikolss/DACS), and [MMSegmentation](https://github.com/open-mmlab/mmsegmentation). The comparison code also uses implementations of the corresponding UDA methods.

The source code is released under the [Apache License 2.0](LICENSE). See [LICENSES.md](LICENSES.md) and [NOTICE](NOTICE) for third-party terms and attribution.
