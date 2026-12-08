"""Convert the original Goji class-ID TIFFs to RGB TIFFs."""
import argparse
import os
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, TiffImagePlugin


DATASET_ROOT = Path(os.environ.get('NGMSEG_ROOT', 'data/ngmseg'))
DATASETS = ('26', '30', '26_newyear', '30_newyear', '30_3yue')
PROJECT_ROOT = Path(__file__).resolve().parents[1]
_palette = runpy.run_path(str(PROJECT_ROOT / 'mmseg/datasets/goji_meta.py'))
GOJI_PALETTE = np.asarray(_palette['GOJI_PALETTE'], dtype=np.uint8)
RAW_PALETTE = np.asarray(_palette['GOJI_RAW_ID_TO_COLOR'], dtype=np.uint8)
TIFF_SUFFIXES = {'.tif', '.tiff'}
GEOTIFF_TAGS = (33550, 33922, 34264, 34735, 34736, 34737)


def original_label_files(label_dir):
    if not label_dir.is_dir():
        raise FileNotFoundError(f'Label directory not found: {label_dir}')
    labels = sorted(path for path in label_dir.iterdir()
                    if path.is_file() and path.suffix.lower() in TIFF_SUFFIXES
                    and not path.stem.lower().endswith('_rgb'))
    if not labels:
        raise ValueError(f'No original TIFF labels found in {label_dir}')
    return labels


def rgb_filename(path):
    return f'{path.stem}_RGB.tif'


def save_rgb_tiff(rgb, path, reference):
    """Preserve the original GeoTIFF registration tags when present."""
    tags = TiffImagePlugin.ImageFileDirectory_v2()
    for tag in GEOTIFF_TAGS:
        if tag in reference.tag_v2:
            tags.tagtype[tag] = reference.tag_v2.tagtype[tag]
            tags[tag] = reference.tag_v2[tag]
    Image.fromarray(rgb).save(path, format='TIFF',
                              compression='tiff_deflate', tiffinfo=tags)


def colorize_raw_label(reference, path):
    labels = np.asarray(reference)
    if labels.ndim == 3 and labels.shape[2] in (3, 4):
        first = labels[:, :, 0]
        if not (np.array_equal(first, labels[:, :, 1]) and
                np.array_equal(first, labels[:, :, 2])):
            raise ValueError(f'Expected a grayscale class-ID TIFF: {path}')
        labels = first
    if labels.ndim != 2 or labels.dtype.kind not in 'iub':
        raise ValueError(f'Expected an integer class-ID raster: {path}')
    invalid = (labels < 0) | ((labels >= len(RAW_PALETTE)) & (labels != 255))
    if invalid.any():
        raise ValueError(f'Unexpected class IDs {np.unique(labels[invalid])}: {path}')
    # Raw labels use 1..5 for classes; 0 and 255 are black.
    palette = np.zeros((256, 3), dtype=np.uint8)
    palette[:len(RAW_PALETTE)] = RAW_PALETTE
    return palette[labels.astype(np.uint8, copy=False)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset-root', type=Path, default=DATASET_ROOT,
                        help='Root containing the five Goji dataset folders')
    parser.add_argument('--overwrite', action='store_true',
                        help='Replace existing *_RGB.tif copies')
    args = parser.parse_args()
    labels = [path for dataset in DATASETS
              for path in original_label_files(args.dataset_root / dataset / 'label')]
    outputs = [path.with_name(rgb_filename(path)) for path in labels]
    if len(set(outputs)) != len(outputs):
        raise ValueError('Two original label files map to the same RGB output')
    for label, output in zip(labels, outputs):
        if output.exists() and not args.overwrite:
            print(f'Skip existing: {output}')
            continue
        with TemporaryDirectory(dir=output.parent) as staging:
            temporary = Path(staging) / output.name
            with Image.open(label) as reference:
                save_rgb_tiff(colorize_raw_label(reference, label),
                              temporary, reference)
            temporary.replace(output)
        print(output)


if __name__ == '__main__':
    main()
