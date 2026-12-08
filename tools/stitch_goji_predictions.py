"""Reassemble Goji RGB predictions into original-size scene TIFFs."""
import argparse
import ast
from collections import defaultdict
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from convert_goji_labels_to_rgb import (
    DATASETS, GOJI_PALETTE, TIFF_SUFFIXES, original_label_files, rgb_filename,
    save_rgb_tiff)


TILE_PATTERN = re.compile(r'(\d+)_(\d+)_(\d+)_(\d+)_(\d+)')
TEST_SCENES = {'26': {3, 7}, '30': {3, 9}}
NO_TILE = np.iinfo(np.int32).max


def config_field(node, name):
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        if node.func.id == 'dict':
            return next(kw.value for kw in node.keywords if kw.arg == name)
    if isinstance(node, ast.Dict):
        return next(value for key, value in zip(node.keys, node.values)
                    if isinstance(key, ast.Constant) and key.value == name)
    raise ValueError(f'Cannot read {name} from the saved configuration')


def resolve_label_dir(run_dir):
    """Read data.test.data_root from the expanded config without running it."""
    config = run_dir / f'doris_{run_dir.name}.py'
    try:
        tree = ast.parse(config.read_text(encoding='utf-8-sig'), filename=str(config))
        data = next(node.value for node in tree.body if isinstance(node, ast.Assign)
                    and any(isinstance(key, ast.Name) and key.id == 'data'
                            for key in node.targets))
        target = Path(ast.literal_eval(config_field(config_field(data, 'test'),
                                                     'data_root')))
    except (OSError, SyntaxError, ValueError, StopIteration, TypeError) as error:
        raise ValueError(f'Cannot infer the label directory from {config}; '
                         'pass --label-dir with the original label directory') from error
    dataset = target.name[:-len('_patches')] if target.name.endswith('_patches') else target.name
    if dataset not in DATASETS:
        raise ValueError(f'Unknown target dataset in {config}: {target}; pass --label-dir')
    return target.parent / dataset / 'label'


def collect_tiles(pred_dir):
    scenes = defaultdict(dict)
    for path in sorted(pred_dir.iterdir()):
        if not path.is_file() or path.suffix.lower() not in TIFF_SUFFIXES | {'.png'}:
            continue
        match = TILE_PATTERN.fullmatch(path.stem)
        if match is None:
            raise ValueError(f'Expected scene_x1_y1_x2_y2 tile name: {path}')
        scene, *bounds = map(int, match.groups())
        bounds = tuple(bounds)
        if bounds in scenes[scene]:
            raise ValueError(f'Duplicate tile coordinates: {path}')
        scenes[scene][bounds] = path
    if not scenes:
        raise ValueError(f'No prediction tiles found in {pred_dir}')
    return scenes


def match_references(label_dir, scenes):
    region = label_dir.parent.name.split('_', 1)[0]
    expected = TEST_SCENES.get(region)
    if expected is not None and set(scenes) != expected:
        raise ValueError(f'{label_dir} expects test scenes {sorted(expected)}, '
                         f'found {sorted(scenes)} in the predictions')
    references = {}
    for label in original_label_files(label_dir):
        parts = label.stem.split('_')
        # Match the same scene ID field used by convert_datasets/goji.py.
        if len(parts) < 4 or not parts[3].isdigit():
            continue
        scene = int(parts[3])
        if scene not in scenes:
            continue
        if scene in references:
            raise ValueError(f'Multiple original labels for scene {scene}: {label_dir}')
        references[scene] = label
    if scenes.keys() - references.keys():
        raise ValueError(f'Missing original labels for scenes '
                         f'{sorted(scenes.keys() - references.keys())}: {label_dir}')
    return references


def pack_rgb(rgb):
    rgb = rgb.astype(np.uint32)
    return (rgb[..., 0] << 16) | (rgb[..., 1] << 8) | rgb[..., 2]


ALLOWED_COLORS = pack_rgb(np.vstack(([0, 0, 0], GOJI_PALETTE)))


def stitch(tiles, size):
    width, height = size
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    best = np.full((height, width), NO_TILE, dtype=np.int32)
    for (x1, y1, x2, y2), path in sorted(tiles.items()):
        if not (0 <= x1 < min(x2, width) and 0 <= y1 < min(y2, height)):
            raise ValueError(f'Tile coordinates outside original label: {path} ({size})')
        # The cutter's filename records the requested endpoint even when an
        # original dimension is shorter than a 256-pixel window.
        if (x2 > width and x1 != 0) or (y2 > height and y1 != 0):
            raise ValueError(f'Tile overruns the original label dimensions: {path} ({size})')
        x2, y2 = min(x2, width), min(y2, height)
        w, h = x2 - x1, y2 - y1
        with Image.open(path) as tile:
            if tile.size != (w, h) or tile.mode not in ('RGB', 'P'):
                raise ValueError(f'Expected a {w}x{h} pure-color prediction tile: {path}; '
                                 f'found {tile.size}, mode {tile.mode}')
            rgb = np.asarray(tile.convert('RGB'))
        if not np.isin(pack_rgb(rgb), ALLOWED_COLORS).all():
            raise ValueError(f'Tile contains colors outside the Goji palette: {path}. '
                             'Use the pure masks in preds/target_prediction, not overlays.')

        # Squared distance in doubled pixel coordinates. Iterating in sorted
        # coordinate order makes equal-distance ties deterministic.
        dx = 2 * np.arange(w, dtype=np.int32) - (w - 1)
        dy = 2 * np.arange(h, dtype=np.int32) - (h - 1)
        distance = dy[:, None] ** 2 + dx[None, :] ** 2
        region = best[y1:y2, x1:x2]
        closer = distance < region
        canvas[y1:y2, x1:x2][closer] = rgb[closer]
        region[closer] = distance[closer]
    uncovered = np.count_nonzero(best == NO_TILE)
    if uncovered:
        raise ValueError(f'{uncovered} pixels are uncovered in the {width}x{height} '
                         'scene; check for missing tiles or the wrong label directory')
    return canvas


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('preds_dir', type=Path,
                        help='Path passed to --show-dir, or its target_prediction folder')
    parser.add_argument('--label-dir', type=Path,
                        help='Original label directory; defaults to the saved run config')
    parser.add_argument('--overwrite', action='store_true',
                        help='Replace existing stitched RGB TIFFs')
    args = parser.parse_args()
    preds = args.preds_dir.resolve()
    if not preds.is_dir():
        raise FileNotFoundError(f'Predictions directory not found: {preds}')
    if preds.name == 'target_prediction':
        preds, tiles_dir = preds.parent, preds
    else:
        tiles_dir = preds / 'target_prediction'
        if not tiles_dir.is_dir():
            tiles_dir = preds
    run = preds.parent
    label_dir = args.label_dir.resolve() if args.label_dir else resolve_label_dir(run)
    scenes = collect_tiles(tiles_dir)
    references = match_references(label_dir, scenes)
    output_dir = run / f'{preds.name}_stitched'
    outputs = {scene: output_dir / rgb_filename(label)
               for scene, label in references.items()}
    if not args.overwrite:
        for output in outputs.values():
            if output.exists():
                raise FileExistsError(f'{output} already exists; pass --overwrite to replace it')

    output_dir.mkdir(exist_ok=True)
    print(f'Predictions: {tiles_dir}\nReference labels: {label_dir}')
    with TemporaryDirectory(dir=output_dir) as staging:
        staging = Path(staging)
        for scene, output in sorted(outputs.items()):
            with Image.open(references[scene]) as reference:
                rgb = stitch(scenes[scene], reference.size)
                save_rgb_tiff(rgb, staging / output.name, reference)
                print(f'Scene {scene}: {reference.width}x{reference.height}, '
                      f'{len(scenes[scene])} tiles')
        for output in outputs.values():
            (staging / output.name).replace(output)
            print(output)


if __name__ == '__main__':
    main()
