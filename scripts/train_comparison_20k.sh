#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

printf "%s\n" "Training goji26RGB2goji30RGB_hrda"
python tools/train.py configs/hrda/goji26RGB2goji30RGB_hrda.py

printf "%s\n" "Training goji26RGB2goji30RGB_hrda_ndvi"
python tools/train.py configs/hrda/goji26RGB2goji30RGB_hrda_ndvi.py

printf "%s\n" "Training goji26RGB2goji30RGB_noDACS_resnet101"
python tools/train.py configs/hrda/noDACS_resnet/goji26RGB2goji30RGB_noDACS_resnet101.py

printf "%s\n" "Training goji26RGB2goji30RGB_baseline_resnet101"
python tools/train.py configs/hrda/baseline_resnet/goji26RGB2goji30RGB_baseline_resnet101.py

printf "%s\n" "Training goji26RGB2goji30RGB_ours_resnet101"
python tools/train.py configs/hrda/resnet_101/goji26RGB2goji30RGB_ours_resnet101.py

printf "%s\n" "Training goji26RGB2goji30RGB_daformer_3vi"
python tools/train.py configs/daformer/goji26RGB2goji30RGB_daformer_3vi.py

printf "%s\n" "Training goji26RGB2goji30RGB_mic_hrda"
python tools/train.py configs/mic/goji26RGB2goji30RGB_mic_hrda.py

printf "%s\n" "Training goji26RGB2goji30RGB_dacs_r101_3vi"
python tools/train.py configs/dacs/goji26RGB2goji30RGB_dacs_r101_3vi.py

printf "%s\n" "Training goji26RGB2goji30RGB_advent_r101_3vi"
python tools/train.py configs/advent/goji26RGB2goji30RGB_advent_r101_3vi.py

printf "%s\n" "Training goji26RGB2goji30RGB_sepico_distcl_r101_3vi"
python tools/train.py configs/sepico/goji26RGB2goji30RGB_sepico_distcl_r101_3vi.py

printf "%s\n" "Training goji26RGB2goji30RGB_proca_r101_3vi"
python tools/train.py configs/proca/goji26RGB2goji30RGB_proca_r101_3vi.py

printf "%s\n" "Training goji26RGB2goji30RGB_memoryadaptnet_r101_3vi"
python tools/train.py configs/memoryadaptnet/goji26RGB2goji30RGB_memoryadaptnet_r101_3vi.py

printf "%s\n" "Training goji26IRRG2goji30RGB_hrda"
python tools/train.py configs/hrda/goji26IRRG2goji30RGB_hrda.py

printf "%s\n" "Training goji26IRRG2goji30RGB_hrda_ndvi"
python tools/train.py configs/hrda/goji26IRRG2goji30RGB_hrda_ndvi.py

printf "%s\n" "Training goji26IRRG2goji30RGB_noDACS_resnet101"
python tools/train.py configs/hrda/noDACS_resnet/goji26IRRG2goji30RGB_noDACS_resnet101.py

printf "%s\n" "Training goji26IRRG2goji30RGB_baseline_resnet101"
python tools/train.py configs/hrda/baseline_resnet/goji26IRRG2goji30RGB_baseline_resnet101.py

printf "%s\n" "Training goji26IRRG2goji30RGB_ours_resnet101"
python tools/train.py configs/hrda/resnet_101/goji26IRRG2goji30RGB_ours_resnet101.py

printf "%s\n" "Training goji26IRRG2goji30RGB_daformer_3vi"
python tools/train.py configs/daformer/goji26IRRG2goji30RGB_daformer_3vi.py

printf "%s\n" "Training goji26IRRG2goji30RGB_mic_hrda"
python tools/train.py configs/mic/goji26IRRG2goji30RGB_mic_hrda.py

printf "%s\n" "Training goji26IRRG2goji30RGB_dacs_r101_3vi"
python tools/train.py configs/dacs/goji26IRRG2goji30RGB_dacs_r101_3vi.py

printf "%s\n" "Training goji26IRRG2goji30RGB_advent_r101_3vi"
python tools/train.py configs/advent/goji26IRRG2goji30RGB_advent_r101_3vi.py

printf "%s\n" "Training goji26IRRG2goji30RGB_sepico_distcl_r101_3vi"
python tools/train.py configs/sepico/goji26IRRG2goji30RGB_sepico_distcl_r101_3vi.py

printf "%s\n" "Training goji26IRRG2goji30RGB_proca_r101_3vi"
python tools/train.py configs/proca/goji26IRRG2goji30RGB_proca_r101_3vi.py

printf "%s\n" "Training goji26IRRG2goji30RGB_memoryadaptnet_r101_3vi"
python tools/train.py configs/memoryadaptnet/goji26IRRG2goji30RGB_memoryadaptnet_r101_3vi.py

printf "%s\n" "Training goji30IRRG2goji26IRRG_hrda"
python tools/train.py configs/hrda/goji30IRRG2goji26IRRG_hrda.py

printf "%s\n" "Training goji30IRRG2goji26IRRG_hrda_ndvi"
python tools/train.py configs/hrda/goji30IRRG2goji26IRRG_hrda_ndvi.py

printf "%s\n" "Training goji30IRRG2goji26IRRG_noDACS_resnet101"
python tools/train.py configs/hrda/noDACS_resnet/goji30IRRG2goji26IRRG_noDACS_resnet101.py

printf "%s\n" "Training goji30IRRG2goji26IRRG_baseline_resnet101"
python tools/train.py configs/hrda/baseline_resnet/goji30IRRG2goji26IRRG_baseline_resnet101.py

printf "%s\n" "Training goji30IRRG2goji26IRRG_ours_resnet101"
python tools/train.py configs/hrda/resnet_101/goji30IRRG2goji26IRRG_ours_resnet101.py

printf "%s\n" "Training goji30IRRG2goji26IRRG_daformer_3vi"
python tools/train.py configs/daformer/goji30IRRG2goji26IRRG_daformer_3vi.py

printf "%s\n" "Training goji30IRRG2goji26IRRG_mic_hrda"
python tools/train.py configs/mic/goji30IRRG2goji26IRRG_mic_hrda.py

printf "%s\n" "Training goji30IRRG2goji26IRRG_dacs_r101_3vi"
python tools/train.py configs/dacs/goji30IRRG2goji26IRRG_dacs_r101_3vi.py

printf "%s\n" "Training goji30IRRG2goji26IRRG_advent_r101_3vi"
python tools/train.py configs/advent/goji30IRRG2goji26IRRG_advent_r101_3vi.py

printf "%s\n" "Training goji30IRRG2goji26IRRG_sepico_distcl_r101_3vi"
python tools/train.py configs/sepico/goji30IRRG2goji26IRRG_sepico_distcl_r101_3vi.py

printf "%s\n" "Training goji30IRRG2goji26IRRG_proca_r101_3vi"
python tools/train.py configs/proca/goji30IRRG2goji26IRRG_proca_r101_3vi.py

printf "%s\n" "Training goji30IRRG2goji26IRRG_memoryadaptnet_r101_3vi"
python tools/train.py configs/memoryadaptnet/goji30IRRG2goji26IRRG_memoryadaptnet_r101_3vi.py

printf "%s\n" "Training goji26RGB2goji30RGB_daformer_mitb5_3vi"
python tools/train.py configs/daformer/goji26RGB2goji30RGB_daformer_mitb5_3vi.py

printf "%s\n" "Training goji26IRRG2goji30RGB_memoryadaptnet_mitb5_3vi"
python tools/train.py configs/memoryadaptnet/goji26IRRG2goji30RGB_memoryadaptnet_mitb5_3vi.py

printf "%s\n" "Training goji26RGB2goji30RGB_daformer_r101_no3vi"
python tools/train.py configs/daformer/goji26RGB2goji30RGB_daformer_r101_no3vi.py

printf "%s\n" "Training goji26IRRG2goji30RGB_memoryadaptnet_r101_no3vi"
python tools/train.py configs/memoryadaptnet/goji26IRRG2goji30RGB_memoryadaptnet_r101_no3vi.py

printf "%s\n" "Training goji30IRRG2goji26IRRG_hrda_r101_no3vi"
python tools/train.py configs/hrda/baseline_resnet/goji30IRRG2goji26IRRG_hrda_r101_no3vi.py
