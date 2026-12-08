#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

printf "%s\n" "Training goji30IRRG2goji26IRRG_hrda_3vi"
python tools/train.py configs/hrda/goji30IRRG2goji26IRRG_hrda_3vi.py

printf "%s\n" "Training goji30IRRG2goji26IRRG_hrda_3vi_phy_gate"
python tools/train.py configs/hrda/goji30IRRG2goji26IRRG_hrda_3vi_phy_gate.py

printf "%s\n" "Training goji30IRRG2goji26IRRG_hrda_3vi_struct_gate"
python tools/train.py configs/hrda/goji30IRRG2goji26IRRG_hrda_3vi_struct_gate.py

printf "%s\n" "Training goji30IRRG2goji26IRRG_hrda_3vi_phy_struct_gate"
python tools/train.py configs/hrda/goji30IRRG2goji26IRRG_hrda_3vi_phy_struct_gate.py

printf "%s\n" "Training goji30IRRG2goji26IRRG_hrda_3vi_ps_proto"
python tools/train.py configs/hrda/goji30IRRG2goji26IRRG_hrda_3vi_ps_proto.py

printf "%s\n" "Training goji30IRRG2goji26IRRG_hrda_3vi_struct_edge"
python tools/train.py configs/hrda/goji30IRRG2goji26IRRG_hrda_3vi_struct_edge.py

printf "%s\n" "Training goji30IRRG2goji26IRRG_hrda_3vi_pbcr"
python tools/train.py configs/hrda/goji30IRRG2goji26IRRG_hrda_3vi_pbcr.py

printf "%s\n" "Training goji30IRRG2goji26IRRG_hrda_3vi_proto_struct_edge"
python tools/train.py configs/hrda/goji30IRRG2goji26IRRG_hrda_3vi_proto_struct_edge.py
