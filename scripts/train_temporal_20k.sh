#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

printf "%s\n" "Training goji30IRRG2goji26IRRG_hrda_3vi_202609_to_202609"
python tools/train.py configs/hrda/goji30IRRG2goji26IRRG_hrda_3vi_202609_to_202609.py

printf "%s\n" "Training goji30IRRG2goji26IRRG_hrda_3vi_proto_struct_edge_202609_to_202609"
python tools/train.py configs/hrda/goji30IRRG2goji26IRRG_hrda_3vi_proto_struct_edge_202609_to_202609.py

printf "%s\n" "Training goji30IRRG2goji26IRRG_hrda_3vi_202603_to_202509"
python tools/train.py configs/hrda/goji30IRRG2goji26IRRG_hrda_3vi_202603_to_202509.py

printf "%s\n" "Training goji30IRRG2goji26IRRG_hrda_3vi_proto_struct_edge_202603_to_202509"
python tools/train.py configs/hrda/goji30IRRG2goji26IRRG_hrda_3vi_proto_struct_edge_202603_to_202509.py
