from os import environ as _environ

# March 2026 HN_30 to September 2025 ZN_26.
_base_ = ['./goji30IRRG2goji26IRRG_hrda_3vi_proto_struct_edge_202609_to_202609.py']

source_data_root = (_environ.get('NGMSEG_ROOT', 'data/ngmseg').rstrip('/\\') + '/30_3yue_patches')
target_data_root = (_environ.get('NGMSEG_ROOT', 'data/ngmseg').rstrip('/\\') + '/26')

data = dict(
    train=dict(
        source=dict(data_root=source_data_root),
        target=dict(data_root=target_data_root)),
    val=dict(data_root=target_data_root),
    test=dict(data_root=target_data_root))

work_dir = 'work_dirs/goji30IRRG2goji26IRRG/goji30IRRG2goji26IRRG_hrda_3vi_proto_struct_edge_202603_to_202509'
name = 'goji30IRRG2goji26IRRG_hrda_3vi_proto_struct_edge_202603_to_202509'
exp = 'temporal_adaptation'

del _environ
