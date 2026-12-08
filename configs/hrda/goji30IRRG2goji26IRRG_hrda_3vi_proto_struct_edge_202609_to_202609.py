from os import environ as _environ

_base_ = ['./pssalda_30irrg2_26irrg_ablation_common.py']

from configs.hrda.pssalda_26rgb2_30rgb_ablation_utils import (
    make_log_config, make_model_override, make_uda_override)

model = make_model_override(True, True)
uda = make_uda_override(True, True, True, True)
log_config = make_log_config(True, True)

uda['phy_cfg'].update(
    mode='hierarchical_gv', beta_gv=1.0, lambda_phy_tgt_gv=0.0,
    phy_gate_schedule='early_nonzero_linear',
    phy_gate_initial_strength=0.10, phy_gate_full_iter=4000,
    phy_min_weight=0.75, phy_filter_threshold=None,
    phy_warmup_iters=0, phy_rampup_iters=4000, detach_target_gate=True,
    phy_target_supervision_mode='balanced_high_conf',
    phy_pos_weight=0.5, phy_neg_weight=0.5, tau_conf_phy=0.968,
    lambda_phy_src=0.08, lambda_phy_tgt=0.008)
uda.update(physiology_collection=False)

model['decode_head']['loss_decode'][1].update(
    boundary_loss_mode='paper_pbcr_soft', loss_weight=1.0,
    bce_weight=1.0, ce_weight=0.0, dice_weight=0.0,
    positive_weight=0.75, negative_weight=0.25, negative_ring_radius=3)
uda['struct_cfg'].update(
    fusion_mode='struct_distinct_v1',
    adjacency_mode='cross_class_conditional_v1',
    semantic_score_mode='probability_margin_v1',
    confidence_weight=0.15, continuity_weight=0.30,
    adjacency_weight=0.30, semantic_weight=0.25,
    adj_cross_uniform_smoothing=0.10, adj_min_cross_mass=0.01,
    semantic_temperature=0.15,
    struct_gate_schedule='early_nonzero_linear',
    struct_gate_initial_strength=0.10, struct_gate_full_iter=4000)
uda['struct_edge_cfg'].update(
    edge_fusion_mode='doris_reliable', pair_response_mode='valid_boundary_only',
    confidence_floor=0.60, confidence_range=0.35,
    prob_edge_weight=0.45, img_edge_weight=0.35, pair_edge_weight=0.20,
    loss_weight_src=0.0, loss_weight_tgt=0.006,
    mode='paper_aligned_v1', prob_source='student_post_mparc_hr_decoder',
    image_channels='all_six', edge_target_mode='soft')
uda['proto_cfg'].update(
    target_weight_thr=None, target_conf_thr=None, tau_proto=0.25, tau_conf_proto=0.88,
    target_update_start=3000, weight_start=6000, loss_start=6000,
    lambda_proto_tgt=0.001, proto_min_weight=0.88, proto_power=0.7,
    mode='paper_aligned_v1', feature_source='hr_decoder',
    projection_in_channels=256, projection_out_channels=128,
    tau_s=0.10, alpha_proto=0.12, kappa_proto=6.0,
    min_valid_classes_for_weight=2, min_valid_classes_for_loss=1,
    separate_domain_prototypes=True, prototype_fusion_weight=0.5)

# Historical field, bypassed by doris_reliable + valid_boundary_only.
uda['struct_edge_cfg']['boundary_pair_min_weight'] = 0.80

# Keep training logs; defer additional mechanism analysis to offline replay.
uda.update(pbcr_alignment_mode='paper_aligned_v1',
           doris_process_logging=False, doris_log_interval=1000)
log_config['hooks'][0].update(log_memory=True, paper_names=False)
uda.update(
    source_input_channel_order=['NIR', 'R', 'G', 'NDVI', 'NDRE', 'CIRE'],
    target_input_channel_order=['NIR', 'R', 'G', 'NDVI', 'NDRE', 'CIRE'])

uda.update(
    mechanism_logging=False, mechanism_sample_interval=100,
    mechanism_output_mode='branches', mechanism_detailed_output=False,
    mechanism_online_plot=False, mechanism_strict=True,
    mechanism_summary_interval=500, fixed_probe_enabled=False,
    fixed_probe_interval=500, fixed_probe_index=0,
    mechanism_save_raw=False, mechanism_make_figures=False)

work_dir = 'work_dirs/goji30IRRG2goji26IRRG/goji30IRRG2goji26IRRG_hrda_3vi_proto_struct_edge_202609_to_202609'
name = 'goji30IRRG2goji26IRRG_hrda_3vi_proto_struct_edge_202609_to_202609'
exp = 'temporal_adaptation'
name_uda = 'mparc_pbcr'
runner = dict(type='IterBasedRunner', max_iters=20000)
doris_latest_interval = 1000
name_opt = 'adamw_6e-05_poly10warm_20k'

del make_log_config, make_model_override, make_uda_override

# H-Phy V1 provenance. Runtime Git SHA is also recorded by tools/train.py.
hphy_version = 'hierarchical_gv_early4k_v2'
hphy_vi_order = ['NDVI', 'NDRE', 'CIRE']
hphy_label_mapping = {0: 'Goji', 1: 'Vegetation', 2: 'Building', 3: 'Water', 4: 'Road', 255: 'Ignore'}

# Match the shared trainable PBCR projection LR to new segmentation heads.
optimizer = dict(paramwise_cfg=dict(custom_keys=dict(
    proto_gate=dict(lr_mult=10.0))))

# Initialize from the pretrained backbone.
resume_from = None
load_from = None

# Use the shared paper-aligned Full with new observation roots.
source_data_root = (_environ.get('NGMSEG_ROOT', 'data/ngmseg').rstrip('/\\') + '/30_newyear_patches')
target_data_root = (_environ.get('NGMSEG_ROOT', 'data/ngmseg').rstrip('/\\') + '/26_newyear_patches')

# Inherit reference target annotation loading and category-balanced cropping.
data = dict(
    train=dict(
        source=dict(data_root=source_data_root),
        target=dict(data_root=target_data_root)),
    val=dict(data_root=target_data_root),
    test=dict(data_root=target_data_root))

del _environ
