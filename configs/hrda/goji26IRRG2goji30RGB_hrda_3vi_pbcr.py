# Adapted from goji26IRRG2goji30RGB_hrda_3vi_pbcr.py.
_base_ = ['./pssalda_26irrg2_30rgb_ablation_common.py']

from configs.hrda.pssalda_26rgb2_30rgb_ablation_utils import (
    make_log_config, make_model_override, make_uda_override)

model = make_model_override(False, True)
uda = make_uda_override(False, False, True, True)
log_config = make_log_config(True, True)

model['decode_head']['loss_decode'][1].update(
    boundary_loss_mode='paper_pbcr_soft', loss_weight=1.0,
    bce_weight=1.0, ce_weight=0.0, dice_weight=0.0,
    positive_weight=0.75, negative_weight=0.25, negative_ring_radius=3)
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

# Match Full's basic logging; module-specific losses are retained.
uda.update(pbcr_alignment_mode='paper_aligned_v1',
           doris_process_logging=False, doris_log_interval=1000)
log_config['hooks'][0].update(log_memory=True, paper_names=False)
uda.update(
    source_input_channel_order=['NIR', 'R', 'G', 'NDVI', 'NDRE', 'CIRE'],
    target_input_channel_order=['R', 'G', 'B', 'NDVI', 'NDRE', 'CIRE'])

# Collect only enabled module evidence; disabled modules are never probed.
uda.update(
    mechanism_logging=True, mechanism_sample_interval=100,
    mechanism_output_mode='branches', mechanism_detailed_output=False,
    mechanism_online_plot=True, mechanism_strict=True,
    mechanism_summary_interval=500, fixed_probe_enabled=True,
    fixed_probe_interval=500, fixed_probe_max_samples=1, fixed_probe_index=0,
    mechanism_save_raw=True, mechanism_make_figures=True)

work_dir = 'work_dirs/goji26IRRG2goji30RGB/goji26IRRG2goji30RGB_hrda_3vi_pbcr'
name = 'goji26IRRG2goji30RGB_hrda_3vi_pbcr'
exp = 'ablation'
name_uda = 'pbcr'
runner = dict(type='IterBasedRunner', max_iters=20000)
name_opt = 'adamw_6e-05_poly10warm_20k'

del make_log_config, make_model_override, make_uda_override

# Match the shared trainable PBCR projection LR to new segmentation heads.
optimizer = dict(paramwise_cfg=dict(custom_keys=dict(
    proto_gate=dict(lr_mult=10.0))))

# Mode is recorded in effective config/probe metadata; retain names for checkpoint hooks.
# Initialize from the pretrained backbone.
resume_from = None
load_from = None
