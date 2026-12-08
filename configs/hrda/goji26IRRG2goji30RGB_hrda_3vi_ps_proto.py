# Adapted from goji26IRRG2goji30RGB_hrda_3vi_ps_proto.py.
_base_ = ['./pssalda_26irrg2_30rgb_ablation_common.py']

from configs.hrda.pssalda_26rgb2_30rgb_ablation_utils import (
    make_log_config, make_model_override, make_uda_override)

model = make_model_override(False, False)
uda = make_uda_override(False, False, True, False)
log_config = make_log_config(True, False)

uda['proto_cfg'].update(
    target_weight_thr=None, target_conf_thr=None, tau_proto=0.25, tau_conf_proto=0.88,
    target_update_start=3000, weight_start=6000, loss_start=6000,
    lambda_proto_tgt=0.001, proto_min_weight=0.88, proto_power=0.7,
    mode='paper_aligned_v1', feature_source='hr_decoder',
    projection_in_channels=256, projection_out_channels=128,
    tau_s=0.10, alpha_proto=0.12, kappa_proto=6.0,
    min_valid_classes_for_weight=2, min_valid_classes_for_loss=1,
    separate_domain_prototypes=True, prototype_fusion_weight=0.5)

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

work_dir = 'work_dirs/goji26IRRG2goji30RGB/goji26IRRG2goji30RGB_hrda_3vi_ps_proto'
name = 'goji26IRRG2goji30RGB_hrda_3vi_ps_proto'
exp = 'ablation'
name_uda = 'prototype'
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
