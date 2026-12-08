_base_ = ['./pssalda_30irrg2_26irrg_ablation_common.py']

from configs.hrda.pssalda_26rgb2_30rgb_ablation_utils import (
    make_log_config, make_model_override, make_uda_override)

model = make_model_override(False, False)
uda = make_uda_override(False, False, False, False)
log_config = make_log_config(False, False)
log_config['hooks'][0].update(log_memory=True, paper_names=False)
uda.update(mechanism_logging=False, fixed_probe_enabled=False)
uda.update(source_input_channel_order=['NIR', 'R', 'G', 'NDVI', 'NDRE', 'CIRE'],
           target_input_channel_order=['NIR', 'R', 'G', 'NDVI', 'NDRE', 'CIRE'])

work_dir = 'work_dirs/goji30IRRG2goji26IRRG/goji30IRRG2goji26IRRG_hrda_3vi'
name = 'goji30IRRG2goji26IRRG_hrda_3vi'
exp = 'ablation'
name_uda = 'dacs_3vi_baseline'
runner = dict(type='IterBasedRunner', max_iters=20000)
name_opt = 'adamw_6e-05_poly10warm_20k'

del make_log_config, make_model_override, make_uda_override
