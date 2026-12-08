from os import environ as _environ

_base_ = ['../goji30IRRG2goji26IRRG_hrda_3vi.py']

use_uda = False

model = dict(
    backbone=dict(
        _delete_=True,
        type='ResNetV1c',
        depth=101,
        num_stages=4,
        out_indices=(0, 1, 2, 3),
        dilations=(1, 1, 2, 4),
        strides=(1, 2, 1, 1),
        norm_cfg=dict(type='BN', requires_grad=True),
        norm_eval=False,
        style='pytorch',
        contract_dilation=True,
        pretrained=(_environ.get('PSSAL_PRETRAINED_ROOT', 'pretrained').rstrip('/\\') + '/resnet101-5d3b4d8f.pth'),
        in_channels=6),
    decode_head=dict(in_channels=[256, 512, 1024, 2048]))

work_dir = 'work_dirs/goji30IRRG2goji26IRRG/goji30IRRG2goji26IRRG_noDACS_resnet101'
name = 'goji30IRRG2goji26IRRG_noDACS_resnet101'
name_architecture = 'hrda1-128-0.1_daformer_sepaspp_r101'
name_encoder = 'r101'
name_uda = 'disabled'
runner = dict(type='IterBasedRunner', max_iters=20000)

del _environ
