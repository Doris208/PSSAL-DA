# Obtained from: https://github.com/open-mmlab/mmsegmentation/tree/v0.16.0
# Modifications:
# - Provide args as argument to main()
# - Snapshot source code
# - Build UDA model instead of regular one
# - Add deterministic config flag
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import argparse
import copy
import os
import os.path as osp
import shutil
import sys
import time

import mmcv
import torch
from mmcv.runner import init_dist
from mmcv.utils import Config, DictAction

from mmseg import __version__
from mmseg.apis import set_random_seed, train_segmentor
from mmseg.datasets import build_dataset
from mmseg.models.builder import build_train_model
from mmseg.utils import collect_env, get_root_logger
from mmseg.utils.collect_env import gen_code_archive
from tools.git_metadata import project_git_hash

DEFAULT_WORK_DIR_ROOT = 'work_dirs'


def maybe_disable_uda(cfg):
    """Make UDA wrappers configurable from the config file.

    If ``use_uda`` is False, unwrap ``UDADataset`` to its source dataset and
    remove ``cfg.uda`` so the plain segmentor is trained directly.
    """
    use_uda = cfg.get('use_uda', True)
    cfg.use_uda = use_uda
    if use_uda:
        return cfg

    if 'uda' in cfg:
        cfg.pop('uda')

    train_cfg = cfg.data.get('train', None)
    if train_cfg is not None and train_cfg.get('type', None) == 'UDADataset':
        cfg.data.train = copy.deepcopy(train_cfg.source)

    if 'name_uda' in cfg:
        cfg.name_uda = 'disabled'

    return cfg


def parse_args(args):
    parser = argparse.ArgumentParser(description='Train a segmentor')
    parser.add_argument('config', help='train config file path')
    parser.add_argument('--work-dir', help='the dir to save logs and models')
    parser.add_argument(
        '--load-from', help='the checkpoint file to load weights from')
    parser.add_argument(
        '--resume-from', help='the checkpoint file to resume from')
    parser.add_argument(
        '--no-validate',
        action='store_true',
        help='whether not to evaluate the checkpoint during training')
    group_gpus = parser.add_mutually_exclusive_group()
    group_gpus.add_argument(
        '--gpus',
        type=int,
        help='number of gpus to use '
        '(only applicable to non-distributed training)')
    group_gpus.add_argument(
        '--gpu-ids',
        type=int,
        nargs='+',
        help='ids of gpus to use '
        '(only applicable to non-distributed training)')
    parser.add_argument('--seed', type=int, default=None, help='random seed')
    parser.add_argument(
        '--deterministic',
        action='store_true',
        help='whether to set deterministic options for CUDNN backend.')
    parser.add_argument(
        '--options', nargs='+', action=DictAction, help='custom options')
    parser.add_argument(
        '--launcher',
        choices=['none', 'pytorch', 'slurm', 'mpi'],
        default='none',
        help='job launcher')
    parser.add_argument('--local_rank', type=int, default=0)
    args = parser.parse_args(args)
    if 'LOCAL_RANK' not in os.environ:
        os.environ['LOCAL_RANK'] = str(args.local_rank)

    return args


def main(args):
    args = parse_args(args)

    cfg = Config.fromfile(args.config)
    if args.options is not None:
        cfg.merge_from_dict(args.options)
    cfg = maybe_disable_uda(cfg)
    if 'uda' in cfg:
        for hook in cfg.log_config.hooks:
            if hook['type'] == 'PrecisionLoggerHook':
                hook.setdefault('output_mode', cfg.uda.get(
                    'output_mode', 'minimal'))
                hook.setdefault('paper_process_logging', cfg.uda.get(
                    'paper_process_logging', False))
    # set cudnn_benchmark
    if cfg.get('cudnn_benchmark', False):
        torch.backends.cudnn.benchmark = True

    # work_dir is determined in this priority: CLI > segment in file > filename
    if args.work_dir is not None:
        # update configs according to CLI args if args.work_dir is not None
        cfg.work_dir = args.work_dir
    elif cfg.get('work_dir', None) is None:
        # prefer experiment name as default work_dir if provided in config
        work_dir_name = cfg.get('name', None)
        if work_dir_name is None:
            work_dir_name = osp.splitext(osp.basename(args.config))[0]
        cfg.work_dir = osp.join(DEFAULT_WORK_DIR_ROOT, work_dir_name)
    cfg.model.train_cfg.work_dir = cfg.work_dir
    if args.load_from is not None:
        cfg.load_from = args.load_from
    if args.resume_from is not None:
        cfg.resume_from = args.resume_from
    if cfg.get('sensitivity_analysis', {}).get('enabled', False):
        from tools.run_tau_proto_sensitivity import validate_training_config
        if (args.no_validate or args.deterministic or args.seed not in (None, 0) or
                args.launcher != 'none' or args.gpus not in (None, 1) or
                (args.gpu_ids is not None and len(args.gpu_ids) != 1)):
            raise ValueError('Sensitivity analysis requires the unchanged seed=0 single-GPU validation protocol')
        validate_training_config(cfg)
    from tools.doris_checkpoint_plan import check_hphy_training_checkpoint, check_doris_resume_checkpoint
    check_doris_resume_checkpoint(cfg)
    check_hphy_training_checkpoint(cfg)
    from tools.doris_checkpoint_plan import configure_checkpoint_policy, check_output_directory
    configure_checkpoint_policy(cfg)
    check_output_directory(cfg)
    if args.gpu_ids is not None:
        cfg.gpu_ids = args.gpu_ids
    else:
        cfg.gpu_ids = range(1) if args.gpus is None else range(args.gpus)

    # init distributed env first, since logger depends on the dist info.
    if args.launcher == 'none':
        distributed = False
    else:
        distributed = True
        init_dist(args.launcher, **cfg.dist_params)

    # create work_dir
    mmcv.mkdir_or_exist(osp.abspath(cfg.work_dir))
    # Preserve the input config before writing the expanded effective config.
    source_copy = osp.join(cfg.work_dir, 'source_' + osp.basename(args.config))
    if osp.abspath(args.config) != osp.abspath(source_copy):
        shutil.copyfile(args.config, source_copy)
    # dump config
    cfg.dump(osp.join(cfg.work_dir, osp.basename(args.config)))
    # snapshot source code
    if cfg.get('archive_source_code', False):
        gen_code_archive(cfg.work_dir)
    # init the logger before other steps
    timestamp = time.strftime('%Y%m%d_%H%M%S', time.localtime())
    log_file = osp.join(cfg.work_dir, f'{timestamp}.log')
    logger = get_root_logger(log_file=log_file, log_level=cfg.log_level)

    # init the meta dict to record some important information such as
    # environment info and seed, which will be logged
    meta = dict()
    # log env info
    env_info_dict = collect_env()
    env_info = '\n'.join([f'{k}: {v}' for k, v in env_info_dict.items()])
    dash_line = '-' * 60 + '\n'
    logger.info('Environment info:\n' + dash_line + env_info + '\n' +
                dash_line)
    meta['env_info'] = env_info
    git_commit = project_git_hash()
    meta['git_commit'] = git_commit
    meta['input_config'] = osp.abspath(args.config)
    logger.info('Git commit: %s', git_commit or 'unavailable')

    # log some basic info
    logger.info(f'Distributed training: {distributed}')
    logger.info(f'UDA enabled: {cfg.use_uda}')
    logger.info(f'Config:\n{cfg.pretty_text}')

    # set random seeds
    if args.seed is None and 'seed' in cfg:
        args.seed = cfg['seed']
    if args.seed is not None:
        deterministic = args.deterministic or cfg.get('deterministic')
        logger.info(f'Set random seed to {args.seed}, deterministic: '
                    f'{deterministic}')
        set_random_seed(args.seed, deterministic=deterministic)
    cfg.seed = args.seed
    meta['seed'] = args.seed
    meta['exp_name'] = osp.splitext(osp.basename(args.config))[0]
    if cfg.get('uda', {}).get('phy_cfg', {}).get('enable', False):
        meta['head_version'] = cfg.uda.phy_cfg.get('mode', 'legacy_binary')
        meta['phy_cfg'] = dict(cfg.uda.phy_cfg)
        if cfg.uda.phy_cfg.get('mode') == 'hierarchical_gv':
            from mmseg.models.uda.phy_reliability import phy_gate_parameters
            meta['phy_gate'] = phy_gate_parameters(cfg.uda.phy_cfg)

    model = build_train_model(
        cfg, train_cfg=cfg.get('train_cfg'), test_cfg=cfg.get('test_cfg'))
    model.init_weights()

    logger.info(model)

    datasets = [build_dataset(cfg.data.train)]
    if len(cfg.workflow) == 2:
        val_dataset = copy.deepcopy(cfg.data.val)
        val_dataset.pipeline = cfg.data.train.pipeline
        datasets.append(build_dataset(val_dataset))
    if cfg.checkpoint_config is not None:
        # save mmseg version, config file content and class names in
        # checkpoints as meta data
        cfg.checkpoint_config.meta = dict(
            mmseg_version=f'{__version__}+{git_commit[:7]}' if git_commit else __version__,
            config=cfg.pretty_text,
            CLASSES=datasets[0].CLASSES,
            PALETTE=datasets[0].PALETTE)
    # add an attribute for visualization convenience
    model.CLASSES = datasets[0].CLASSES
    model.PALETTE = datasets[0].PALETTE
    # passing checkpoint meta for saving best checkpoint
    if cfg.checkpoint_config is not None:
        meta.update(cfg.checkpoint_config.meta)
    train_segmentor(
        model,
        datasets,
        cfg,
        distributed=distributed,
        validate=(not args.no_validate),
        timestamp=timestamp,
        meta=meta)


if __name__ == '__main__':
    main(sys.argv[1:])
