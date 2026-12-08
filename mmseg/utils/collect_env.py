# Obtained from: https://github.com/open-mmlab/mmsegmentation/tree/v0.16.0
# Modifications: Add code archive generation

import os
from pathlib import Path
import tarfile

from mmcv.utils import collect_env as collect_base_env
from tools.git_metadata import project_git_hash

import mmseg


def collect_env():
    """Collect the information of the running environments."""
    env_info = collect_base_env()
    commit = project_git_hash()
    version = f'{mmseg.__version__}+{commit[:7]}' if commit else mmseg.__version__
    env_info['MMSegmentation'] = version

    return env_info


def is_source_file(x):
    parts = Path(x.name).parts
    if {'__pycache__', 'generated', '.mim'}.intersection(parts) or x.issym() or x.islnk():
        return None
    if x.isdir() or x.name.endswith(('.py', '.sh', '.yml', '.json', '.txt', '.cfg')):
        return x


def gen_code_archive(out_dir, file='code.tar.gz'):
    archive = os.path.join(out_dir, file)
    os.makedirs(os.path.dirname(archive), exist_ok=True)
    with tarfile.open(archive, mode='w:gz') as tar:
        root = Path(__file__).resolve().parents[2]
        for name in ('configs', 'mmseg', 'scripts', 'tools', 'test.sh',
                     'requirements.txt', 'requirements-4090.txt', 'setup.cfg'):
            tar.add(root / name, arcname=name, filter=is_source_file)
    return archive


if __name__ == '__main__':
    for name, val in collect_env().items():
        print('{}: {}'.format(name, val))
