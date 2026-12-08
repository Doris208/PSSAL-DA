"""Record Git provenance when this checkout has its own Git metadata."""
from pathlib import Path
import subprocess


def project_git_hash():
    root = Path(__file__).resolve().parents[1]
    if not (root / '.git').exists():
        return None
    try:
        result = subprocess.run(
            ['git', 'rev-parse', '--verify', 'HEAD'], cwd=root,
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip() or None
