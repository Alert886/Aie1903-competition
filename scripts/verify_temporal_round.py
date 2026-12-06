"""Run the frozen read-only audit through canonical paths, including Windows junctions."""
from pathlib import Path
import subprocess
import sys


def main():
    root = Path(__file__).resolve().parents[1]
    entry = root / 'competition/temporal_round_20261018/audit_final.py'
    subprocess.run([sys.executable, str(entry), '--check'], cwd=root, check=True)


if __name__ == '__main__':
    main()
