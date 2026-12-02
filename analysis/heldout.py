"""Held-out replication (final report, Table 6): the development analyses on the held-out games.

    python -m analysis.heldout

Runs analysis/recovery_compare.py, compensation.py, misidentified.py and detection.py on
results/heldout-* (written by experiments/heldout.sh) and writes
results/heldout-{comparison,compensation,misidentified,detection}.md.

The exact-identity recoveries of results/heldout-recovery-identity (cutoff and invalidate, world
reset, detected at the end) are the held-out counterpart of results/recovery-mid. Held-out
recovery replays recorded calls only, so the comparison's "live" rows, which would repeat the
replayed ones, are dropped.
"""
import argparse
import csv
from pathlib import Path
import subprocess
import sys
import tempfile


def exact_rows(identity_csv: Path, out: Path):
    with identity_csv.open() as handle:
        rows = list(csv.DictReader(handle))
    with out.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(r for r in rows if r['identity'] == 'exact')


def run(module: str, *args):
    subprocess.run([sys.executable, '-m', module, *map(str, args)], check=True,
                   stdout=subprocess.DEVNULL)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--results', type=Path, default=Path('results'))
    args = parser.parse_args()
    r = args.results
    with tempfile.TemporaryDirectory() as tmp:
        exact = Path(tmp) / 'exact.csv'
        exact_rows(r / 'heldout-recovery-identity/comparison.csv', exact)

        out = r / 'heldout-comparison.md'
        run('analysis.recovery_compare', '--faults', r / 'heldout-faults/comparison.csv',
            '--verify', r / 'heldout-verify-faults/comparison.csv', '--cached', exact,
            '--live', exact, '--at-fault', r / 'heldout-recovery-at-fault/comparison.csv',
            '--out', out)
        lines = [line.replace('Invalidate (live) | Cutoff (live)',
                              'Invalidate (replayed) | Cutoff (replayed)')
                 for line in out.read_text().splitlines() if '(live) |' not in line]
        out.write_text('\n'.join(lines) + '\n')

        run('analysis.compensation', '--runs', r / 'heldout-recovery-compensation',
            '--ended', exact, '--clean', r / 'heldout-clean',
            '--out', r / 'heldout-compensation.md')
        run('analysis.misidentified', '--runs', r / 'heldout-recovery-misidentified',
            '--reference', exact, '--margin-runs', r / 'heldout-recovery-margin',
            '--out', r / 'heldout-misidentified.md')
    run('analysis.detection', '--verify-faults', r / 'heldout-verify-faults',
        '--verify-clean', r / 'heldout-verify-clean', '--faults', r / 'heldout-faults',
        '--schedule', r / 'heldout-recovery-detected/schedule.jsonl',
        '--at-fault', r / 'heldout-recovery-at-fault/comparison.csv',
        '--runs', r / 'heldout-recovery-detected', '--out', r / 'heldout-detection.md')
    for name in ('comparison', 'compensation', 'misidentified', 'detection'):
        print(r / f'heldout-{name}.md')


if __name__ == '__main__':
    main()
