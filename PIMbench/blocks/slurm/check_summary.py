#!/usr/bin/env python3
"""Require a complete successful workload/backend matrix in a Slurm result."""
import argparse
import json
from collections import Counter


def check(rows, cases, backends, mode):
    expected = {(case['id'], backend) for case in cases for backend in backends}
    actual = Counter((row['id'], row['backend']) for row in rows)
    if set(actual) != expected or any(count != 1 for count in actual.values()):
        raise ValueError('Missing, unexpected, or duplicate case/backend records')
    failed = [(row['id'], row['backend'], row['status'], row.get('reason'))
              for row in rows if row['status'] != 'passed' or row['mode'] != mode
              or not row.get('validation', {}).get('passed')
              or not row.get('validation', {}).get('pooling_exact')]
    if failed:
        raise ValueError(f'Cases did not pass: {failed}; inspect per-case logs')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('summary')
    parser.add_argument('cases')
    parser.add_argument('--backend', nargs='+', required=True)
    parser.add_argument('--mode', choices=['validate', 'measure'], required=True)
    args = parser.parse_args()
    with open(args.summary) as stream:
        rows = json.load(stream)
    with open(args.cases) as stream:
        cases = json.load(stream)
    check(rows, cases, args.backend, args.mode)


if __name__ == '__main__':
    main()
