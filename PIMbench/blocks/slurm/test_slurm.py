"""Test launch orchestration using fake Slurm/compiler/benchmark commands."""
import importlib.util
import json
import os
import shutil
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
spec = importlib.util.spec_from_file_location('summary_checker', HERE / 'check_summary.py')
checker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(checker)


class SummaryTests(unittest.TestCase):
    def setUp(self):
        self.cases = [{'id': 'a'}, {'id': 'b'}]
        self.rows = [dict(id=c['id'], backend=b, mode='measure', status='passed',
                          validation=dict(passed=True, pooling_exact=True))
                     for c in self.cases for b in ('cpu', 'pim')]

    def test_matrix(self):
        checker.check(self.rows, self.cases, ['cpu', 'pim'], 'measure')
        for rows in (self.rows[:-1], self.rows + [self.rows[0]],
                     [dict(self.rows[0], id='wrong')] + self.rows[1:]):
            with self.assertRaises(ValueError):
                checker.check(rows, self.cases, ['cpu', 'pim'], 'measure')

    def test_unavailable_and_wrong_mode_fail(self):
        for change in ({'status': 'unavailable'}, {'status': 'unsupported'},
                       {'status': 'OOM'}, {'mode': 'validate'},
                       {'validation': {'passed': True, 'pooling_exact': False}}):
            with self.assertRaises(ValueError):
                checker.check([dict(self.rows[0], **change)] + self.rows[1:],
                              self.cases, ['cpu', 'pim'], 'measure')


class LauncherTests(unittest.TestCase):
    def run_mock(self, backends, smoke=False, threads='1', status='passed'):
        with tempfile.TemporaryDirectory() as directory:
            temp = Path(directory)
            bin_dir = temp / 'bin'
            bin_dir.mkdir()
            profile = temp / 'etc/profile.d'
            profile.mkdir(parents=True)
            (profile / 'conda.sh').write_text('''conda() {
    echo "conda $*" >> "$MOCK_ACTIONS"
    if [[ "$1" == deactivate ]]; then
        unset CONDA_PREFIX
    else
        export CONDA_PREFIX="$2"
    fi
}
''')
            actions = temp / 'actions'
            def executable(name, body):
                path = bin_dir / name
                path.write_text(body)
                path.chmod(0o755)
            executable('conda', '#!/bin/bash\nprintf "%s\\n" "$MOCK_BASE"\n')
            for name in ('make', 'g++', 'nvidia-smi', 'lscpu', 'scontrol'):
                executable(name, '#!/bin/bash\necho "' + name + ' $*" >> "$MOCK_ACTIONS"\n')
            executable('srun', '#!/bin/bash\necho "srun $*" >> "$MOCK_ACTIONS"\nwhile [[ "$1" == --* ]]; do shift; done\n"$@"\n')
            executable('python', '#!' + sys.executable + '\n' + r'''
import json, os, sys
from pathlib import Path
args = sys.argv[1:]
with open(os.environ['MOCK_ACTIONS'], 'a') as f:
    f.write('python ' + ' '.join(args) + '\n')
while args and args[0] in ('-E', '-s'):
    args.pop(0)
if args[0].endswith('check_summary.py'):
    os.execv(sys.executable, [sys.executable, *args])
if args[0].endswith('blocks.py'):
    cases = json.load(open(args[args.index('--manifest')+1])) if '--manifest' in args else [{'id': 'case'+str(i)} for i in range(9)]
    if '--list' in args:
        print(json.dumps(cases))
    else:
        i = args.index('--backend')+1
        backends = []
        while i < len(args) and not args[i].startswith('--'):
            backends.append(args[i]); i += 1
        mode = args[args.index('--mode')+1] if '--mode' in args else 'measure'
        output = Path(args[args.index('--output')+1]); output.mkdir(parents=True)
        rows = [dict(id=c['id'], backend=b, mode=mode, status=os.environ.get('MOCK_STATUS', 'passed'), validation=dict(passed=True, pooling_exact=True)) for c in cases for b in backends]
        (output/'summary.json').write_text(json.dumps(rows))
''')
            env_prefix = temp / 'pim-env'
            (env_prefix / 'bin').mkdir(parents=True)
            shutil.copy2(bin_dir / 'python', env_prefix / 'bin/python')
            # An ambient Python must never be used by the launcher.
            executable('python', '#!/bin/sh\necho "Wrong ambient Python invoked" >&2\nexit 99\n')
            env = dict(os.environ, PATH=str(bin_dir)+os.pathsep+os.environ['PATH'],
                       MOCK_BASE=str(temp), MOCK_ACTIONS=str(actions), MOCK_STATUS=status,
                       BLOCK_BACKENDS=backends, SLURM_SUBMIT_DIR=str(ROOT),
                       SLURM_CPUS_PER_TASK='4', SLURM_JOB_ID='123',
                       BLOCK_OUTPUT_ROOT=str(temp/'results'), BLOCK_THREADS=threads,
                       BLOCK_PIM_THREADS='4', SMOKE_ONLY='1' if smoke else '0',
                       BLOCK_CONDA_ENV=str(env_prefix))
            proc = subprocess.run(['bash', '-c', 'module() { :; }; source "$1"',
                                   'test', str(HERE/'rivanna_run.sh')],
                                  env=env, text=True, capture_output=True)
            logs = actions.read_text() if actions.exists() else ''
            summaries = {p.parent.name: json.loads(p.read_text())
                         for p in (temp/'results').rglob('summary.json')}
            return proc, logs, summaries

    def test_cpu_pim_builds_and_does_not_require_cuda(self):
        proc, log, summaries = self.run_mock('cpu:pim')
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(len(summaries['models']), 18)
        self.assertIn('make -B -j 4 -C libpimeval perf', log)
        self.assertNotIn('nvidia-smi', log)
        self.assertNotIn('CUDA unavailable', log)
        self.assertIn('--cpu-bind=cores', log)
        self.assertIn('python -E -s', log)
        self.assertLess(log.index('conda deactivate'), log.index('conda activate'))
        self.assertNotIn('Wrong ambient Python invoked', proc.stderr)

    def test_cpu_only_has_no_build(self):
        proc, log, summaries = self.run_mock('cpu')
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(len(summaries['models']), 9)
        self.assertNotIn('make -B', log)
        self.assertNotIn('nvidia-smi', log)

    def test_pim_only_does_not_import_torch(self):
        proc, log, summaries = self.run_mock('pim')
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(len(summaries['models']), 9)
        self.assertNotIn('import torch', log)

    def test_all_smoke(self):
        proc, log, summaries = self.run_mock('cpu:gpu:pim', smoke=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(len(summaries['smoke']), 9)
        self.assertNotIn('models', summaries)
        self.assertIn('nvidia-smi', log)

    def test_all_primary_matrix(self):
        proc, log, summaries = self.run_mock('cpu:gpu:pim')
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(len(summaries['models']), 27)
        self.assertEqual({r['backend'] for r in summaries['models']}, {'cpu', 'gpu', 'pim'})

    def test_failed_smoke_stops_primary(self):
        proc, _, summaries = self.run_mock('pim', status='unsupported')
        self.assertNotEqual(proc.returncode, 0)
        self.assertNotIn('models', summaries)

    def test_invalid_request(self):
        for backends, threads in (('cpu:cpu', '1'), ('unknown', '1'), ('cpu', '5')):
            proc, _, _ = self.run_mock(backends, threads=threads)
            self.assertNotEqual(proc.returncode, 0)


if __name__ == '__main__':
    unittest.main()
