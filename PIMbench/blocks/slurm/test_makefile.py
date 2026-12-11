"""Dry-run linker flag checks; no compilation or benchmark execution."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

BLOCKS = Path(__file__).resolve().parents[1]


class LinkFlags(unittest.TestCase):
    def dry_run(self, filesystem_archive):
        with tempfile.TemporaryDirectory() as directory:
            temp = Path(directory)
            library = temp / 'libstdc++fs.a'
            if filesystem_archive:
                library.touch()
            compiler = temp / 'compiler'
            compiler.write_text('#!/bin/sh\nprintf "%s\\n" "' +
                                (str(library) if filesystem_archive else 'libstdc++fs.a') + '"\n')
            compiler.chmod(0o755)
            env = dict(os.environ)
            for key in ('LDLIBS', 'LDFLAGS', 'MAKEFLAGS'):
                env.pop(key, None)
            return subprocess.check_output(
                ['make', '-Bn', '-C', str(BLOCKS), 'perf', 'CXX='+str(compiler)],
                env=env, text=True)

    def test_legacy_gcc_filesystem_archive(self):
        command = self.dry_run(True)
        self.assertIn('-pthread', command)
        self.assertIn('-lstdc++fs', command)
        self.assertLess(command.index('-lpimeval'), command.index('-lstdc++fs'))

    def test_no_separate_filesystem_library(self):
        command = self.dry_run(False)
        self.assertIn('-pthread', command)
        self.assertNotIn('-lstdc++fs', command)


if __name__ == '__main__':
    unittest.main()
