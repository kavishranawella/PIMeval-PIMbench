"""Independent NumPy oracle for portable host FP16 stage rounding; no PIM run."""
import os
from pathlib import Path
import shlex
import subprocess
import tempfile
import unittest
import numpy as np

HERE = Path(__file__).resolve().parent


class FP16Rounding(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        source = Path(cls.temp.name) / 'round.cpp'
        cls.binary = Path(cls.temp.name) / 'round'
        source.write_text('''
#include "fp16_round.h"
#include <iostream>
int main() {
    float value;
    while (std::cin.read(reinterpret_cast<char*>(&value), sizeof(value))) {
        float result = blockbench::roundToFP16(value);
        std::cout.write(reinterpret_cast<const char*>(&result), sizeof(result));
    }
}
''')
        subprocess.run(shlex.split(os.environ.get('CXX', 'g++')) +
                       ['-std=c++17', '-pedantic-errors', '-Wall', '-Wextra',
                        '-O2', '-I', str(HERE), str(source), '-o', str(cls.binary)],
                       check=True, capture_output=True)

    def assert_rounding(self, values):
        values = np.asarray(values, dtype=np.float32)
        proc = subprocess.run([str(self.binary)], input=values.tobytes(),
                              capture_output=True, check=True)
        actual = np.frombuffer(proc.stdout, dtype=np.float32)
        with np.errstate(over='ignore', invalid='ignore'):
            expected = values.astype(np.float16).astype(np.float32)
        np.testing.assert_array_equal(np.isnan(actual), np.isnan(expected))
        finite_or_inf = ~np.isnan(expected)
        # Compare bit patterns, including signed zero, infinities and subnormals.
        np.testing.assert_array_equal(actual[finite_or_inf].view(np.uint32),
                                      expected[finite_or_inf].view(np.uint32))

    def test_every_binary16_encoding(self):
        with np.errstate(invalid='ignore'):
            values = np.arange(65536, dtype=np.uint16).view(np.float16).astype(np.float32)
        self.assert_rounding(values)

    def test_all_positive_midpoints_and_neighbors(self):
        values = np.arange(0x7c00, dtype=np.uint16).view(np.float16).astype(np.float32)
        midpoints = (values[:-1] + values[1:]) * np.float32(.5)
        # Include finite overflow's ties-to-even boundary as well.
        midpoints = np.concatenate([midpoints, np.array([65520], dtype=np.float32)])
        boundary = np.concatenate([midpoints, np.nextafter(midpoints, np.float32(-np.inf)),
                                   np.nextafter(midpoints, np.float32(np.inf))])
        self.assert_rounding(np.concatenate([boundary, -boundary]))

    def test_random_binary32_values(self):
        bits = np.random.default_rng(1113).integers(0, 2**32, size=200000, dtype=np.uint32)
        self.assert_rounding(bits.view(np.float32))


if __name__ == '__main__':
    unittest.main()
