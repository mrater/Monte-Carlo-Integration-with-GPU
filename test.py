# ...existing code...
import subprocess
import os
import sys
import pandas
from pandas import DataFrame

def print_all(coeffs, dim, left, right, samples):
    assert len(coeffs) == dim + 1
    print(dim)
    print(" ".join(str(c) for c in coeffs))
    print(left)
    print(right)
    print(samples)

import random
coeffs = [
  random.randint(-50, 50) for _ in range(320050)
]


dim = len(coeffs) - 1
left = -1.0
right = 1.0
samples = 10**9

binary_linear = "./test_linear"
binary_sin = "./test_sin"
binary_exp = "./test_exp"


# print_all(coeffs, dim, left, right, samples)
# exit(0)
input_str = f'{dim}\n {" ".join(str(c) for c in coeffs)}\n {left}\n {right}\n {samples}\n'

for binary, binary_name in zip( [binary_linear, binary_sin, binary_exp], ['LINEAR', 'SIN', 'EXP']):
    print(f'ALGORYTM: {binary_name}')
    # print('Dla zwiększającego się wymiaru (GPU time ms, CPU time ms, CPU parallel time ms):')
    print('Dla zwiększającego się wymiaru (GPU time ms):')
    for cur_dim in [2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 320000]:
        coeffs_subset = coeffs[:cur_dim + 1]
        input_str = f'{cur_dim}\n {" ".join(str(c) for c in coeffs_subset)}\n {left}\n {right}\n {samples}\n'
        proc = subprocess.run([binary], input=input_str, capture_output=True, text=True)

        # t_gpu, t_cpu, t_cpu_parallel = map(float, proc.stdout.strip().splitlines()[-1].split(", "))
        t_gpu = float(proc.stdout.strip().splitlines()[-1])
        print(f"{cur_dim}, {proc.stdout}", end="\n")


    # print('Dla stałego wymiaru (8) i zwiększającej się liczby próbek (GPU time ms, CPU time ms, CPU parallel time ms):')
    # fixed_dim = 8
    # for i in range(6, 10):
    #     cur_samples = 10**i
    #     coeffs_subset = coeffs[:fixed_dim + 1]
    #     input_str = f'{fixed_dim}\n {" ".join(str(c) for c in coeffs_subset)}\n {left}\n {right}\n {cur_samples}\n'
    #     proc = subprocess.run([binary], input=input_str, capture_output=True, text=True)

    #     t_gpu, t_cpu, t_cpu_parallel = map(float, proc.stdout.strip().splitlines()[-1].split(", "))
    #     print(f"{cur_samples}, {proc.stdout}", end="\n")






if proc.stderr:
    print(proc.stderr, file=sys.stderr, end="")

sys.exit(proc.returncode)
# ...existing code...