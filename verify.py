"""Run the complete deterministic suite using the standard library, Python >=3.8."""
import os
import sys
os.environ['OMP_NUM_THREADS'] = '1'
sys.dont_write_bytecode = True

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from random import Random
from subprocess import run, STDOUT, PIPE
from time import perf_counter
# Isolated mode omits the script directory. Load the bundled modules explicitly.
if sys.flags.isolated:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
from corner import rank


def independent_rank(M, p):
    A = [list(row) for row in M]
    r = 0
    for j in range(len(A[0])):
        pivot = next((k for k in range(r,len(A)) if A[k][j] % p),None)
        if pivot is None:
            continue
        A[r], A[pivot] = A[pivot], A[r]
        for k in range(r+1,len(A)):
            a = A[k][j]
            A[k] = [(b*A[r][j]-a*c) % p for b,c in zip(A[k],A[r])]
        r += 1
    return r


def one(module):
    # Isolate mutable field globals, caches and seeded generators per program.
    t = perf_counter()
    res = run([sys.executable,'-B','-s',module+'.py'], cwd=Path(__file__).resolve().parent,
              stdout=PIPE, stderr=STDOUT, text=True)
    return module, res, perf_counter()-t


def main():
    if not __debug__:
        raise RuntimeError('Enable assertions. Remove -O and PYTHONOPTIMIZE.')
    t = perf_counter()
    rng = Random(261226)
    for p in [2,3,5,43,313,631,11161]:
        for _ in range(24):
            n = rng.randrange(2,19)
            M = [[rng.randrange(p) for _ in range(n)] for _ in range(n-1)]
            M.append([2*x for x in M[0]])
            assert rank(M,p) == independent_rank(M,p)
    print('Rank regression passed, 168 cases',flush=True)
    modules = ('primitives','corner','paths','check_transports','check_mirabolic',
               'check_linked','stages','check_corner_packets','algebra','check_chirps','check_incidence',
               'check_basis_center','check_split_tables','check_weyl','check_projective',
               'check_complementary','check_products')
    with ThreadPoolExecutor(max_workers=4) as pool:
        for name,res,elapsed in pool.map(one,modules):
            print(f'[{name}, {elapsed:.2f}s]',flush=True)
            print(res.stdout,end='',flush=True)
            res.check_returncode()
    print(f'Elapsed {perf_counter()-t:.2f}s, OMP_NUM_THREADS=1')
    print('ALL EXACT TESTS PASSED')


if __name__=='__main__':
    main()
