# Fourier Transforms and Character Tables of Finite Linear Groups in Fixed Dimension

Qian Peng and Peiwei Wu · December 26, 2026

[Manuscript](main.pdf) · [LaTeX source](main.tex) · [MIT license](LICENSE)

For fixed dimension and arbitrary prime powers, the full transforms and ordinary character tables of GL, SL, PGL and PSL have logarithmic exponent 1/2 in both directions. The upper bounds use constructed unitary bases. The lower bounds allow independent similarities in each irreducible representation. Section 2 identifies the external circuit theorems and discusses prior work.

## Reproduce the finite checks

Run from this directory with Python 3.8 or later, the standard library and assertions enabled.

```sh
OMP_NUM_THREADS=1 python3 -B -s verify.py
```

The driver compares two modular rank computations in 168 cases, then runs 17 modules in isolated subprocesses with up to four workers. A successful run exits with status 0 and ends with `ALL EXACT TESTS PASSED`.

Section 12 distinguishes exhaustive checks from seeded examples and residual measurements. The suite tests finite identities and negative controls. The asymptotic proofs and the construction of the general circuits are in the paper.

## Build the manuscript

With a current TeX Live installation, run the following commands in this directory. The bibliography is included in the source.

```sh
pdflatex -halt-on-error main.tex
pdflatex -halt-on-error main.tex
```
