# Fourier Transforms and Character Tables of Finite Linear Groups in Fixed Dimension

Qian Peng and Peiwei Wu · December 26, 2026

[Manuscript](main.pdf) · [LaTeX source](main.tex) · [Lean 4 companion](finite-linear-fft-lean4-l94.tar.xz) · [Citation](CITATION.cff) · [MIT license](LICENSE)

[Published source edition on Zenodo](https://doi.org/10.5281/zenodo.25667492) · [SHA-256 checksums](SHA256SUMS.txt)

For fixed dimension and arbitrary prime powers, the full transforms and ordinary character tables of GL, SL, PGL and PSL have logarithmic exponent 1/2 in both directions. The upper bounds use constructed unitary bases. The lower bounds allow independent similarities in each irreducible representation. Section 2 identifies the external circuit theorems and discusses prior work. Section 7.4 explains the additional rate obtained from a separate cyclic algorithm. Section 7.7 extends the restricted incidence lower bound to every fixed relative Frobenius error below one.

## Formalization

The Lean 4 formalization covers Fourier inversion and central convolution in complex Wedderburn coordinates, the scalar-center reduction for $\mathrm{GL}_n(\mathbb{F}_q)$ and selected finite incidence, interpolation and rank estimates, leaving the full proofs of Theorems 1–5 outside its scope.

**The full proofs of Theorems 1–5 remain analytic.** Lean proves circuit transposition and derives a gate bound from a supplied factorization and an abelian block estimate. The scalar-center construction gives a batch of cyclic transforms. The lower bound assumes a shared-gate bound for that batch. For non-rigidity, Lean tracks rank and sparsity under sums, products and transposition. The constructions for the four families, the geometric and spectral steps in the incidence bound, the extraction of the regular table block and the asymptotic rank savings remain outside Lean.

**Interpolation.** `recover_column` proves a word-indexed variant of (11.2) with shifts of degree at most $|W|$. The paper uses monomials of degree at most $|W|-1$. Lean indexes shifts by all words `W → Option I`, where $I$ indexes the separating characters. Different words can yield the same monomial. The exported identity gives no smaller support bound, and `interpolation` requires a good shifted row for every word, even if its coefficient vanishes.

**Verification.** The companion contains **117 source theorems** in 17 modules. The recorded `nanoda_bin` run checked **59,013 declarations**, including library dependencies and generated declarations. The audit found 0 uses of `sorry`, 0 custom axioms and 0 uses of `native_decide`. The only axioms are `propext`, `Classical.choice` and `Quot.sound`. Explicit mathematical hypotheses remain premises of the corresponding theorems.

To check the files and unpack the companion, run the following commands from this directory.

```sh
shasum -a 256 -c SHA256SUMS.txt
tar -xJf finite-linear-fft-lean4-l94.tar.xz
(cd LEAN_BUNDLE && shasum -a 256 -c SHA256SUMS)
```

Inside `LEAN_BUNDLE`, `SCOPE.md` maps the results to the paper, `logs/statements.log` gives the signatures and `verification.json` records the four checks. The manuscript hash in that record and in `logs/inputs.sha256` identifies the original source used for verification. The five main theorem statements are unchanged. The additional cyclic estimate and the relative-error consequence are analytic and lie outside the archived proofs. The finite-check driver now locates its sibling modules in isolated Python mode. The top-level checksums identify the files distributed here.

## Reproduce the finite checks

Run from this directory with Python 3.8 or later, the standard library and assertions enabled.

```sh
python3 -I -B verify.py
```

The driver compares two modular rank computations in 168 cases, then runs 17 modules in isolated subprocesses with up to four workers. A successful run exits with status 0 and ends with `ALL EXACT TESTS PASSED`.

Section 12 distinguishes exhaustive checks from seeded examples and residual measurements. The suite tests finite identities and negative controls. The asymptotic proofs and the construction of the general circuits are in the paper.

## Build the manuscript

The bibliography is included in the source. Run Tectonic in this directory.

```sh
tectonic main.tex
```

With TeX Live, two passes of `pdflatex -halt-on-error main.tex` also resolve the cross-references.
