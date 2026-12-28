# PC-1487 — Heavy-Quark Symmetry Bounds, 4-Body Correlated-Gaussian Spectrum, Born–Oppenheimer Scattering, LHCb $T_{bc}$ Voigtian Audit, and Primary-Source Audit for Doubly Bottom Tetraquarks

This repository contains a **partial result** for Physics Commons problem **PC-1487** (*Experimental observation and spectrum of strong-interaction-stable doubly bottom tetraquarks*, `arXiv:2207.14594`, `arXiv:2611.37496`, `arXiv:2601.11986`).

## Honest Scope

This submission does **not** experimentally observe $T_{bb}^-$ ($bb\bar{u}\bar{d}$) or $T_{bbs}$ ($bb\bar{u}\bar{s}$), and does **not** execute a new dynamical lattice QCD gauge-ensemble simulation with continuum, chiral, infinite-volume, and one-pion-exchange left-hand-cut extrapolation at the physical pion mass. Prior submission check on `OpenRSI-Foundation/physics-commons` (`--state all`): **none** found for `PC-1487` / `PC-001487`.

## Contents

- **Theorem 1** — Exact $\mathrm{SU}(3)_c \otimes \mathrm{SU}(2)_s$ algebra and Fermi–Pauli classification; exact power-law virial scaling theorem $B(QQ_{\bar{3}})/B(Q\bar{Q}_1) = 2^{-2/(2+\nu)}$ (giving $1/4$ in the Coulomb/OGE limit $\nu=-1$, refuting Karliner–Rosner's $1/2$ claim); exact finite-$M/m$ Hall–Post lower bound ($-3/8 > -1/2$ at $M=m$, Sturm-certified across all real $R \in [1, 4.363921]$ for unmixed $\mathbf{\bar{3}}\mathbf{3}$ using $s = 1/(2\sqrt{R})$) and exact finite-$M/m$ variational upper bound with recoil and finite $r_{12}$ ($(M/m)_c^{\mathrm{Coulomb}} \le 41/5 = 8.20$, tighter certificate $\le 161/20 = 8.05$, continuous optimum $\le 8.037010$); certification of Eichten–Quigg (`arXiv:1707.09575`) and Karliner–Rosner (`arXiv:1707.07666`).
- **Theorem 2** — Zero-dependency ISO C++17 4-body Correlated-Gaussian variational solver (`cpp/tetraquark_gem.cpp`) with exact $P_{12}, P_{34}$ antisymmetrization across all color-spin channels, validated on hydrogen $1s$, 10/10 `AP1-Meng2021` mesons, and positronium molecule $\mathrm{Ps}_2$, computing spectra, color-channel probabilities, rms radii, subspace ablations, variational convergence, and heavy-quark mass-ratio scans in `AP1-Meng2021`, `AL1-SB1996`, and pure Coulomb (restricting positive offsets and the $(6, 8]$ sign change to the tested finite bases).
- **Theorem 3** — Coupled-channel $2\times 2$ Born–Oppenheimer radial Schrödinger and $s$-wave scattering solver for static lattice QCD potentials (`arXiv:1612.02758v1`, reconciled repulsive isoscalar $V_j > 0$ matching Fig. 2, direct coupled bound-level counting cross-checked by banded FD, Gram-Schmidt-stabilized Sheet-II virtual poles with growing $BB^*$ and decaying $B^*B^*$), 80-dps `python-flint` Arb audit of Stump's (`arXiv:2611.37496`) Eq. (6.22) virtual state vs. OPE left-hand cut, and correlated random-effects meta-analysis of 10 identified published physical-point extrapolated lattice QCD $T_{bb}$ determinations (including `arXiv:2303.17295`; superseded studies and non-chiral `arXiv:2008.11146` documented and excluded from the primary pool, with `n = 11` sensitivity for `2008.11146`, HAL `± 20 MeV` sys included, within-family GLS $\rho$-scan, deduplicated 5-family samples, descriptive subgroup summaries).
- **Theorem 4** — Quantitative discovery-potential scaling audit of Feng–Li–Shao (`arXiv:2601.11986`, Tables I–IV), including 80-dps `mpmath` exact Voigtian ($\mathrm{BW} \otimes G$) window efficiency quantifying Lorentzian tail leakage outside $\pm 3\sigma_{\mathrm{eff,res}}$.
- **Theorem 5** — Primary-source audit (`12` dynamic `checked_by_calculation` checks with zero hardcoded booleans, `10` `manual_reading_only` entries) using exclusively PDF-printed equation/table numbers.

## Repository Layout

- `proof.md` — full proofs, numerical tables, and honest scope limits
- `sources.md` — primary sources and audit overview
- `log.md` — chronological research and verification log
- `cpp/tetraquark_gem.cpp` — zero-dependency ISO C++17 4-body CG + 2-body meson + $2\times 2$ BO Schrödinger/scattering engine
- `scripts/compute_all.py` — SymPy + 80-dps `python-flint` Arb / `mpmath` certificate generator
- `data/certificates.json`, `data/cpp_results.json` — deterministic computational outputs
- `verify.py`, `verify.sh` — independent verifier (refuses `python3 -O`, checks SHA-256 manifest, live-recompiles C++17)
- `tamper_test.py` — 31 adversarial math/code/manifest tamper tests
- `manifest.json` — `pc-manifest/1` SHA-256 inventory
- `trace/events.jsonl` — redacted `pc-trace/1` timestamped research trajectory

## Reproducing

```bash
PYTHONDONTWRITEBYTECODE=1 bash verify.sh
python3 -B tamper_test.py
```

Requires Python 3.10+ (`numpy`, `scipy`, `sympy`, `mpmath`, `python-flint`) and `g++` (C++17). No third-party PDFs or `.tex` sources are redistributed.
