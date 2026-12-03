# Numerical observations on trace estimation for symmetric-plus-skew-symmetric matrices

- **Author:** `Anonymous`
- **Status:** Unrefereed technical note (Version 0.1, 2026-12-03) — **not externally peer-reviewed**
- **Repository:** `https://github.com/Cumuloniklas/trace-estimation-skew-symmetric`
- **DOI:** ``

## Summary
This repository contains numerical self-checks and an algebraic invariance note on stochastic trace estimation for non-symmetric matrices $A = S + \gamma K$ ($S = (A+A^T)/2$ PSD, $K = (A-A^T)/2$ skew-symmetric) at a fixed matvec budget $m=30$ ($n=200$, $300$ paired trials). No novelty claim is made, and the novelty status remains open.

## Key Results & Limitations
- **H1a (Standard Hutch++):** At $\gamma=100$, MSE ratio vs. classical Gaussian Hutchinson is `2.358 [1.871, 3.047]`. Exception R1 (shared low-rank subspace): Hutch++ remains exact ($\mathrm{MSE} \sim 10^{-29}$).
- **H1b (Fair XTrace, $m_{\mathrm{vec}}=15$):** At $\gamma=100$, MSE ratio vs. Hutchinson is `1.501 [1.203, 1.868]`.
- **H1c (Sym-Hutch++):** Algebraically $\gamma$-invariant (`MSE = 3.437e-02`); outperforms Hutch++ at $\gamma=100$ (`0.211 [0.166, 0.260]`), but underperforms at $\gamma=0$ (`3.291 [2.660, 4.136]`).
- **Limitations:** Synthetic matrices only; self-checked; no external peer review.

## Directory Structure
- `main.tex`, `references.bib`, `UNVERIFIED_REFERENCES.md`
- `src/`: `robustheit_h1.py`, `h1_erweitert.py`, `h1_paired_stats.py`
- `results/`: `robustheit_h1_ausgabe.txt`, `h1_erweitert_ausgabe.txt`, `h1_paired_stats_ausgabe.txt`
- `PUBLISH_GUIDE.md`, `AI_DISCLOSURE_TODO.md`, `CITATION.cff`, `LICENSE-CODE.md`, `LICENSE-TEXT.md`, `zenodo_metadata_draft.json`

## Reproduction
Tested with Python 3.13.18, NumPy 2.3.5:
```bash
cd src
python3 h1_erweitert.py
python3 h1_paired_stats.py
```
Note: PDF has not been compiled yet (no LaTeX installation in the sandbox).

## AI Assistance
AI-assisted tools were used to support literature organization, programming and drafting. The human author will review the sources, mathematical arguments, code and numerical results before publication and is responsible for the final decision to publish.

## Licenses
- Code: MIT (`LICENSE-CODE.md`, draft)
- Text: CC BY 4.0 (`LICENSE-TEXT.md`, draft)
