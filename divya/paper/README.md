# Papers: Lock-Free GPU Barnes–Hut in WebGPU

There are two manuscripts built from the same experiments.

| Folder | Venue format | Main file | Length |
|---|---|---|---|
| `conference/` | IEEE conference (`IEEEtran`, conference mode) | `paper_conf.tex` → `paper_conf.pdf` | 5 pages |
| `access/` | IEEE Access, official 2026 template (`ieeeaccess.cls`) | `paper_access.tex` → `paper_access.pdf` | 10 pages |

Both use only single-column figures. The shared files are `figures/` and `refs.bib`.

## Build
To build, run inside `conference/` or `access/`: `pdflatex` → `bibtex` → `pdflatex` → `pdflatex`.

On Overleaf, upload the whole `paper/` folder and set the main document to one of the two `.tex` files.

## Before submission (checklist)
- [ ] **Biographies.** The IEEE Access paper requires one for every author. Complete the bracketed placeholders at the end of `paper_access.tex`. Optionally add 1 in × 1.25 in photos using `IEEEbiography` (see the official template).
- [ ] **Corresponding author.** Confirm it in `paper_access.tex`; it is currently Manas M N.
- [ ] **Real-GPU timing.** Re-run the timing experiments (e4, e6) on a real GPU, regenerate the figures and update the timing numbers. All timings in the papers come from a software device; the papers state this.
- [ ] **AI disclosure.** Keep it in the Acknowledgment, as IEEE requires, and adjust the wording if needed.
- [ ] **Submitting both papers.** IEEE Access accepts extensions of conference papers only if similarity is below 35% and the conference paper is cited. Cite it once it is accepted, and run a similarity check.
- [ ] **ORCID.** IEEE Access needs a public ORCID for the submitting author.
- [ ] **Keywords.** IEEE Access allows 3–10 at submission.
- [ ] **Author list.** Fix it before submitting.

## Data and figures
`data/res_e1..e6.json` hold the measured results. Run `python make_figures.py` to regenerate every figure. `figures/fig_pipeline.tex` is the source of the pipeline diagram.

| Experiment | What it measures |
|---|---|
| e1 | Accuracy against θ |
| e2 | Work and tree height against N |
| e3 | Energy |
| e4 | Timing and phase breakdown |
| e5 | Acceptance-criterion ablation |
| e6 | Traversal-order ablation |

## Re-running the experiments
1. Serve `divya/web` on port 8766 with `python -m http.server 8766`.
2. Install Playwright with `npm i playwright`.
3. Run `node experiments/run_experiments.js e1` (replace `e1` with any experiment from e1 to e6).

Set `HEADED=1` to use your real GPU.

## Word (.docx) version of the conference paper
To regenerate the Word version from the LaTeX source, from `divya/paper/`:
1. Compile the conference paper once with pdflatex, so that `conference/paper_conf.aux` exists.
2. Run `python tools/prep.py conference/paper_conf.tex conference/paper_conf.aux conv.tex`.
3. Run `python tools/build.py conv.tex refs.bib tools/ieee.csl conference/paper_conf.docx`.

Step 3 needs pandoc and python-docx. The figures must exist as PNG files in a `fig/` folder next to `conv.tex`. Create them from `figures/*.pdf` with `pdftoppm -png -r 300 -singlefile`.
