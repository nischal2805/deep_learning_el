# Paper: Lock-Free GPU Barnes–Hut in WebGPU

`paper.tex` is an IEEE conference paper (IEEEtran class). `paper.pdf` is the compiled version.

## Build
- **Overleaf:** upload `paper.tex`, `refs.bib` and the `figures/` folder, then compile with pdfLaTeX.
- **Local:** run these in order: `pdflatex paper` → `bibtex paper` → `pdflatex paper` → `pdflatex paper`.

## Data and figures
Every number and plot in the paper comes from `data/res_e*.json`:

| File | Experiment |
|---|---|
| `res_e1.json` | Accuracy against θ |
| `res_e2.json` | Interactions per body and tree height against N |
| `res_e3.json` | Energy conservation |
| `res_e4.json` | Timing |

To rebuild the figures: `python make_figures.py` (needs matplotlib).

## Re-running the experiments on a real GPU (recommended before submission)
1. Serve the app on port 8766. From `divya/web`, run `python -m http.server 8766`.
2. Run `npm i playwright` once, then:
   ```
   set HEADED=1
   node experiments/run_experiments.js e4
   ```
   `e4` is the timing experiment. `e1`–`e3` (accuracy, scaling, energy) are hardware-independent but can be re-run the same way.
3. Run `python make_figures.py`, then rebuild the PDF.
4. Update these to match your GPU:
   - the "Platform" text in Sections VII and IX;
   - the speed-up numbers in the abstract and Section VIII-D.
