# N-Body GPU Lab (WebGPU)

An interactive front-end for this repo's N-body project. The physics runs in WebGPU compute shaders on
your own GPU, and you can switch between parallel strategies live while you watch, measure and compare them.

## Run

Browsers block WebGPU and module workers on `file://`, so serve the folder:

```bash
cd web
python -m http.server 8000
```

Then open <http://localhost:8000> in Chrome or Edge 113+. On Windows you can double-click `start.bat` instead.

## What's inside

| Backend | Strategy | CUDA equivalent |
|---|---|---|
| GPU · Tiled | Workgroup stages tiles of bodies in `var<workgroup>` memory, then reuses them | `__shared__` + `__syncthreads()` |
| GPU · Subgroup shuffle | Each lane holds one body in a register; `subgroupShuffle` broadcasts it to the warp | `__shfl_sync` |
| GPU · Naive | One thread per body, all reads from VRAM | baseline kernel |
| CPU · Direct sum | Bodies split into slices across Web Worker threads | one block per core |
| CPU · Barnes–Hut | Every thread builds a replicated octree and walks it for its own slice | (the repo's BH, in 3-D) |

GPU-programming features:

- **Live telemetry.** Kernel time comes from GPU hardware timestamp queries when available. The panel also shows interactions/s, GFLOP/s (20 FLOPs per interaction) and a step-time sparkline.
- **Parallel-architecture view.** An animated diagram of the dispatch grid, how each tile moves from VRAM to shared memory, the warp-shuffle broadcast pattern, or how bodies are split across CPU threads. It also shows VRAM loads per step and arithmetic intensity for the active kernel.
- **Data-decomposition colouring.** Colour each body by its workgroup ID or warp ID to see which threads own which stars. You can also colour by velocity or by force magnitude.
- **Kernel inspector.** Shows the syntax-highlighted WGSL source of the running kernel.
- **Workgroup-size control.** Choose 64, 128 or 256; the kernel is recompiled through WGSL pipeline-overridable constants.
- **Scaling benchmark.** Runs a log–log plot of CPU against GPU from 1K to 64K bodies and reports the speedup.
- **Gravity well.** Shift+drag, or use the ◉ tool, to drop a black hole into the simulation.

The simulation fixes several correctness issues in the original kernels:

- Positions are double-buffered, ping-ponging between `posIn` and `posOut`. The original CUDA direct-sum kernel updated bodies in place while other blocks were still reading them, which is a read-after-write race.
- Barriers sit in uniform control flow. The original called `__syncthreads()` inside `if (i < n)`.
- Integration is symplectic Euler, which conserves energy better than the original explicit Euler.
- The simulation is 3-D in N-body units (G = 1), in float32. It uses `inverseSqrt`, the equivalent of `rsqrtf`.

Scenarios: spiral galaxy, galaxy collision, Plummer globular cluster, binary black-hole disk, cold collapse and the solar system with an asteroid belt.

Keys: `Space` play/pause · `S` step · `R` re-seed · `1`–`5` backend · `B` gravity well · `P` screenshot · `H` hide UI.
