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
| **GPU · Barnes–Hut** | Morton sort + Karras parallel radix tree + Z-ordered traversal, O(N log N), fully on GPU | the repo's CUDA BH, redesigned (see below) |
| CPU · Direct sum | Bodies split into slices across Web Worker threads | one block per core |
| CPU · Barnes–Hut | Every thread builds a replicated octree and walks it for its own slice | (the repo's BH, in 3-D) |

GPU-programming features:

- **Live telemetry.** Kernel time comes from GPU hardware timestamp queries when available. The panel also shows interactions/s, GFLOP/s (20 FLOPs per interaction) and a step-time sparkline.
- **Parallel-architecture view.** An animated diagram of the dispatch grid, how each tile moves from VRAM to shared memory, the warp-shuffle broadcast pattern, or how bodies are split across CPU threads. It also shows VRAM loads per step and arithmetic intensity for the active kernel.
- **Data-decomposition colouring.** Colour each body by its workgroup ID or warp ID to see which threads own which stars. You can also colour by velocity or by force magnitude.
- **Kernel inspector.** Shows the syntax-highlighted WGSL source of the running kernel.
- **Workgroup-size control.** Choose 64, 128 or 256; the kernel is recompiled through WGSL pipeline-overridable constants.
- **Scaling benchmark.** Runs a log–log plot of CPU against GPU from 1K to 256K bodies and reports the speedup.
- **Gravity well.** Shift+drag, or use the ◉ tool, to drop a black hole into the simulation.

The simulation fixes several correctness issues in the original kernels:

- Positions are double-buffered, ping-ponging between `posIn` and `posOut`. The original CUDA direct-sum kernel updated bodies in place while other blocks were still reading them, which is a read-after-write race.
- Barriers sit in uniform control flow. The original called `__syncthreads()` inside `if (i < n)`.
- Integration is the same semi-implicit (symplectic) Euler as the original: velocity first, then position.
- The simulation is 3-D in N-body units (G = 1), in float32. It uses `inverseSqrt`, the equivalent of `rsqrtf`.

Scenarios: spiral galaxy, galaxy collision, Plummer globular cluster, binary black-hole disk, cold collapse and the solar system with an asteroid belt.

Keys: `Space` play/pause · `S` step · `R` re-seed · `1`–`6` backend · `B` gravity well · `P` screenshot · `H` hide UI.

## GPU Barnes–Hut: method

The original CUDA Barnes–Hut builds its quadtree **top-down with dynamic parallelism**: kernels launch child kernels per
quadrant, and there's a lock-based bounding box. WebGPU has neither dynamic parallelism nor forward-progress guarantees
for spin locks, so `js/bh.js` uses a **bottom-up, lock-free linear-BVH design**. Every step runs six phases, each timed
separately with GPU timestamp queries:

1. **Bounds.** A workgroup tree reduction, then one `atomicMin`/`atomicMax` per workgroup on order-preserving float→uint keys.
2. **Morton codes.** A 30-bit Z-order key per body: 10 bits per axis, normalised to the box.
3. **Bitonic sort** of (key, index). Every stage with compare distance ≤ 256 runs in workgroup memory (512-element
   blocks). Only distances ≥ 512 touch VRAM, so N = 256K needs 45 VRAM passes plus 10 in workgroup memory, instead of 171.
4. **Karras (2012) radix tree.** Every internal node finds its key range and split point *independently*, by binary
   search on longest common prefixes (`countLeadingZeros`). The build is O(N), with no recursion and no
   synchronisation. Duplicate keys are tie-broken by index, which bounds the height at ≤ 33 + log₂N.
5. **Bottom-up aggregation** of mass, centre of mass and AABB. It is *level-synchronous*: in pass *p*, a node reduces
   only when both children finished in an earlier pass. Every non-atomic read therefore sees data from a previous
   dispatch. This makes it race-free under WGSL's memory model, unlike the "second thread to arrive" scheme, which
   relies on `__threadfence` and has no portable equivalent.
6. **Traversal.** Thread *t* takes the *t*-th body along the Z-order curve, so a workgroup covers a compact patch of
   space and its threads take nearly the same path through the tree. Memory accesses stay coherent and divergence is
   low. Colour mode "workgroup ID" makes this visible. A per-thread stack holds at most 64 entries. Cells use Barnes'
   (1994) offset criterion *d > l/θ + δ*, where δ = |COM − cell centre|, and a body's own cell is never approximated.

### Validation (exact vs tree forces, same snapshot, ε = 0.08)

These are per-body relative force errors from the GPU tree code against the exact O(N²) tiled kernel. Error is independent
of hardware; timings are not, so measure those on your own GPU with the benchmark.

| Scenario (N) | θ = 0.05 median | θ = 0.3 median / p99 | θ = 0.6 median / p99 | θ = 1.0 median / p99 | Interactions/body at θ = 0.6 |
|---|---|---|---|---|---|
| Spiral (4,096) | 0.002 % | 0.13 % / 0.32 % | 0.49 % / 1.37 % | 1.20 % / 3.75 % | 248 |
| Collision (5,000) | 0.001 % | 0.08 % / 0.28 % | 0.32 % / 1.25 % | 0.86 % / 3.29 % | 178 |
| Plummer (3,000) | 0.002 % | 0.16 % / 1.16 % | 0.75 % / 6.30 % | 2.18 % / 17.4 % | 336 |

Error falls monotonically as θ → 0 and converges to the exact result. The root node's mass equals the total mass exactly.
Concentrated systems (Plummer) have the heaviest error tails, the known weakness of monopole-only Barnes–Hut.

### Research tooling in the UI

- **Per-phase GPU profiler.** The pipeline bar in "Parallel architecture" is scaled by measured time per phase.
- **Force-accuracy probe.** One click compares every body's acceleration against the exact kernel.
- **θ sweep.** A Pareto curve of error (median and p99) against step time, with the exact kernel as reference.
- **Scaling benchmark** from 1K to 256K bodies across all six backends, with CSV export of every result plus the adapter name.
- **Live tree overlay.** Draws the GPU's own radix-tree cells, read straight from the node buffer each frame.
- **Morton colour mode.** Shows the space-filling curve that orders the threads.

### Ideas for further work
- Quadrupole moments, to cut the error tail in concentrated systems.
- Refitting the tree instead of rebuilding it every step.
- A radix sort to replace the bitonic sort.
- Subgroup-cooperative traversal, where a warp shares one stack.
