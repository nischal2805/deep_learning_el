"""Regenerates every figure in the paper from the measured results in data/*.json."""
import json, math, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
D = lambda f: json.load(open(os.path.join(HERE, "data", f)))
OUT = lambda f: os.path.join(HERE, "figures", f)
plt.rcParams.update({"font.family": "serif", "font.serif": ["STIXGeneral"], "mathtext.fontset": "stix",
                     "font.size": 8, "axes.labelsize": 8, "legend.fontsize": 7, "xtick.labelsize": 7,
                     "ytick.labelsize": 7, "axes.linewidth": 0.6, "lines.linewidth": 1.1, "lines.markersize": 3.2,
                     "savefig.bbox": "tight", "savefig.pad_inches": 0.02})
COL = {"spiral": "#1f77b4", "collision": "#d62728", "plummer": "#2ca02c"}
NAME = {"spiral": "Spiral disk", "collision": "Galaxy collision", "plummer": "Plummer sphere"}
W = 3.45

# E1: error vs theta, and error vs work (Pareto)
e1 = D("res_e1.json")["e1"]
fig, ax = plt.subplots(1, 2, figsize=(W * 2.02, 2.0))
for s in ["spiral", "collision", "plummer"]:
    r = [x for x in e1 if x["scn"] == s]
    th = [x["theta"] for x in r]
    ax[0].semilogy(th, [x["median"] * 100 for x in r], "o-", color=COL[s], label=NAME[s])
    ax[0].semilogy(th, [x["p99"] * 100 for x in r], "s--", color=COL[s], alpha=0.6)
    ax[1].loglog([x["ipb"] for x in r], [x["median"] * 100 for x in r], "o-", color=COL[s], label=NAME[s])
ax[0].set_xlabel(r"opening angle $\theta$"); ax[0].set_ylabel("relative force error (%)")
from matplotlib.lines import Line2D
h1 = ax[0].legend(frameon=False, fontsize=6, loc="lower right")
ax[0].add_artist(h1)
ax[0].legend(handles=[Line2D([], [], color="k", ls="-", marker="o"), Line2D([], [], color="k", ls="--", marker="s", alpha=0.6)],
             labels=["median", "99th percentile"], frameon=False, fontsize=6, loc="upper left")
ax[0].grid(alpha=0.25, which="both")
ax[0].set_title("(a) error vs. $\\theta$, $N=16{,}384$", fontsize=8)
ax[1].set_xlabel("interactions per body"); ax[1].set_ylabel("median relative error (%)")
ax[1].axvline(16384, color="k", ls=":", lw=0.8); ax[1].text(16384 * 0.92, 0.035, "exact\n($N$)", ha="right", fontsize=6.5)
ax[1].legend(frameon=False); ax[1].grid(alpha=0.25, which="both")
ax[1].set_title("(b) accuracy vs. work", fontsize=8)
fig.savefig(OUT("fig_accuracy.pdf")); plt.close(fig)

# E2: interactions/body and tree height vs N
e2 = D("res_e2.json")["e2"]
fig, ax = plt.subplots(1, 2, figsize=(W, 1.75))
for s in ["spiral", "plummer"]:
    r = [x for x in e2 if x["scn"] == s]
    ax[0].semilogx([x["n"] for x in r], [x["ipb"] for x in r], "o-", color=COL[s], label=NAME[s], base=2)
    ax[1].semilogx([x["n"] for x in r], [x["height"] for x in r], "o-", color=COL[s], label=NAME[s], base=2)
r = [x for x in e2 if x["scn"] == "spiral"]
ax[1].semilogx([x["n"] for x in r], [x["bound"] for x in r], "k:", label="bound", base=2)
ax[1].semilogx([x["n"] for x in r], [math.log2(x["n"]) for x in r], color="gray", ls="-.", lw=0.8, label=r"$\log_2 N$", base=2)
ax[0].set_xlabel("$N$"); ax[0].set_ylabel("interactions / body"); ax[0].grid(alpha=0.25)
ax[1].set_xlabel("$N$"); ax[1].set_ylabel("radix-tree height"); ax[1].grid(alpha=0.25)
ax[0].legend(frameon=False, fontsize=6)
h = ax[1].get_legend_handles_labels()
ax[1].set_ylim(0, 62); ax[1].legend(frameon=False, fontsize=5.2, ncol=2, loc="upper left", columnspacing=0.8, handlelength=1.6)
fig.tight_layout(pad=0.3); fig.savefig(OUT("fig_scaling.pdf")); plt.close(fig)

# E3: energy drift
e3 = D("res_e3.json")["e3"]
fig, ax = plt.subplots(figsize=(W, 1.55))
for k, lab, c in [("tiled", "exact (tiled direct sum)", "#1f77b4"), ("bh", r"GPU Barnes–Hut, $\theta=0.6$", "#d62728")]:
    s = e3[k]["series"]
    ax.plot([x[0] for x in s], [x[1] * 1e6 for x in s], "o-", color=c, label=lab)
ax.axhline(0, color="k", lw=0.5)
ax.set_xlabel("time step"); ax.set_ylabel(r"$\Delta E/|E_0|$ ($\times10^{-6}$)")
ax.legend(frameon=False); ax.grid(alpha=0.25)
fig.savefig(OUT("fig_energy.pdf")); plt.close(fig)

# E4: timing on reference device + phase breakdown
e4 = D("res_e4.json")["e4"]
fig, ax = plt.subplots(1, 2, figsize=(W * 2.02, 1.9))
n = [x["n"] for x in e4]
ax[0].loglog(n, [x["tiled"] for x in e4], "o-", color="#1f77b4", label="direct sum, tiled", base=2)
nn = [x["n"] for x in e4 if "naive" in x]
ax[0].loglog(nn, [x["naive"] for x in e4 if "naive" in x], "^-", color="#9467bd", label="direct sum, naive", base=2)
ax[0].loglog(n, [sum(x["phases"]) for x in e4], "s-", color="#d62728", label=r"GPU Barnes–Hut ($\theta=0.6$)", base=2)
ax[0].set_xlabel("$N$"); ax[0].set_ylabel("time per step (ms)"); ax[0].grid(alpha=0.25, which="both")
ax[0].legend(frameon=False); ax[0].set_title("(a) step time, reference device", fontsize=8)
phases = ["bounds", "Morton", "sort", "build", "aggregate", "force"]
pc = ["#8c564b", "#e377c2", "#ff7f0e", "#bcbd22", "#17becf", "#d62728"]
bottom = [0.0] * len(e4)
labels = [f"{x['n'] // 1024}K" for x in e4]
for k, (ph, c) in enumerate(zip(phases, pc)):
    frac = [x["phases"][k] / sum(x["phases"]) * 100 for x in e4]
    ax[1].bar(labels, frac, bottom=bottom, color=c, label=ph, width=0.7)
    bottom = [b + f for b, f in zip(bottom, frac)]
ax[1].set_xlabel("$N$"); ax[1].set_ylabel("share of step time (%)"); ax[1].set_ylim(0, 100)
ax[1].legend(frameon=False, ncol=3, fontsize=6, loc="upper center", bbox_to_anchor=(0.5, 1.32))
ax[1].set_title("(b) Barnes–Hut phase breakdown", fontsize=8, pad=22)
fig.tight_layout(pad=0.3); fig.savefig(OUT("fig_timing.pdf")); plt.close(fig)
print("figures written")
