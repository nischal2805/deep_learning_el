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


e1 = D("res_e1.json")["e1"]; e2 = D("res_e2.json")["e2"]; e3 = D("res_e3.json")["e3"]
e4 = D("res_e4.json")["e4"]; e5 = D("res_e5.json")["e5"]; e6 = D("res_e6.json")["e6"]
SC = ["spiral", "collision", "plummer"]
from matplotlib.lines import Line2D

def save(fig, name):
    fig.savefig(OUT(name)); plt.close(fig)

# Fig: error vs theta (E1)
fig, ax = plt.subplots(figsize=(W, 2.2))
for s in SC:
    r = [x for x in e1 if x["scn"] == s]; th = [x["theta"] for x in r]
    ax.semilogy(th, [x["median"] * 100 for x in r], "o-", color=COL[s], label=NAME[s])
    ax.semilogy(th, [x["p99"] * 100 for x in r], "s--", color=COL[s], alpha=0.6)
ax.set_xlabel(r"opening angle $\theta$"); ax.set_ylabel("relative force error (%)"); ax.grid(alpha=0.25, which="both")
l1 = ax.legend(frameon=False, loc="lower right"); ax.add_artist(l1)
ax.legend(handles=[Line2D([], [], color="k", marker="o"), Line2D([], [], color="k", ls="--", marker="s", alpha=0.6)],
          labels=["median", "99th percentile"], frameon=False, loc="upper left")
save(fig, "fig_err_theta.pdf")

# Fig: acceptance-criterion ablation, error vs work (E5)
fig, ax = plt.subplots(2, 1, figsize=(W, 3.6), sharex=True)
for k, key in enumerate(["median", "p99"]):
    for s in SC:
        for mac, ls, mk in [(0, "-", "o"), (1, ":", "x")]:
            r = sorted([x for x in e5 if x["scn"] == s and x["mac"] == mac], key=lambda x: x["ipb"])
            ax[k].loglog([x["ipb"] for x in r], [x[key] * 100 for x in r], ls=ls, marker=mk, color=COL[s])
    ax[k].set_ylabel(("median" if key == "median" else "99th pct.") + " error (%)"); ax[k].grid(alpha=0.25, which="both")
ax[1].set_xlabel("interactions per body (work)")
fig.legend(handles=[Line2D([], [], color=COL[s], lw=2) for s in SC] + [Line2D([], [], color="k", marker="o"), Line2D([], [], color="k", ls=":", marker="x")],
           labels=[NAME[s] for s in SC] + [r"offset-corrected $d>l/\theta+\delta$", r"classic $d>l/\theta$"], frameon=False, fontsize=6, ncol=3,
           loc="lower center", bbox_to_anchor=(0.5, 0.995), columnspacing=0.9, handlelength=1.6)
fig.tight_layout(pad=0.3); save(fig, "fig_mac.pdf")

# Fig: work and tree height vs N (E2)
fig, ax = plt.subplots(1, 2, figsize=(W, 1.75))
for s in ["spiral", "plummer"]:
    r = [x for x in e2 if x["scn"] == s]
    ax[0].semilogx([x["n"] for x in r], [x["ipb"] for x in r], "o-", color=COL[s], label=NAME[s], base=2)
    ax[1].semilogx([x["n"] for x in r], [x["height"] + 1 for x in r], "o-", color=COL[s], base=2)  # root stamp = height - 1
r = [x for x in e2 if x["scn"] == "spiral"]
ax[1].semilogx([x["n"] for x in r], [x["bound"] for x in r], "k:", label="bound $H$", base=2)
ax[1].semilogx([x["n"] for x in r], [math.log2(x["n"]) for x in r], color="gray", ls="-.", lw=0.8, label=r"$\log_2 N$", base=2)
ax[0].set_xlabel("$N$"); ax[0].set_ylabel("interactions / body"); ax[0].grid(alpha=0.25); ax[0].legend(frameon=False, fontsize=6)
ax[1].set_xlabel("$N$"); ax[1].set_ylabel("radix-tree height"); ax[1].grid(alpha=0.25); ax[1].set_ylim(0, 62)
ax[1].legend(frameon=False, fontsize=6, loc="upper left")
fig.tight_layout(pad=0.3); save(fig, "fig_scaling.pdf")

# Fig: energy (E3)
fig, ax = plt.subplots(figsize=(W, 1.55))
for k, lab, c in [("tiled", "exact (tiled direct sum)", "#1f77b4"), ("bh", r"GPU Barnes–Hut, $\theta=0.6$", "#d62728")]:
    sr = e3[k]["series"]; ax.plot([x[0] for x in sr], [x[1] * 1e6 for x in sr], "o-", color=c, label=lab)
ax.axhline(0, color="k", lw=0.5); ax.set_xlabel("time step"); ax.set_ylabel(r"$\Delta E/|E_0|$ ($\times10^{-6}$)")
ax.legend(frameon=False); ax.grid(alpha=0.25); save(fig, "fig_energy.pdf")

# Fig: step time vs N (E4)
fig, ax = plt.subplots(figsize=(W, 2.0))
n = [x["n"] for x in e4]
ax.loglog(n, [x["tiled"] for x in e4], "o-", color="#1f77b4", label="direct sum, tiled", base=2)
ax.loglog([x["n"] for x in e4 if "naive" in x], [x["naive"] for x in e4 if "naive" in x], "^-", color="#9467bd", label="direct sum, naive", base=2)
ax.loglog(n, [sum(x["phases"]) for x in e4], "s-", color="#d62728", label=r"GPU Barnes–Hut ($\theta=0.6$)", base=2)
ref = [e4[0]["tiled"] * (x / n[0]) ** 2 for x in n]
ax.loglog(n, ref, color="gray", ls=":", lw=0.8, label=r"$\propto N^2$", base=2)
ax.set_xlabel("$N$"); ax.set_ylabel("kernel time per step (ms)"); ax.grid(alpha=0.25, which="both"); ax.legend(frameon=False)
save(fig, "fig_time.pdf")

# Fig: phase breakdown (E4)
fig, ax = plt.subplots(figsize=(W, 1.9))
phases = ["bounds", "Morton", "sort", "build", "aggregate", "traverse"]
pc = ["#8c564b", "#e377c2", "#ff7f0e", "#bcbd22", "#17becf", "#d62728"]
bottom = [0.0] * len(e4); labels = [f"{x['n'] // 1024}K" for x in e4]
for k, (ph, c) in enumerate(zip(phases, pc)):
    frac = [x["phases"][k] / sum(x["phases"]) * 100 for x in e4]
    ax.bar(labels, frac, bottom=bottom, color=c, label=ph, width=0.7); bottom = [b + f for b, f in zip(bottom, frac)]
ax.set_xlabel("$N$"); ax.set_ylabel("share of step time (%)"); ax.set_ylim(0, 100)
ax.legend(frameon=False, ncol=6, fontsize=5.6, loc="lower center", bbox_to_anchor=(0.5, 1.0), columnspacing=0.7, handlelength=1.0)
save(fig, "fig_phases.pdf")
print("figures written")
