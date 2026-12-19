"""Generate the paper figure from the paired ablation and the native query sweep."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from analyze import BASE, read_csv

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.spines.left": False, "axes.spines.bottom": False,
                     "text.color": "#172C42", "axes.labelcolor": "#263B50",
                     "xtick.color": "#263B50", "ytick.color": "#263B50",
                     "svg.hashsalt": "scout-mpc"})
native = read_csv(BASE / "query_summary.csv")
effects = read_csv(BASE / "overlap_effects.csv")
fig, (a, b) = plt.subplots(1, 2, figsize=(9.25, 3.55), gridspec_kw={"width_ratios": [1.1, 1]})
fig.subplots_adjust(left=.072, right=.969, bottom=.245, top=.81, wspace=.39)
green, purple = "#007568", "#6447A1"
a.set_title("(a)  Distance and gradient computation", loc="left", fontsize=10.5, weight="bold", pad=15)
b.set_title("(b)  Savings from CPU–GPU overlap", loc="left", fontsize=10.5, weight="bold", pad=15)
for backend, label, color, marker, style in [
        ("gjk_epa_cpu", "GJK–EPA CPU", "#C44D19", "^", "-"),
        ("psdf_cpu", "PSDF CPU", "#2860AA", "s", "-"),
        ("cuda_mapped", "PSDF GPU, mapped", purple, "D", "--"),
        ("cuda", "PSDF GPU, copies", green, "o", "-")]:
    rows = [r for r in native if r["mode"] == "replay" and r["backend"] == backend]
    xs = [int(r["k"]) for r in rows]
    ys = [float(r["native_mean_us"]) for r in rows]
    a.plot(xs, ys, lw=1.7, color=color, marker=marker, ls=style, ms=4.5, mec="white", mew=.5, label=label)
a.set(xlim=(3,52), ylim=(0,56), xticks=xs, xlabel="Detected clusters used", ylabel="Native time per horizon (µs)")
a.grid(axis="y", color="#E1E7ED", lw=.7)
a.legend(loc="upper left", frameon=False, fontsize=8, borderpad=0, handlelength=1.8)
b.set(xlim=(0,15), ylim=(-.66,1.65), yticks=[0,1], yticklabels=["Full MPC\nsolve", "Query +\nbounds"],
      xticks=[0,3,6,9,12,15], xlabel="Reduction vs. serial execution (%)")
b.grid(axis="x", color="#E1E7ED", lw=.7)
for backend, label, color, marker, dy in [("cuda", "Copies", green, "o", .18), ("mapped", "Mapped", purple, "D", -.18)]:
    for i, metric in enumerate(("solve", "stage")):
        row, = [r for r in effects if r["source"]=="replay" and r["baseline"]==backend+"_serial"
                and r["variant"] == backend+"_overlap" and r["metric"] == metric]
        mean, lo, hi = [float(row["reduction_pct" + s]) for s in ("", "_95_low", "_95_high")]
        b.errorbar(mean, i+dy, xerr=[[mean-lo],[hi-mean]], fmt=marker, color=color,
                   elinewidth=1.6, capsize=3, ms=5.5, label=label if not i else None)
        b.text(hi+.32, i+dy, f"{mean:.1f}%", va="center", color=color, fontsize=8.5, weight="bold")
b.legend(loc="lower right", frameon=False, fontsize=8, borderpad=.1, handlelength=1.2)
for ax in (a, b):
    ax.tick_params(length=0, pad=5)
    ax.set_axisbelow(True)
fig.text(.5,.035, "16 poses per horizon.  (a) CPU loop or CUDA kernel, 3 passes.  (b) 50 clusters, 95% paired bootstrap intervals over 16 passes.",
         ha="center", fontsize=8, color="#41576B")
fig.savefig(BASE/"overlap.png", dpi=300)
fig.savefig(BASE/"overlap.svg", metadata={"Date": None})
