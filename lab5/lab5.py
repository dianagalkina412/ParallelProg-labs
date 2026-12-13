import csv
import matplotlib.pyplot as plt
from collections import defaultdict

def load(fname):
    data = defaultdict(list)
    with open(fname, newline="") as f:
        for row in csv.DictReader(f):
            data[int(row["view"])].append((int(row["threads"]), float(row["speedup"])))
    return data

block = load("mandelbrot_benchmark_block.csv")
inter = load("mandelbrot_benchmark_interleaved.csv")

fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
for ax, view in zip(axes, [1, 2]):
    for data, style, label in [(block, "s--", "block"), (inter, "o-", "interleaved")]:
        pts = sorted(data[view])
        ax.plot([p[0] for p in pts], [p[1] for p in pts], style, label=label)
    ax.axvline(8, color="red", ls=":", lw=1, label="8 физических ядер")
    ax.axvline(12, color="purple", ls=":", lw=1, label="12 логических процессоров")
    ax.plot([1, 16], [1, 16], "--", color="gray", label="Линейный идеал")
    ax.set_title(f"View {view}")
    ax.set_xlabel("Число потоков")
    ax.set_xticks([1, 2, 3, 4, 5, 6, 7, 8, 16])
    ax.grid(True)
    ax.legend()
axes[0].set_ylabel("Ускорение")
plt.tight_layout()
plt.savefig("speedup_both.png", dpi=150)
plt.show()
