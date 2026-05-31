#!/usr/bin/env python3
"""
plot_results.py — Generate presentation charts from benchmark CSV
Reads  results/timings.csv  (produced by benchmark.py)
Writes results/fig1_comparison.png
       results/fig2_scaling.png
       results/fig3_ablation.png
       results/fig4_roofline.png

Usage:
  python3 plot_results.py
"""

import csv, os, math
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D

# ── Style ─────────────────────────────────────────────────────────────────
plt.rcParams.update({
    'font.family':      'DejaVu Sans',
    'font.size':        11,
    'axes.titlesize':   13,
    'axes.titleweight': 'bold',
    'axes.labelsize':   11,
    'axes.spines.top':  False,
    'axes.spines.right':False,
    'figure.dpi':       150,
    'savefig.dpi':      150,
    'savefig.bbox':     'tight',
})

PALETTE = {
    'baseline':   '#4e79a7',
    'inter_omp':  '#f28e2b',
    'intra_simd': '#e15759',
    'intra_ckpt': '#76b7b2',
    'hybrid':     '#59a14f',
    'parasail':   '#b07aa1',
    'ssw':        '#e05c2e',
    'seqan':      '#8c564b',
}

os.makedirs('results', exist_ok=True)

# ── Load CSV ──────────────────────────────────────────────────────────────
rows = []
csv_path = 'results/timings.csv'
if not os.path.exists(csv_path):
    print(f'ERROR: {csv_path} not found. Run  python3 benchmark.py  first.')
    raise SystemExit(1)

with open(csv_path) as f:
    for r in csv.DictReader(f):
        r['threads']  = int(r['threads'])
        r['K']        = int(r['K'])
        r['wall_us']  = int(r['wall_us'])
        r['wall_ms']  = r['wall_us'] / 1000
        rows.append(r)

def get(impl, ds, threads=None):
    """Return wall_ms for (impl, dataset[, threads])."""
    for r in rows:
        if r['impl'] == impl and r['dataset'] == ds:
            if threads is None or r['threads'] == threads:
                return r['wall_ms']
    return None

DATASETS = ['small', 'medium', 'large']
DS_LABELS = {'small': 'Small\n(100 pairs, 100 bp)',
             'medium':'Medium\n(50 pairs, 1000 bp)',
             'large': 'Large\n(10 pairs, 10000 bp)'}
THREADS_LIST = [1, 2, 4, 8]

# ── Figure 1: Wall-clock comparison ───────────────────────────────────────
print('Generating fig1_comparison.png ...')

SHOW_IMPLS = [
    ('baseline',  'Baseline\n(scalar)',     1),
    ('inter_omp', 'Inter-OMP\n(8 threads)', 8),
    ('intra_ckpt','Intra-SIMD\n+Ckpt',     1),
    ('hybrid',    'Hybrid\n(8 threads)',    8),
    ('parasail',  'Parasail\n(ref)',        1),
    ('ssw',       'SSW\n(ref)',             1),
    ('seqan',     'SeqAn3\n(ref)',          1),
]

fig, ax = plt.subplots(figsize=(14, 5))
n_ds    = len(DATASETS)
n_impl  = len(SHOW_IMPLS)
x       = np.arange(n_ds)
width   = 0.11
offsets = np.linspace(-(n_impl-1)/2, (n_impl-1)/2, n_impl) * width

for idx, (impl, lbl, t) in enumerate(SHOW_IMPLS):
    vals = [get(impl, ds, t) for ds in DATASETS]
    bars = ax.bar(x + offsets[idx], vals, width,
                  label=lbl, color=PALETTE.get(impl, '#888888'),
                  alpha=0.88, zorder=3)
    for bar, v in zip(bars, vals):
        if v is not None and v < 5000:
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() * 1.03,
                    f'{v:.0f}' if v < 1000 else f'{v/1000:.1f}s',
                    ha='center', va='bottom', fontsize=7.5, rotation=45)

ax.set_yscale('log')
ax.set_xticks(x)
ax.set_xticklabels([DS_LABELS[d] for d in DATASETS])
ax.set_ylabel('Wall-clock time (ms, log scale)')
ax.set_title('Figure 1 — Wall-Clock Time Across All Implementations')
ax.legend(loc='upper left', fontsize=9, ncol=5,
          bbox_to_anchor=(0, 1.02), frameon=False)
ax.yaxis.grid(True, linestyle='--', alpha=0.5, zorder=0)
ax.set_axisbelow(True)
plt.tight_layout()
plt.savefig('results/fig1_comparison.png')
plt.close()

# ── Figure 2: Speedup over baseline (grouped by dataset) ─────────────────
print('Generating fig2_speedup.png ...')

fig, axes = plt.subplots(1, 3, figsize=(13, 5), sharey=False)

for ax, ds in zip(axes, DATASETS):
    base = get('baseline', ds, 1)
    if base is None:
        ax.set_title(f'{ds} (no data)')
        continue

    labels, speedups, colors = [], [], []
    for impl, lbl, t in SHOW_IMPLS:
        v = get(impl, ds, t)
        if v is not None:
            labels.append(lbl.replace('\n', ' '))
            speedups.append(base / v)
            colors.append(PALETTE.get(impl, '#888888'))

    bars = ax.bar(range(len(labels)), speedups, color=colors, alpha=0.88, zorder=3)
    for bar, sp in zip(bars, speedups):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.05,
                f'{sp:.1f}×', ha='center', va='bottom', fontsize=9, fontweight='bold')

    ax.axhline(1.0, color='gray', linewidth=1, linestyle='--', zorder=2)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=25, ha='right', fontsize=8.5)
    ax.set_ylabel('Speedup over baseline' if ds == 'small' else '')
    ax.set_title(f'{DS_LABELS[ds]}')
    ax.yaxis.grid(True, linestyle='--', alpha=0.4, zorder=0)
    ax.set_axisbelow(True)
    ax.set_ylim(bottom=0)

fig.suptitle('Figure 2 — Speedup over Sequential Baseline', fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig('results/fig2_speedup.png')
plt.close()

# ── Figure 3: Thread scaling (hybrid) ─────────────────────────────────────
print('Generating fig3_scaling.png ...')

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

ds_colors = {'medium': '#59a14f', 'large': '#4e79a7'}
markers   = {'medium': 'o',       'large': 's'}

# Left: wall-clock vs threads
for ds in ['medium', 'large']:
    vals = [get('hybrid', ds, t) for t in THREADS_LIST]
    if any(v is None for v in vals): continue
    ax1.plot(THREADS_LIST, vals, marker=markers[ds], color=ds_colors[ds],
             linewidth=2, markersize=7, label=f'Hybrid — {ds}')
    for t, v in zip(THREADS_LIST, vals):
        ax1.annotate(f'{v:.0f}ms', (t, v), textcoords='offset points',
                     xytext=(4, 4), fontsize=8)

ax1.set_xlabel('Threads')
ax1.set_ylabel('Wall-clock time (ms)')
ax1.set_title('Wall-Clock vs Thread Count')
ax1.set_xticks(THREADS_LIST)
ax1.legend(frameon=False)
ax1.yaxis.grid(True, linestyle='--', alpha=0.4)
ax1.set_axisbelow(True)

# Right: speedup vs threads
ax2.plot(THREADS_LIST, THREADS_LIST, 'k--', linewidth=1.2,
         label='Ideal linear speedup', alpha=0.6)

for ds in ['medium', 'large']:
    base1 = get('hybrid', ds, 1)
    if base1 is None: continue
    speedups = [base1 / get('hybrid', ds, t) for t in THREADS_LIST
                if get('hybrid', ds, t) is not None]
    ts       = [t for t in THREADS_LIST if get('hybrid', ds, t) is not None]
    ax2.plot(ts, speedups, marker=markers[ds], color=ds_colors[ds],
             linewidth=2, markersize=7, label=f'Hybrid — {ds}')
    # efficiency annotation at T=8
    if len(speedups) == len(THREADS_LIST):
        eff = speedups[-1] / THREADS_LIST[-1] * 100
        ax2.annotate(f'{eff:.0f}% eff.', (ts[-1], speedups[-1]),
                     textcoords='offset points', xytext=(4, -12), fontsize=8,
                     color=ds_colors[ds])

ax2.set_xlabel('Threads')
ax2.set_ylabel('Speedup over 1-thread')
ax2.set_title('Speedup & Efficiency vs Thread Count')
ax2.set_xticks(THREADS_LIST)
ax2.legend(frameon=False, loc='upper left')
ax2.yaxis.grid(True, linestyle='--', alpha=0.4)
ax2.set_axisbelow(True)

fig.suptitle('Figure 3 — Thread Scaling (Hybrid: OpenMP + NEON SIMD + Affine Gap)',
             fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig('results/fig3_scaling.png')
plt.close()

# ── Figure 4: Ablation study (medium dataset) ─────────────────────────────
print('Generating fig4_ablation.png ...')

ABLATION_STEPS = [
    ('baseline',   'Baseline\n(scalar)',            1),
    ('inter_omp',  '+OpenMP\n(8T, scalar)',          8),
    ('intra_ckpt', '+NEON SIMD\n+Ckpt (1T)',        1),
    ('hybrid',     '+OpenMP\n+SIMD+Affine\n(8T)',   8),
]

ds = 'medium'
base_ms = get('baseline', ds, 1)

labels, speedups, colors_ab = [], [], []
ab_colors = ['#4e79a7', '#f28e2b', '#76b7b2', '#59a14f']

for (impl, lbl, t), col in zip(ABLATION_STEPS, ab_colors):
    v = get(impl, ds, t)
    if v is None: continue
    labels.append(lbl)
    speedups.append(base_ms / v)
    colors_ab.append(col)

fig, ax = plt.subplots(figsize=(8, 5))
bars = ax.bar(range(len(labels)), speedups, color=colors_ab, alpha=0.88,
              width=0.55, zorder=3)

for bar, sp in zip(bars, speedups):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.05,
            f'{sp:.2f}×', ha='center', va='bottom', fontsize=11, fontweight='bold')

ax.axhline(1.0, color='gray', linewidth=1.2, linestyle='--', zorder=2,
           label='Baseline (1×)')
ax.set_xticks(range(len(labels)))
ax.set_xticklabels(labels, fontsize=10)
ax.set_ylabel('Speedup over sequential baseline')
ax.set_title(f'Figure 4 — Ablation Study: Cumulative Speedup (Medium dataset)')
ax.yaxis.grid(True, linestyle='--', alpha=0.4, zorder=0)
ax.set_axisbelow(True)
ax.set_ylim(bottom=0)
ax.legend(frameon=False)

# Draw arrows showing incremental gains
for i in range(1, len(speedups)):
    gain = speedups[i] / speedups[i-1]
    mid_x = i - 0.25
    ax.annotate('', xy=(i, speedups[i]*0.85), xytext=(i-0.45, speedups[i-1]*1.05),
                arrowprops=dict(arrowstyle='->', color='#333333', lw=1.2))
    ax.text(i - 0.22, (speedups[i]+speedups[i-1])/2 * 1.02,
            f'+{gain:.1f}×', fontsize=8.5, color='#333333', style='italic')

plt.tight_layout()
plt.savefig('results/fig4_ablation.png')
plt.close()

# ── Figure 5: Roofline Diagram ────────────────────────────────────────────
print('Generating fig5_roofline.png ...')

# Apple M4 hardware limits
PEAK_INT16_GOPS = 282.0   # GOps/s  (4 P-cores × 4.4GHz × 8 lanes × 2 pipes)
MEM_BW_GBS      = 87.3   # GB/s    (M4 spec)
RIDGE_INT16      = PEAK_INT16_GOPS / MEM_BW_GBS   # ops/byte

# Dataset cell counts
CELLS = {
    'small':  100  * 100   * 300,
    'medium': 50   * 1000  * 3000,
    'large':  10   * 10000 * 30000,
}

# Ops per cell estimates
OPS_SCALAR = 5   # 2 add + 3 max (linear gap)
OPS_AFFINE  = 8  # 4 add + 4 max (affine gap, E+F)

# Arithmetic intensity estimates (ops/byte read from DRAM)
# Scalar: reads 3 H cells (int32) + writes 1 = 16B; 5 ops → AI=0.31
# SIMD:   pvH stays in L1 (19KB); main traffic = profile reads (16B/col)
#         effective DRAM traffic ≈ n*m*2B (pvH writes to checkpoints)
#         Rough AI ≈ 1.0 (pvH register reuse)
AI = {
    'baseline':   0.31,
    'inter_omp':  0.31,   # same kernel, just parallel
    'intra_ckpt': 0.90,   # SIMD, pvH in L1
    'hybrid':     0.90,   # same SIMD kernel + OMP
    'parasail':   1.40,   # int16 SIMD, more optimised profile loads
    'ssw':        1.40,   # int16 SIMD striped (same class as parasail)
    'seqan':      0.50,   # C++ template SIMD, heavier abstraction overhead
}

def compute_gops(impl, ds, threads=1):
    """GOps/s = (total cells × ops/cell) / wall_time_s."""
    v = get(impl, ds, threads)
    if v is None: return None
    cells = CELLS.get(ds, 0)
    ops   = OPS_AFFINE if impl in ('hybrid', 'intra_ckpt', 'parasail', 'ssw', 'seqan') else OPS_SCALAR
    return (cells * ops) / (v / 1000) / 1e9   # v in ms → /1000 → s

fig, ax = plt.subplots(figsize=(9, 6))

# ── Draw roofline ──
ai_range = np.logspace(-2, 2, 500)
mem_roof  = MEM_BW_GBS * ai_range          # memory-bound ceiling
comp_roof = np.full_like(ai_range, PEAK_INT16_GOPS)
roofline  = np.minimum(mem_roof, comp_roof)

ax.loglog(ai_range, mem_roof, 'b-', linewidth=1.5, alpha=0.5,
          label=f'Memory BW ceiling ({MEM_BW_GBS:.0f} GB/s)')
ax.axhline(PEAK_INT16_GOPS, color='r', linewidth=1.5, alpha=0.5,
           label=f'Compute ceiling int16 ({PEAK_INT16_GOPS:.0f} GOps/s)')
ax.loglog(ai_range, roofline, 'k-', linewidth=2.5, alpha=0.8, label='Roofline')
ax.axvline(RIDGE_INT16, color='gray', linewidth=1, linestyle=':',
           label=f'Ridge point ({RIDGE_INT16:.1f} ops/byte)')

# ── Plot implementation points ──
ROOFLINE_IMPLS = [
    ('baseline',   'Baseline (scalar)',      1, 'small',  '#4e79a7', 'o'),
    ('baseline',   'Baseline (scalar)',      1, 'medium', '#4e79a7', 'o'),
    ('baseline',   'Baseline (scalar)',      1, 'large',  '#4e79a7', 'o'),
    ('inter_omp',  'Inter-OMP (8T)',         8, 'medium', '#f28e2b', 's'),
    ('inter_omp',  'Inter-OMP (8T)',         8, 'large',  '#f28e2b', 's'),
    ('intra_ckpt', 'Intra-SIMD+Ckpt (1T)',  1, 'medium', '#76b7b2', '^'),
    ('intra_ckpt', 'Intra-SIMD+Ckpt (1T)',  1, 'large',  '#76b7b2', '^'),
    ('hybrid',     'Hybrid (8T)',            8, 'medium', '#59a14f', 'D'),
    ('hybrid',     'Hybrid (8T)',            8, 'large',  '#59a14f', 'D'),
    ('parasail',   'Parasail (ref, 1T)',     1, 'medium', '#b07aa1', 'P'),
    ('parasail',   'Parasail (ref, 1T)',     1, 'large',  '#b07aa1', 'P'),
    ('ssw',        'SSW (ref, 1T)',          1, 'medium', '#e05c2e', 'p'),
    ('ssw',        'SSW (ref, 1T)',          1, 'large',  '#e05c2e', 'p'),
    ('seqan',      'SeqAn3 (ref, 1T)',       1, 'medium', '#8c564b', 'h'),
    ('seqan',      'SeqAn3 (ref, 1T)',       1, 'large',  '#8c564b', 'h'),
]

plotted_labels = {}
for impl, lbl, t, ds, col, mk in ROOFLINE_IMPLS:
    gops = compute_gops(impl, ds, t)
    ai   = AI.get(impl, 0.3)
    if gops is None: continue

    # Scale AI for parallel: more threads = same AI (shared memory)
    # but effective throughput scales
    label_key = lbl
    legend_lbl = lbl if label_key not in plotted_labels else '_nolegend_'
    plotted_labels[label_key] = True

    ax.scatter(ai, gops, color=col, marker=mk, s=90, zorder=5, label=legend_lbl,
               edgecolors='white', linewidth=0.5)
    ax.annotate(ds, (ai, gops), textcoords='offset points',
                xytext=(5, 3), fontsize=7.5, color=col)

ax.set_xlabel('Arithmetic Intensity (ops / byte)')
ax.set_ylabel('Performance (GOps/s)')
ax.set_title('Figure 5 — Roofline Model: Apple M4\n'
             'Scalar implementations are memory-bound; SIMD approaches the ridge',
             fontsize=11)
ax.legend(loc='upper left', fontsize=8.5, frameon=True, framealpha=0.9)
ax.set_xlim(0.05, 20)
ax.set_ylim(0.01, PEAK_INT16_GOPS * 3)
ax.yaxis.grid(True, linestyle='--', alpha=0.3)
ax.xaxis.grid(True, linestyle='--', alpha=0.3)

plt.tight_layout()
plt.savefig('results/fig5_roofline.png')
plt.close()

# ── Summary table ─────────────────────────────────────────────────────────
print('\n' + '═'*65)
print('  SPEEDUP SUMMARY TABLE (vs baseline, medium dataset)')
print('═'*65)
base_med = get('baseline', 'medium', 1)
if base_med:
    for impl, lbl, t in SHOW_IMPLS:
        v = get(impl, 'medium', t)
        if v:
            sp = base_med / v
            tag = '← OUR BEST' if impl == 'hybrid' else ''
            print(f'  {lbl.replace(chr(10)," "):32s}  {v:8.1f} ms   {sp:5.2f}×  {tag}')

print('\nCharts saved to results/')
print('  fig1_comparison.png  — wall-clock across all implementations')
print('  fig2_speedup.png     — speedup over baseline (3 datasets)')
print('  fig3_scaling.png     — thread scaling + efficiency')
print('  fig4_ablation.png    — incremental contribution of each optimization')
print('  fig5_roofline.png    — roofline model on Apple M4')
