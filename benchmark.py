#!/usr/bin/env python3
"""
benchmark.py — Automated Smith-Waterman benchmark
Runs all implementations on all datasets, saves results to results/timings.csv

Usage:
  python3 benchmark.py              # full benchmark (3 trials each)
  python3 benchmark.py --runs 1    # quick single-run pass
  python3 benchmark.py --fast      # skip large dataset for slow impls
"""

import subprocess, statistics, csv, os, sys, time, argparse, shutil

# ── CLI args ──────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser()
parser.add_argument('--runs', type=int, default=3,
                    help='Trials per config (median taken); default 3')
parser.add_argument('--fast', action='store_true',
                    help='Skip large dataset for serial/slow implementations')
args = parser.parse_args()
RUNS = args.runs

# ── Helpers ───────────────────────────────────────────────────────────────
def extract_wall(output):
    """Parse 'Wall-clock time: NNN us' from stdout."""
    for line in output.splitlines():
        if 'Wall-clock time:' in line:
            for tok in line.split():
                try: return int(tok)
                except ValueError: pass
    return None

def run_median(cmd, timeout=600):
    """Run cmd RUNS times; return (median_us, [all_us]) or (None, [])."""
    times = []
    for _ in range(RUNS):
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
            t = extract_wall(r.stdout)
            if t is not None:
                times.append(t)
            else:
                print(f'\n    [no timing found] cmd={" ".join(cmd)}')
                print(f'    stdout: {r.stdout[:200]}')
        except subprocess.TimeoutExpired:
            print(f'\n    TIMEOUT ({timeout}s): {" ".join(cmd)}')
    if not times:
        return None, []
    return int(statistics.median(times)), times

def fmt_ms(us):
    return f'{us/1000:.1f}ms'

# ── Check all binaries exist ──────────────────────────────────────────────
REQUIRED = ['./base', './inter_omp', './intra_ckpt',
            './intra_simd', './hybrid', './bench_parasail',
            './bench_ssw', './bench_seqan']
missing = [b for b in REQUIRED if not os.path.exists(b)]
if missing:
    print('Missing binaries (run build commands from Readme first):')
    for b in missing: print(f'  {b}')
    sys.exit(1)

# ── Experiment matrix ─────────────────────────────────────────────────────
# (label, fn(fasta, threads, K) -> cmd_list, parallel?, skip_large_if_fast?)
IMPLS = [
    ('baseline',   lambda f,t,k: ['./base',           f],              False, True),
    ('inter_omp',  lambda f,t,k: ['./inter_omp',      f, str(t)],      True,  False),
    ('intra_simd', lambda f,t,k: ['./intra_simd',     f],              False, True),
    ('intra_ckpt', lambda f,t,k: ['./intra_ckpt',     f, str(k)],      False, False),
    ('hybrid',     lambda f,t,k: ['./hybrid',         f, str(t), str(k)], True, False),
    ('parasail',   lambda f,t,k: ['./bench_parasail', f],              False, False),
    ('ssw',        lambda f,t,k: ['./bench_ssw',      f],              False, False),
    ('seqan',      lambda f,t,k: ['./bench_seqan',    f],              False, True),
]

DATASETS      = ['small', 'medium', 'large']
THREAD_COUNTS = [1, 2, 4, 8]
K             = 128

# ── Run benchmark ─────────────────────────────────────────────────────────
os.makedirs('results', exist_ok=True)
rows = []
t_total = time.time()

for ds in DATASETS:
    fasta = f'datasets/{ds}.fasta'
    print(f'\n{"═"*58}')
    print(f'  Dataset: {ds:8s}  ({RUNS} trial{"s" if RUNS>1 else ""})')
    print(f'{"═"*58}')

    for label, cmd_fn, is_parallel, skip_large in IMPLS:
        if args.fast and skip_large and ds == 'large':
            print(f'  {label:12s}  [skipped on large with --fast]')
            continue

        thread_list = THREAD_COUNTS if is_parallel else [1]

        for t in thread_list:
            cmd = cmd_fn(fasta, t, K)
            tag = f'{label} T={t}' if is_parallel else label
            print(f'  {tag:20s} ... ', end='', flush=True)

            median_us, all_us = run_median(cmd)
            if median_us is None:
                print('FAILED')
                continue

            trials_str = '  '.join(fmt_ms(x) for x in all_us)
            print(f'{fmt_ms(median_us):>10s}   [{trials_str}]')

            rows.append({
                'impl':    label,
                'dataset': ds,
                'threads': t,
                'K':       K,
                'wall_us': median_us,
            })

# ── Save CSV ──────────────────────────────────────────────────────────────
csv_path = 'results/timings.csv'
with open(csv_path, 'w', newline='') as f:
    writer = csv.DictWriter(f,
        fieldnames=['impl','dataset','threads','K','wall_us'])
    writer.writeheader()
    writer.writerows(rows)

elapsed = time.time() - t_total
print(f'\n{"═"*58}')
print(f'  Benchmark complete in {elapsed:.0f}s')
print(f'  Results → {csv_path}')
print(f'  Run:  python3 plot_results.py')
print(f'{"═"*58}\n')
