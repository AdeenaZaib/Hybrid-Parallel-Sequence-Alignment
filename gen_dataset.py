#!/usr/bin/env python3
"""
Generate benchmark datasets for Smith-Waterman experiments.

Output format (FASTA-like, used by inter_omp and later SIMD variants):
  >Q1
  ATCG...
  >D1
  GCTA...
  >Q2
  ...

Usage:
  python3 gen_dataset.py small   # 100 pairs, ~100 bp each
  python3 gen_dataset.py medium  # 50  pairs, ~1000 bp each
  python3 gen_dataset.py large   # 10  pairs, ~10000 bp each
  python3 gen_dataset.py mixed   # 80 pairs, lengths 50–5000 bp
  python3 gen_dataset.py all     # generate all four
"""

import random
import sys
import os

BASES = "ACGT"

def rand_seq(length):
    return "".join(random.choices(BASES, k=length))

def mutate(seq, rate=0.1):
    """Return a mutated copy of seq (simulates a related database sequence)."""
    return "".join(
        random.choice(BASES) if random.random() < rate else c
        for c in seq
    )

def generate(num_pairs, query_len, db_len_fn, seed=42):
    random.seed(seed)
    pairs = []
    for i in range(1, num_pairs + 1):
        q = rand_seq(query_len)
        db_len = db_len_fn()
        # database is a longer sequence containing a mutated copy of query
        prefix = rand_seq(random.randint(0, db_len // 3))
        suffix = rand_seq(db_len - len(prefix) - query_len)
        d = prefix + mutate(q) + suffix
        pairs.append((f"Q{i}", q, f"D{i}", d))
    return pairs

def write_fasta(pairs, path):
    os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
    with open(path, "w") as f:
        for qid, q, did, d in pairs:
            f.write(f">{qid}\n{q}\n>{did}\n{d}\n")
    print(f"  Wrote {len(pairs)} pairs -> {path}")

DATASETS = {
    "small":  (100, 100,   lambda: 300,                          "datasets/small.fasta"),
    "medium": (50,  1000,  lambda: 3000,                         "datasets/medium.fasta"),
    "large":  (10,  10000, lambda: 30000,                        "datasets/large.fasta"),
    "mixed":  (80,  None,  None,                                 "datasets/mixed.fasta"),
}

def gen_mixed(seed=42):
    random.seed(seed)
    pairs = []
    lengths = [50, 100, 200, 500, 1000, 2000, 5000]
    for i in range(1, 81):
        q_len = random.choice(lengths)
        d_len = q_len * random.randint(2, 4)
        q = rand_seq(q_len)
        prefix = rand_seq(random.randint(0, d_len // 3))
        suffix = rand_seq(max(0, d_len - len(prefix) - q_len))
        d = prefix + mutate(q) + suffix
        pairs.append((f"Q{i}", q, f"D{i}", d))
    return pairs

def main():
    target = sys.argv[1] if len(sys.argv) > 1 else "all"
    targets = list(DATASETS.keys()) if target == "all" else [target]

    for name in targets:
        print(f"Generating '{name}' dataset...")
        if name == "mixed":
            pairs = gen_mixed()
            write_fasta(pairs, DATASETS[name][3])
        else:
            num, qlen, db_fn, path = DATASETS[name]
            pairs = generate(num, qlen, db_fn)
            write_fasta(pairs, path)

    print("Done.")

if __name__ == "__main__":
    main()
