/*
 * bench_bandwidth.cpp — Empirical memory bandwidth measurement
 *
 * Runs three STREAM-style passes on a large array to measure:
 *   Read-only throughput  (GB/s)
 *   Write-only throughput (GB/s)
 *   Copy (read+write)     (GB/s)
 *
 * Used to calibrate the Roofline Model on Apple M4.
 * Expected M4 result: ~90–120 GB/s (unified memory).
 *
 * Build:
 *   clang++ -O3 -std=c++17 -march=native bench_bandwidth.cpp -o bench_bw
 *
 * Run:
 *   ./bench_bw              (default 512 MB array)
 *   ./bench_bw 1024         (1 GB array)
 */

#include <iostream>
#include <vector>
#include <chrono>
#include <numeric>
#include <cstdlib>
#include <cstring>
#include <algorithm>

using namespace std;
using namespace std::chrono;

static long long now_us() {
    return duration_cast<microseconds>(
        high_resolution_clock::now().time_since_epoch()).count();
}

int main(int argc, char* argv[]) {
    // Array size in MB (default 512 MB)
    size_t mb     = (argc >= 2) ? (size_t)atoi(argv[1]) : 512;
    size_t n      = (mb * 1024 * 1024) / sizeof(double);
    size_t bytes  = n * sizeof(double);

    cout << "=== Memory Bandwidth Benchmark (STREAM-style) ===\n";
    cout << "Array size: " << mb << " MB  (" << n << " doubles)\n";
    cout << "Runs per test: 5 (best taken)\n\n";

    // Allocate two arrays
    vector<double> A(n, 1.0), B(n, 2.0);

    const int REPS = 5;
    double best_read = 0, best_write = 0, best_copy = 0;

    // ── Read-only ─────────────────────────────────────────────────────────
    for (int r = 0; r < REPS; r++) {
        volatile double sink = 0.0;
        auto t0 = now_us();
        double s = 0.0;
        for (size_t i = 0; i < n; i++) s += A[i];
        auto t1 = now_us();
        sink = s;  // prevent optimisation
        double bw = (double)bytes / ((t1 - t0) * 1e-6) / 1e9;
        best_read = max(best_read, bw);
    }

    // ── Write-only ────────────────────────────────────────────────────────
    for (int r = 0; r < REPS; r++) {
        auto t0 = now_us();
        for (size_t i = 0; i < n; i++) A[i] = 3.14159;
        auto t1 = now_us();
        double bw = (double)bytes / ((t1 - t0) * 1e-6) / 1e9;
        best_write = max(best_write, bw);
    }

    // ── Copy (read + write) ───────────────────────────────────────────────
    for (int r = 0; r < REPS; r++) {
        auto t0 = now_us();
        memcpy(B.data(), A.data(), bytes);
        auto t1 = now_us();
        // Copy moves 2×bytes (1 read + 1 write)
        double bw = (2.0 * bytes) / ((t1 - t0) * 1e-6) / 1e9;
        best_copy = max(best_copy, bw);
    }

    // ── Roofline context ──────────────────────────────────────────────────
    cout << "Results (best of " << REPS << " runs):\n";
    cout << "  Read  bandwidth: " << best_read  << " GB/s\n";
    cout << "  Write bandwidth: " << best_write << " GB/s\n";
    cout << "  Copy  bandwidth: " << best_copy  << " GB/s\n";
    cout << "\n";
    cout << "Roofline Model (use Copy bandwidth as the ceiling):\n";
    cout << "  Memory BW ceiling:        " << best_copy << " GB/s\n";
    cout << "  Compute ceiling (int16):  ~282 GOps/s  (M4: 4 P-cores × 4.4GHz × 8lanes × 2pipes)\n";
    cout << "  Ridge point (int16):      " << (282.0 / best_copy) << " ops/byte\n";
    cout << "\n";
    cout << "Arithmetic Intensity of our kernels:\n";
    cout << "  Scalar baseline:   ~0.31 ops/byte  → memory-bound\n";
    cout << "  SIMD int16 (ours): ~0.90 ops/byte  → approaching ridge\n";
    cout << "  (Ridge at " << (282.0/best_copy) << " ops/byte — SIMD is "
         << (282.0/best_copy)/0.90 << "× below compute ceiling)\n";

    return 0;
}
