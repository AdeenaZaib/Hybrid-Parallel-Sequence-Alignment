/*
 * inter_omp.cpp — Inter-sequence Smith-Waterman with OpenMP
 *
 * Gap addressed:
 *   - No prior work compared inter- vs intra-sequence approaches on Apple Silicon.
 *   - Length-sorting pre-processing minimises load imbalance across threads.
 *
 * Parallelism model:
 *   - One thread per sequence pair (task-level / inter-sequence).
 *   - Pairs sorted descending by max(query_len, db_len) before dispatch so that
 *     the longest (most expensive) pairs are issued first; dynamic scheduling
 *     fills idle threads with the remaining short pairs.
 *
 * Input: FASTA-like file produced by gen_dataset.py
 *   >Q1
 *   ATCG...
 *   >D1
 *   GCTA...
 *
 * Build:
 *   clang++ -O3 -std=c++17 -fopenmp inter_omp.cpp -o inter_omp
 *   (On Apple Silicon with Homebrew libomp:)
 *   clang++ -O3 -std=c++17 -Xpreprocessor -fopenmp -lomp inter_omp.cpp -o inter_omp
 *
 * Run:
 *   ./inter_omp datasets/small.fasta [num_threads]
 */

#include <iostream>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
#include <algorithm>
#include <chrono>
#include <omp.h>

using namespace std;
using namespace std::chrono;

// ── Scoring constants ──────────────────────────────────────────────────────
static const int MATCH    =  2;
static const int MISMATCH = -1;
static const int GAP      = -1;

// ── Data types ─────────────────────────────────────────────────────────────
struct Pair {
    string qid, query;
    string did, database;
};

struct Result {
    int    pairIndex;
    string qid, did;
    int    maxScore;
    int    startQ, startD;   // 0-indexed start of local alignment
    int    endQ,   endD;     // 0-indexed end   of local alignment
    long long fillUs, traceUs;
};

// ── FASTA parser ──────────────────────────────────────────────────────────
vector<Pair> parseFasta(const string& filename) {
    ifstream file(filename);
    if (!file.is_open()) {
        cerr << "Error: cannot open " << filename << "\n";
        exit(1);
    }

    vector<string> headers, seqs;
    string line, cur;
    while (getline(file, line)) {
        if (line.empty()) continue;
        if (line[0] == '>') {
            if (!cur.empty()) { seqs.push_back(cur); cur.clear(); }
            headers.push_back(line.substr(1));
        } else {
            cur += line;
        }
    }
    if (!cur.empty()) seqs.push_back(cur);

    if (headers.size() != seqs.size() || headers.size() % 2 != 0) {
        cerr << "Error: FASTA must have even number of entries (Q/D pairs)\n";
        exit(1);
    }

    vector<Pair> pairs;
    for (size_t i = 0; i < headers.size(); i += 2) {
        Pair p;
        p.qid      = headers[i];
        p.query    = seqs[i];
        p.did      = headers[i+1];
        p.database = seqs[i+1];
        pairs.push_back(p);
    }
    return pairs;
}

// ── Core SW on a single pair ───────────────────────────────────────────────
Result alignPair(int idx, const Pair& p) {
    const string& q = p.query;
    const string& d = p.database;
    int n = (int)q.size();
    int m = (int)d.size();

    // --- Fill ---
    auto fillStart = high_resolution_clock::now();

    // Two-row rolling allocation to avoid O(nm) memory for large seqs.
    // We still need the full matrix for traceback here; switch to rolling
    // only when we skip traceback (score-only mode for benchmarking).
    vector<vector<int>> H(n+1, vector<int>(m+1, 0));
    int maxScore = 0, maxI = 0, maxJ = 0;

    for (int i = 1; i <= n; i++) {
        for (int j = 1; j <= m; j++) {
            int s    = (q[i-1] == d[j-1]) ? MATCH : MISMATCH;
            int diag = H[i-1][j-1] + s;
            int up   = H[i-1][j]   + GAP;
            int left = H[i][j-1]   + GAP;
            int val  = max({0, diag, up, left});
            H[i][j]  = val;
            if (val >= maxScore) { maxScore = val; maxI = i; maxJ = j; }
        }
    }

    auto fillEnd = high_resolution_clock::now();

    // --- Traceback ---
    auto traceStart = high_resolution_clock::now();

    int i = maxI, j = maxJ;
    while (i > 0 && j > 0 && H[i][j] > 0) {
        int cur = H[i][j];
        int s   = (q[i-1] == d[j-1]) ? MATCH : MISMATCH;
        if      (cur == H[i-1][j-1] + s)   { i--; j--; }
        else if (cur == H[i-1][j]   + GAP) { i--;      }
        else                                {      j--; }
    }

    auto traceEnd = high_resolution_clock::now();

    Result r;
    r.pairIndex = idx;
    r.qid       = p.qid;
    r.did       = p.did;
    r.maxScore  = maxScore;
    r.startQ    = i;        // traceback walked back to here
    r.startD    = j;
    r.endQ      = maxI - 1;
    r.endD      = maxJ - 1;
    r.fillUs    = duration_cast<microseconds>(fillEnd   - fillStart).count();
    r.traceUs   = duration_cast<microseconds>(traceEnd  - traceStart).count();
    return r;
}

// ── Main ──────────────────────────────────────────────────────────────────
int main(int argc, char* argv[]) {
    if (argc < 2) {
        cerr << "Usage: " << argv[0] << " <dataset.fasta> [num_threads]\n";
        return 1;
    }

    int numThreads = omp_get_max_threads();
    if (argc >= 3) numThreads = atoi(argv[2]);
    omp_set_num_threads(numThreads);

    // 1. Parse input
    vector<Pair> pairs = parseFasta(argv[1]);
    int N = (int)pairs.size();
    cout << "Loaded " << N << " sequence pairs\n";
    cout << "Threads: " << numThreads << "\n\n";

    // 2. Length-sorting pre-processing (research gap #1)
    //    Sort descending by max(query_len, db_len) so the longest pairs are
    //    dispatched first. Combined with dynamic scheduling this minimises
    //    the idle tail when the last few threads finish.
    auto wallSort0 = high_resolution_clock::now();
    sort(pairs.begin(), pairs.end(), [](const Pair& a, const Pair& b) {
        return max(a.query.size(), a.database.size()) >
               max(b.query.size(), b.database.size());
    });
    auto wallSort1 = high_resolution_clock::now();

    long long sortUs = duration_cast<microseconds>(wallSort1 - wallSort0).count();
    cout << "Length-sort time: " << sortUs << " us\n\n";

    // 3. Parallel alignment
    vector<Result> results(N);
    auto wallStart = high_resolution_clock::now();

    #pragma omp parallel for schedule(dynamic, 1)
    for (int k = 0; k < N; k++) {
        results[k] = alignPair(k, pairs[k]);
    }

    auto wallEnd = high_resolution_clock::now();
    long long wallUs = duration_cast<microseconds>(wallEnd - wallStart).count();

    // 4. Aggregate timing
    long long totalFill = 0, totalTrace = 0;
    for (const auto& r : results) {
        totalFill  += r.fillUs;
        totalTrace += r.traceUs;
    }

    // 5. Print per-pair summary (first 5 only to avoid flooding stdout)
    cout << "--- Per-pair results (first 5) ---\n";
    int show = min(N, 5);
    for (int k = 0; k < show; k++) {
        const Result& r = results[k];
        cout << r.qid << " vs " << r.did
             << "  score=" << r.maxScore
             << "  Q[" << r.startQ << ".." << r.endQ << "]"
             << "  D[" << r.startD << ".." << r.endD << "]"
             << "  fill=" << r.fillUs << "us"
             << "  trace=" << r.traceUs << "us\n";
    }

    // 6. Overall timing report
    long long seqTotal  = totalFill + totalTrace;   // sum over all pairs (serial work)
    double    fillPct   = 100.0 * totalFill  / seqTotal;
    double    tracePct  = 100.0 * totalTrace / seqTotal;

    cout << "\n--- Timing Summary ---\n";
    cout << "Pairs:              " << N           << "\n";
    cout << "Threads:            " << numThreads  << "\n";
    cout << "Wall-clock time:    " << wallUs      << " us\n";
    cout << "Sum fill time:      " << totalFill   << " us  (" << fillPct  << "%)\n";
    cout << "Sum traceback time: " << totalTrace  << " us  (" << tracePct << "%)\n";
    cout << "Sum serial work:    " << seqTotal    << " us\n";
    cout << "Parallel efficiency: "
         << (100.0 * seqTotal / (numThreads * wallUs)) << "%\n";
    cout << "Speedup vs 1 thread (est.): "
         << (double)seqTotal / wallUs << "x\n";

    return 0;
}
