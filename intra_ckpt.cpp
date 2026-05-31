/*
 * intra_ckpt.cpp — Striped NEON SIMD + Checkpoint-Based Traceback
 *
 * Problem solved:
 *   intra_simd.cpp had a double-fill problem: SIMD discards the H matrix,
 *   so traceback required a full scalar re-fill of the entire n×m matrix.
 *   That made intra_simd SLOWER than baseline overall despite the SIMD speedup.
 *
 * Solution — checkpointing:
 *   During the SIMD fill, save the full pvH column state every K columns.
 *   For traceback, only re-run scalar fill on the K-column blocks the
 *   traceback path actually walks through (not the entire matrix).
 *
 * Complexity:
 *   Scalar re-fill work = n × (alignment columns traversed)
 *                       ≈ n × alignment_length
 *   vs full re-fill      = n × m
 *   Speedup              ≈ m / alignment_length  (≈ 3× for our datasets)
 *
 * Checkpoint memory:
 *   (m / K) checkpoints × (n+1) ints × 4 bytes
 *   medium (K=128): ~93 KB   large (K=128): ~9.4 MB  — both negligible
 *
 * Build:
 *   clang++ -O3 -std=c++17 -march=native intra_ckpt.cpp -o intra_ckpt
 *
 * Run:
 *   ./intra_ckpt datasets/small.fasta  [K]     (K defaults to 128)
 *   ./intra_ckpt datasets/medium.fasta [K]
 *   ./intra_ckpt datasets/large.fasta  [K]
 */

#include <iostream>
#include <fstream>
#include <string>
#include <vector>
#include <array>
#include <algorithm>
#include <chrono>
#include <arm_neon.h>

using namespace std;
using namespace std::chrono;

// ── Scoring constants ──────────────────────────────────────────────────────
static const int16_t SCORE_MATCH    =  2;
static const int16_t SCORE_MISMATCH = -1;
static const int16_t SCORE_GAP      = -1;
static const int16_t NEG_INF        = -16384;
static const int      LANES         =  8;

// ── Data types ─────────────────────────────────────────────────────────────
struct Pair {
    string qid, query;
    string did, database;
};

struct Result {
    string    qid, did;
    int       maxScore;
    int       startQ, startD, endQ, endD;
    long long profileUs;
    long long simdFillUs;
    long long traceUs;       // includes block re-fill + traceback walk
    int       blocksRefilled;
};

// ── Checkpoint: pvH state saved every K columns ────────────────────────────
// prevH[i] = H[i][col-1] — the left boundary for scalar re-fill of this block.
// col = first global column of the block.
struct Checkpoint {
    int         col;
    vector<int> prevH;   // size n+1
};

// ── FASTA parser ───────────────────────────────────────────────────────────
static vector<Pair> parseFasta(const string& fn) {
    ifstream f(fn);
    if (!f) { cerr << "Cannot open " << fn << "\n"; exit(1); }
    vector<string> hdrs, seqs;
    string line, cur;
    while (getline(f, line)) {
        if (line.empty()) continue;
        if (line[0] == '>') { if (!cur.empty()) { seqs.push_back(cur); cur.clear(); } hdrs.push_back(line.substr(1)); }
        else cur += line;
    }
    if (!cur.empty()) seqs.push_back(cur);
    if (hdrs.size() != seqs.size() || hdrs.size() % 2 != 0)
        { cerr << "FASTA error\n"; exit(1); }
    vector<Pair> out;
    for (size_t i = 0; i < hdrs.size(); i += 2)
        out.push_back({hdrs[i], seqs[i], hdrs[i+1], seqs[i+1]});
    return out;
}

// ── Base → index ───────────────────────────────────────────────────────────
static inline int baseIdx(char c) {
    switch (c) {
        case 'A': case 'a': return 0; case 'C': case 'c': return 1;
        case 'G': case 'g': return 2; case 'T': case 't': return 3;
        default: return 4;
    }
}

// ── Query profile (striped) ────────────────────────────────────────────────
struct QueryProfile { int segLen; vector<array<int16x8_t,5>> seg; };

static QueryProfile buildProfile(const string& q) {
    int n = q.size(), segLen = (n + LANES - 1) / LANES;
    QueryProfile p; p.segLen = segLen; p.seg.resize(segLen);
    for (int s = 0; s < segLen; s++)
        for (int b = 0; b < 5; b++) {
            int16_t arr[LANES];
            for (int k = 0; k < LANES; k++) {
                int pos = k * segLen + s;
                arr[k] = (pos < n) ? ((baseIdx(q[pos])==b) ? SCORE_MATCH : SCORE_MISMATCH) : NEG_INF;
            }
            p.seg[s][b] = vld1q_s16(arr);
        }
    return p;
}

// ── Convert striped pvH → linear column ──────────────────────────────────
// Extracts H[i][j] values from NEON striped pvH vectors into a plain int array.
static void pvHToLinear(const vector<int16x8_t>& pvH, int segLen, int n,
                        vector<int>& out) {
    out.assign(n + 1, 0);   // out[0] = 0 (SW boundary row)
    int16_t buf[LANES];
    for (int i = 1; i <= n; i++) {
        int s = (i-1) % segLen;   // segment
        int k = (i-1) / segLen;   // lane
        vst1q_s16(buf, pvH[s]);
        out[i] = max(0, (int)buf[k]);
    }
}

// ── SIMD fill with checkpoint saves ───────────────────────────────────────
// Every K columns, converts pvH to a linear column and pushes a Checkpoint.
// Returns maxScore; sets j_max to the column where the global max was last seen.
static int simdFillCkpt(const QueryProfile& prof, const string& q,
                        const string& d, int K,
                        int& j_max, vector<Checkpoint>& ckpts) {
    int n = q.size(), m = d.size(), segLen = prof.segLen;

    const int16x8_t vZero   = vdupq_n_s16(0);
    const int16x8_t vGap    = vdupq_n_s16(SCORE_GAP);
    const int16x8_t vNegInf = vdupq_n_s16(NEG_INF);
          int16x8_t vMax    = vdupq_n_s16(0);

    vector<int16x8_t> pvH(segLen, vZero);
    ckpts.clear();
    j_max = 0;
    int16_t curMax = 0;

    for (int j = 0; j < m; j++) {

        // Save checkpoint before processing this column
        if (j % K == 0) {
            Checkpoint c;
            c.col = j;
            pvHToLinear(pvH, segLen, n, c.prevH);
            ckpts.push_back(std::move(c));
        }

        int b = baseIdx(d[j]);
        int16x8_t vH_diag = vextq_s16(vZero, pvH[segLen-1], 7);
        int16x8_t vE      = vNegInf;

        for (int s = 0; s < segLen; s++) {
            int16x8_t vLeft = vaddq_s16(pvH[s], vGap);
            int16x8_t vDiag = vaddq_s16(vH_diag, prof.seg[s][b]);
            int16x8_t vH   = vmaxq_s16(vmaxq_s16(vDiag, vE), vLeft);
            vH = vmaxq_s16(vH, vZero);
            vE      = vmaxq_s16(vaddq_s16(vH, vGap), vaddq_s16(vE, vGap));
            vH_diag = pvH[s];
            pvH[s]  = vH;
            vMax    = vmaxq_s16(vMax, vH);
        }

        // Cross-lane E correction (lazy loop — same as intra_simd)
        int16x8_t vE_carry = vextq_s16(vZero, vE, 7);
        int16_t cbuf[LANES]; vst1q_s16(cbuf, vE_carry);
        bool carry = (*max_element(cbuf, cbuf+LANES) > 0);
        while (carry) {
            bool changed = false; int16x8_t vEp = vE_carry;
            for (int s = 0; s < segLen; s++) {
                int16x8_t old = pvH[s], nw = vmaxq_s16(old, vEp);
                if (vmaxvq_u16(vcgtq_s16(nw, old))) { pvH[s] = nw; vMax = vmaxq_s16(vMax, nw); changed = true; }
                vEp = vmaxq_s16(vaddq_s16(pvH[s], vGap), vaddq_s16(vEp, vGap));
            }
            vE_carry = vextq_s16(vZero, vEp, 7);
            vst1q_s16(cbuf, vE_carry);
            carry = changed && (*max_element(cbuf, cbuf+LANES) > 0);
        }

        int16_t buf[LANES]; vst1q_s16(buf, vMax);
        int16_t cm = *max_element(buf, buf+LANES);
        if (cm > curMax) { curMax = cm; j_max = j; }
    }

    int16_t buf[LANES]; vst1q_s16(buf, vMax);
    return (int)*max_element(buf, buf+LANES);
}

// ── Scalar fill for one K-column block ────────────────────────────────────
// Fills H for global columns [j_lo, j_hi-1].
// H is (n+1) × (j_hi-j_lo+1); local column c maps to global column j_lo+c-1.
// Column 0 is pre-loaded from ckpt.prevH (= H[*][j_lo-1]).
static vector<vector<int>> scalarFillBlock(const string& q, const string& d,
                                           int j_lo, int j_hi,
                                           const Checkpoint& ckpt) {
    int n     = q.size();
    int width = j_hi - j_lo + 1;   // local col 0..width-1
    vector<vector<int>> H(n+1, vector<int>(width, 0));

    // Column 0 = H[*][j_lo-1] from checkpoint
    for (int i = 0; i <= n; i++) H[i][0] = ckpt.prevH[i];

    // Fill columns 1..width-1  (= global j_lo..j_hi-1)
    for (int c = 1; c < width; c++) {
        int j = j_lo + c - 1;
        for (int i = 1; i <= n; i++) {
            int s   = (q[i-1] == d[j]) ? SCORE_MATCH : SCORE_MISMATCH;
            H[i][c] = max({0,
                           H[i-1][c-1] + s,
                           H[i-1][c]   + (int)SCORE_GAP,
                           H[i][c-1]   + (int)SCORE_GAP});
        }
    }
    return H;
}

// ── Checkpoint traceback ───────────────────────────────────────────────────
// Starting from (i_max, j_max), walks the traceback path block-by-block.
// Whenever the path exits a block to the left, the previous block is
// re-filled from its checkpoint — never the whole matrix.
static void ckptTraceback(const string& q, const string& d,
                          const vector<Checkpoint>& ckpts,
                          int maxScore, int j_max, int K,
                          int& i_max, int& startQ, int& startD,
                          int& blocksRefilled) {
    int n = q.size(), m = d.size();
    blocksRefilled = 0;

    // ── Step 1: find i_max by scalar-filling the block containing j_max ──
    int ckpt_idx = j_max / K;
    int j_lo     = ckpts[ckpt_idx].col;          // = ckpt_idx * K
    int j_hi     = min(j_lo + K, m);             // exclusive right end
    // We only need up to j_max+1 to find i_max
    int j_hi_first = j_max + 1;

    auto H = scalarFillBlock(q, d, j_lo, j_hi_first, ckpts[ckpt_idx]);
    blocksRefilled++;

    int local_c_max = j_max - j_lo + 1;   // local column of j_max
    i_max = 0;
    for (int i = 1; i <= n; i++) {
        if (H[i][local_c_max] == maxScore) { i_max = i; break; }
    }

    // ── Step 2: walk traceback, reloading blocks as needed ──────────────
    int i = i_max, j = j_max;

    while (i > 0 && j >= 0) {

        // If j has moved outside the current block's left boundary, reload
        while (j < j_lo && ckpt_idx > 0) {
            ckpt_idx--;
            j_lo = ckpts[ckpt_idx].col;
            j_hi = (ckpt_idx + 1 < (int)ckpts.size())
                       ? ckpts[ckpt_idx + 1].col   // = old j_lo
                       : m;
            H = scalarFillBlock(q, d, j_lo, j_hi, ckpts[ckpt_idx]);
            blocksRefilled++;
        }

        int c = j - j_lo + 1;   // local column (≥1 means inside block)
        if (c < 0) break;        // at or before the very start

        int cur = H[i][c];
        if (cur <= 0) break;

        int s = (q[i-1] == d[j]) ? SCORE_MATCH : SCORE_MISMATCH;
        if      (cur == H[i-1][c-1] + s)            { i--; j--; }
        else if (cur == H[i-1][c]   + SCORE_GAP)    { i--;      }
        else                                          {      j--; }
    }

    startQ = i;
    startD = j + 1;   // j was decremented one past the alignment start
}

// ── Per-pair alignment ────────────────────────────────────────────────────
static Result alignPair(const Pair& p, int K) {
    const string& q = p.query;
    const string& d = p.database;

    // 1. Build query profile
    auto t0 = high_resolution_clock::now();
    QueryProfile prof = buildProfile(q);
    auto t1 = high_resolution_clock::now();

    // 2. SIMD fill with checkpoints
    int j_max = 0;
    vector<Checkpoint> ckpts;
    auto t2 = high_resolution_clock::now();
    int maxScore = simdFillCkpt(prof, q, d, K, j_max, ckpts);
    auto t3 = high_resolution_clock::now();

    // 3. Checkpoint traceback (includes block re-fills)
    int i_max = 0, startQ = 0, startD = 0, blocksRefilled = 0;
    auto t4 = high_resolution_clock::now();
    ckptTraceback(q, d, ckpts, maxScore, j_max, K,
                  i_max, startQ, startD, blocksRefilled);
    auto t5 = high_resolution_clock::now();

    Result r;
    r.qid           = p.qid;   r.did      = p.did;
    r.maxScore      = maxScore;
    r.startQ        = startQ;  r.startD   = startD;
    r.endQ          = i_max-1; r.endD     = j_max;
    r.profileUs     = duration_cast<microseconds>(t1-t0).count();
    r.simdFillUs    = duration_cast<microseconds>(t3-t2).count();
    r.traceUs       = duration_cast<microseconds>(t5-t4).count();
    r.blocksRefilled = blocksRefilled;
    return r;
}

// ── Main ──────────────────────────────────────────────────────────────────
int main(int argc, char* argv[]) {
    if (argc < 2) { cerr << "Usage: " << argv[0] << " <dataset.fasta> [K]\n"; return 1; }
    int K = (argc >= 3) ? atoi(argv[2]) : 128;

    vector<Pair> pairs = parseFasta(argv[1]);
    int N = pairs.size();
    cout << "Loaded " << N << " pairs  K=" << K << "\n\n";

    vector<Result> results(N);
    auto wallStart = high_resolution_clock::now();
    for (int k = 0; k < N; k++) results[k] = alignPair(pairs[k], K);
    auto wallEnd   = high_resolution_clock::now();
    long long wallUs = duration_cast<microseconds>(wallEnd - wallStart).count();

    // Per-pair summary (first 5)
    cout << "--- Per-pair results (first 5) ---\n";
    for (int k = 0; k < min(N,5); k++) {
        const Result& r = results[k];
        cout << r.qid << " vs " << r.did
             << "  score=" << r.maxScore
             << "  Q[" << r.startQ << ".." << r.endQ << "]"
             << "  D[" << r.startD << ".." << r.endD << "]"
             << "  simd=" << r.simdFillUs << "us"
             << "  trace=" << r.traceUs << "us"
             << "  blocks=" << r.blocksRefilled << "\n";
    }

    long long totSIMD = 0, totTrace = 0, totProfile = 0;
    int totBlocks = 0;
    for (const auto& r : results) {
        totProfile += r.profileUs;
        totSIMD    += r.simdFillUs;
        totTrace   += r.traceUs;
        totBlocks  += r.blocksRefilled;
    }

    cout << "\n--- Timing Summary (SIMD + Checkpoint Traceback) ---\n";
    cout << "Pairs:              " << N          << "\n";
    cout << "K (block width):    " << K          << "\n";
    cout << "Wall-clock time:    " << wallUs     << " us\n";
    cout << "  Profile build:    " << totProfile << " us\n";
    cout << "  SIMD fill:        " << totSIMD    << " us\n";
    cout << "  Traceback (ckpt): " << totTrace   << " us\n";
    cout << "  Blocks re-filled: " << totBlocks  << "\n";
    cout << "Total serial work:  " << totProfile+totSIMD+totTrace << " us\n";

    return 0;
}
