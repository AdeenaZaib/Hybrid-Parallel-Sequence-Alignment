/*
 * intra_simd.cpp — Intra-sequence Smith-Waterman with ARM NEON SIMD
 *
 * Research gap addressed:
 *   Farrar's striped algorithm (SSW Library) was only demonstrated on x86 SSE2.
 *   This ports it to ARM NEON (Apple Silicon) using int16x8_t — 8 DP cells
 *   computed per SIMD instruction.
 *
 * Algorithm (Farrar striped, linear gap):
 *   1. Build query profile: for every segment s and base b, precompute a NEON
 *      vector of MATCH/MISMATCH scores so the inner loop only does loads + arithmetic.
 *   2. SIMD fill (score-only): sweep database columns; for each column sweep
 *      segLen segments. Each segment processes 8 query rows simultaneously.
 *      - E recurrence handles vertical gaps (within column, segment-to-segment).
 *      - Horizontal gap uses pvH (previous column H) directly — no separate F
 *        recurrence needed for linear gap.
 *   3. Scalar traceback: SIMD discards the full H matrix. After SIMD gives us the
 *      max score and its column (j_max), we redo a scalar fill to reconstruct H and
 *      walk back. This matches baseline output exactly.
 *
 * Striped layout:
 *   LANES = 8 (int16x8_t)
 *   segLen = ceil(n / LANES)
 *   Segment s, lane k  →  query position k*segLen + s
 *   Segment 0 holds positions {0, segLen, 2·segLen, …}
 *   Segment 1 holds positions {1, segLen+1, …}  etc.
 *
 * Build:
 *   clang++ -O3 -std=c++17 -march=native intra_simd.cpp -o intra_simd
 *
 * Run:
 *   ./intra_simd datasets/small.fasta
 *   ./intra_simd datasets/medium.fasta
 *   ./intra_simd datasets/large.fasta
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

// ── Scoring constants (int16_t to match NEON vectors) ─────────────────────
static const int16_t SCORE_MATCH    =  2;
static const int16_t SCORE_MISMATCH = -1;
static const int16_t SCORE_GAP      = -1;
// Sentinel for padding lanes and E initialisation.
// Large enough negative that SW floor (max 0) always wins,
// small enough that (NEG_INF + GAP) doesn't overflow int16_t.
static const int16_t NEG_INF        = -16384;

static const int LANES = 8;   // int16x8_t has 8 lanes

// ── Data types (same as baseline / inter_omp) ─────────────────────────────
struct Pair {
    string qid, query;
    string did, database;
};

struct Result {
    string qid, did;
    int    maxScore;
    int    startQ, startD;
    int    endQ,   endD;
    long long profileUs;   // query-profile build time
    long long simdFillUs;  // SIMD score-only fill
    long long scalarFillUs;// scalar fill (needed for traceback)
    long long traceUs;
};

// ── FASTA parser (identical to baseline / inter_omp) ──────────────────────
static vector<Pair> parseFasta(const string& filename) {
    ifstream file(filename);
    if (!file.is_open()) { cerr << "Error: cannot open " << filename << "\n"; exit(1); }

    vector<string> headers, seqs;
    string line, cur;
    while (getline(file, line)) {
        if (line.empty()) continue;
        if (line[0] == '>') {
            if (!cur.empty()) { seqs.push_back(cur); cur.clear(); }
            headers.push_back(line.substr(1));
        } else { cur += line; }
    }
    if (!cur.empty()) seqs.push_back(cur);

    if (headers.size() != seqs.size() || headers.size() % 2 != 0) {
        cerr << "Error: FASTA must have even number of Q/D entries\n"; exit(1);
    }
    vector<Pair> pairs;
    for (size_t i = 0; i < headers.size(); i += 2)
        pairs.push_back({headers[i], seqs[i], headers[i+1], seqs[i+1]});
    return pairs;
}

// ── Base → index mapping ──────────────────────────────────────────────────
static inline int baseIdx(char c) {
    switch (c) {
        case 'A': case 'a': return 0;
        case 'C': case 'c': return 1;
        case 'G': case 'g': return 2;
        case 'T': case 't': return 3;
        default:            return 4;   // N or any ambiguous base
    }
}

// ── Query Profile ─────────────────────────────────────────────────────────
// profile.seg[s][b] is a NEON int16x8_t vector.
// Lane k of that vector holds the substitution score for aligning
// query position (k*segLen + s) against database base b.
// Padding lanes (position >= n) are set to NEG_INF so the SW floor
// clamps their H to 0 and they never affect the running maximum.
struct QueryProfile {
    int segLen;
    vector<array<int16x8_t, 5>> seg;   // seg[segIdx][baseIdx]
};

static QueryProfile buildProfile(const string& q) {
    int n      = (int)q.size();
    int segLen = (n + LANES - 1) / LANES;

    QueryProfile prof;
    prof.segLen = segLen;
    prof.seg.resize(segLen);

    for (int s = 0; s < segLen; s++) {
        for (int b = 0; b < 5; b++) {
            int16_t arr[LANES];
            for (int lane = 0; lane < LANES; lane++) {
                int pos = lane * segLen + s;
                arr[lane] = (pos < n)
                    ? ((baseIdx(q[pos]) == b) ? SCORE_MATCH : SCORE_MISMATCH)
                    : NEG_INF;   // padding
            }
            prof.seg[s][b] = vld1q_s16(arr);
        }
    }
    return prof;
}

// ── SIMD score-only fill ───────────────────────────────────────────────────
// Returns the maximum SW score and sets j_max to the database column where
// it was first achieved (needed to seed the scalar traceback).
//
// Cross-lane E correction (why it's needed):
//   In striped layout segment s, lane k → row i = k*segLen + s.
//   The E recurrence goes segment-to-segment within the SAME lane.
//   But at segment 0, lane k's E should come from lane k-1's last segment —
//   a cross-lane dependency the main sweep misses.  We fix it with a lazy
//   correction loop (analogous to Farrar's lazy-F loop for affine gaps):
//   after each column, the residual vE from the last segment encodes
//   E[(k+1)*segLen][j] for each lane k; shifting it one lane gives the
//   correct carry into lane k+1 at segment 0, which we then propagate.
static int simdFill(const QueryProfile& prof, const string& d, int& j_max) {
    int m      = (int)d.size();
    int segLen = prof.segLen;

    const int16x8_t vZero   = vdupq_n_s16(0);
    const int16x8_t vGap    = vdupq_n_s16(SCORE_GAP);
    const int16x8_t vNegInf = vdupq_n_s16(NEG_INF);
          int16x8_t vMax    = vdupq_n_s16(0);

    // pvH[s] = H values for segment s from the PREVIOUS database column.
    vector<int16x8_t> pvH(segLen, vZero);

    j_max = 0;
    int16_t curMax = 0;

    for (int j = 0; j < m; j++) {
        int b = baseIdx(d[j]);

        // ── Diagonal seed for segment 0 ────────────────────────────────
        // vextq_s16(a, b, n): result = [a[n], …, a[7], b[0], …, b[n-1]]
        // vextq_s16(vZero, pvH[segLen-1], 7)
        //   = [0, pvH[last][0], …, pvH[last][6]]
        // Lane k gets pvH[segLen-1][k-1] = H[(k-1)*segLen+(segLen-1)][j-1]
        // which is exactly the diagonal for row k*segLen (segment 0, lane k). ✓
        int16x8_t vH_diag = vextq_s16(vZero, pvH[segLen - 1], 7);
        int16x8_t vE      = vNegInf;   // E reset each column

        // ── Main segment sweep ─────────────────────────────────────────
        for (int s = 0; s < segLen; s++) {
            int16x8_t vLeft  = vaddq_s16(pvH[s], vGap);        // H[i][j-1]-g
            int16x8_t vDiag  = vaddq_s16(vH_diag, prof.seg[s][b]);
            int16x8_t vH     = vmaxq_s16(vDiag, vE);
            vH = vmaxq_s16(vH, vLeft);
            vH = vmaxq_s16(vH, vZero);                          // SW floor

            // E for next segment:  E[i+1][j] = max(H[i][j]-g, E[i][j]-g)
            vE      = vmaxq_s16(vaddq_s16(vH, vGap), vaddq_s16(vE, vGap));
            vH_diag = pvH[s];   // save OLD pvH[s] before overwrite
            pvH[s]  = vH;
            vMax    = vmaxq_s16(vMax, vH);
        }

        // ── Cross-lane E correction (lazy loop) ───────────────────────
        // After the sweep, vE = E[(k+1)*segLen][j] for each lane k.
        // Shift right by one lane: lane k+1 gets the carry from lane k.
        // [0, vE[0], vE[1], …, vE[6]]
        int16x8_t vE_carry = vextq_s16(vZero, vE, 7);

        // Only enter the loop if any carry is positive (SW floor means
        // negative carries can never improve an H value).
        int16_t cbuf[LANES];
        vst1q_s16(cbuf, vE_carry);
        bool carry_positive = (*max_element(cbuf, cbuf + LANES) > 0);

        while (carry_positive) {
            bool changed     = false;
            int16x8_t vE_pass = vE_carry;

            for (int s = 0; s < segLen; s++) {
                int16x8_t vH_old = pvH[s];
                int16x8_t vH_new = vmaxq_s16(vH_old, vE_pass);

                // Did any lane improve?
                uint16x8_t mask = vcgtq_s16(vH_new, vH_old);
                if (vmaxvq_u16(mask)) {
                    pvH[s] = vH_new;
                    vMax   = vmaxq_s16(vMax, vH_new);
                    changed = true;
                }
                // Propagate carry through this segment
                vE_pass = vmaxq_s16(vaddq_s16(pvH[s], vGap),
                                    vaddq_s16(vE_pass,  vGap));
            }

            // New inter-lane carry for the next iteration
            vE_carry = vextq_s16(vZero, vE_pass, 7);
            vst1q_s16(cbuf, vE_carry);
            carry_positive = changed && (*max_element(cbuf, cbuf + LANES) > 0);
        }

        // Track the column where the running max was last improved
        int16_t buf[LANES];
        vst1q_s16(buf, vMax);
        int16_t colMax = *max_element(buf, buf + LANES);
        if (colMax > curMax) { curMax = colMax; j_max = j; }
    }

    int16_t buf[LANES];
    vst1q_s16(buf, vMax);
    return (int)*max_element(buf, buf + LANES);
}

// ── Scalar fill (for traceback) ───────────────────────────────────────────
// Identical to baseline fill; returns the full H matrix.
static void scalarFill(const string& q, const string& d,
                       vector<vector<int>>& H, int& maxScore, int& maxI, int& maxJ) {
    int n = (int)q.size(), m = (int)d.size();
    H.assign(n + 1, vector<int>(m + 1, 0));
    maxScore = 0; maxI = 0; maxJ = 0;

    for (int i = 1; i <= n; i++) {
        for (int j = 1; j <= m; j++) {
            int s    = (q[i-1] == d[j-1]) ? SCORE_MATCH : SCORE_MISMATCH;
            int val  = max({0, H[i-1][j-1]+s, H[i-1][j]+SCORE_GAP, H[i][j-1]+SCORE_GAP});
            H[i][j]  = val;
            if (val >= maxScore) { maxScore = val; maxI = i; maxJ = j; }
        }
    }
}

// ── Scalar traceback ──────────────────────────────────────────────────────
static void scalarTrace(const string& q, const string& d,
                        const vector<vector<int>>& H,
                        int maxI, int maxJ,
                        int& startQ, int& startD) {
    int i = maxI, j = maxJ;
    while (i > 0 && j > 0 && H[i][j] > 0) {
        int cur = H[i][j];
        int s   = (q[i-1] == d[j-1]) ? SCORE_MATCH : SCORE_MISMATCH;
        if      (cur == H[i-1][j-1] + s)          { i--; j--; }
        else if (cur == H[i-1][j]   + SCORE_GAP)  { i--;      }
        else                                        {      j--; }
    }
    startQ = i; startD = j;
}

// ── Per-pair alignment ────────────────────────────────────────────────────
static Result alignPair(const Pair& p) {
    const string& q = p.query;
    const string& d = p.database;

    // 1. Build query profile
    auto t0 = high_resolution_clock::now();
    QueryProfile prof = buildProfile(q);
    auto t1 = high_resolution_clock::now();

    // 2. SIMD fill (score-only)
    int j_max = 0;
    auto t2 = high_resolution_clock::now();
    int simdScore = simdFill(prof, d, j_max);
    auto t3 = high_resolution_clock::now();

    // 3. Scalar fill (reconstruct H for traceback)
    vector<vector<int>> H;
    int maxScore = 0, maxI = 0, maxJ = 0;
    auto t4 = high_resolution_clock::now();
    scalarFill(q, d, H, maxScore, maxI, maxJ);
    auto t5 = high_resolution_clock::now();

    // 4. Traceback
    int startQ = 0, startD = 0;
    auto t6 = high_resolution_clock::now();
    scalarTrace(q, d, H, maxI, maxJ, startQ, startD);
    auto t7 = high_resolution_clock::now();

    // Sanity check
    if (simdScore != maxScore) {
        cerr << "WARNING: SIMD score (" << simdScore
             << ") != scalar score (" << maxScore << ") for "
             << p.qid << " vs " << p.did << "\n";
    }

    Result r;
    r.qid        = p.qid;
    r.did        = p.did;
    r.maxScore   = maxScore;
    r.startQ     = startQ;  r.startD     = startD;
    r.endQ       = maxI-1;  r.endD       = maxJ-1;
    r.profileUs  = duration_cast<microseconds>(t1 - t0).count();
    r.simdFillUs = duration_cast<microseconds>(t3 - t2).count();
    r.scalarFillUs = duration_cast<microseconds>(t5 - t4).count();
    r.traceUs    = duration_cast<microseconds>(t7 - t6).count();
    return r;
}

// ── Main ──────────────────────────────────────────────────────────────────
int main(int argc, char* argv[]) {
    if (argc < 2) {
        cerr << "Usage: " << argv[0] << " <dataset.fasta>\n";
        return 1;
    }

    vector<Pair> pairs = parseFasta(argv[1]);
    int N = (int)pairs.size();
    cout << "Loaded " << N << " sequence pairs\n\n";

    vector<Result> results(N);
    auto wallStart = high_resolution_clock::now();
    for (int k = 0; k < N; k++)
        results[k] = alignPair(pairs[k]);
    auto wallEnd = high_resolution_clock::now();
    long long wallUs = duration_cast<microseconds>(wallEnd - wallStart).count();

    // Per-pair summary (first 5)
    cout << "--- Per-pair results (first 5) ---\n";
    for (int k = 0; k < min(N, 5); k++) {
        const Result& r = results[k];
        cout << r.qid << " vs " << r.did
             << "  score=" << r.maxScore
             << "  Q[" << r.startQ << ".." << r.endQ << "]"
             << "  D[" << r.startD << ".." << r.endD << "]"
             << "  simdFill=" << r.simdFillUs << "us"
             << "  scalarFill=" << r.scalarFillUs << "us"
             << "  trace=" << r.traceUs << "us\n";
    }

    // Aggregate timing
    long long totProfile   = 0, totSIMD = 0, totScalar = 0, totTrace = 0;
    for (const auto& r : results) {
        totProfile += r.profileUs;
        totSIMD    += r.simdFillUs;
        totScalar  += r.scalarFillUs;
        totTrace   += r.traceUs;
    }
    long long totAll = totProfile + totSIMD + totScalar + totTrace;

    cout << "\n--- Timing Summary (SIMD intra-sequence) ---\n";
    cout << "Pairs:                 " << N         << "\n";
    cout << "Wall-clock time:       " << wallUs    << " us\n";
    cout << "  Profile build:       " << totProfile << " us\n";
    cout << "  SIMD fill (fast):    " << totSIMD   << " us\n";
    cout << "  Scalar fill (trace): " << totScalar << " us\n";
    cout << "  Traceback:           " << totTrace  << " us\n";
    cout << "\n--- SIMD vs Scalar fill speedup ---\n";
    cout << "Sum scalar fill: " << totScalar << " us\n";
    cout << "Sum SIMD fill:   " << totSIMD   << " us\n";
    if (totSIMD > 0)
        cout << "SIMD fill speedup: " << (double)totScalar / totSIMD << "x\n";

    return 0;
}
