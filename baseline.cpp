#include <iostream>
#include <fstream>
#include <string>
#include <vector>
#include <algorithm>
#include <chrono>

using namespace std;
using namespace std::chrono;

const int MATCH    =  2;
const int MISMATCH = -1;
const int GAP      = -1;

// ── Shared data types (same as inter_omp) ─────────────────────────────────
struct Pair {
    string qid, query;
    string did, database;
};

struct Result {
    string qid, did;
    int    maxScore;
    int    startQ, startD;
    int    endQ,   endD;
    long long fillUs, traceUs;
};

// ── FASTA parser (same format as inter_omp) ────────────────────────────────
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
        cerr << "Error: FASTA must have even number of Q/D pair entries\n";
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

// ── Sequential Smith-Waterman on one pair ──────────────────────────────────
Result alignPair(const Pair& p) {
    const string& q = p.query;
    const string& d = p.database;
    int n = (int)q.size();
    int m = (int)d.size();

    // Fill
    auto fillStart = high_resolution_clock::now();

    vector<vector<int>> H(n+1, vector<int>(m+1, 0));
    int maxScore = 0, maxI = 0, maxJ = 0;

    for (int i = 1; i <= n; i++) {
        for (int j = 1; j <= m; j++) {
            int s    = (q[i-1] == d[j-1]) ? MATCH : MISMATCH;
            int val  = max({0, H[i-1][j-1]+s, H[i-1][j]+GAP, H[i][j-1]+GAP});
            H[i][j]  = val;
            if (val >= maxScore) { maxScore = val; maxI = i; maxJ = j; }
        }
    }

    auto fillEnd = high_resolution_clock::now();

    // Traceback
    auto traceStart = high_resolution_clock::now();

    int i = maxI, j = maxJ;
    while (i > 0 && j > 0 && H[i][j] > 0) {
        int cur = H[i][j];
        int s   = (q[i-1] == d[j-1]) ? MATCH : MISMATCH;
        if      (cur == H[i-1][j-1]+s)   { i--; j--; }
        else if (cur == H[i-1][j]+GAP)   { i--;      }
        else                              {      j--; }
    }

    auto traceEnd = high_resolution_clock::now();

    Result r;
    r.qid     = p.qid;
    r.did     = p.did;
    r.maxScore = maxScore;
    r.startQ  = i;   r.startD  = j;
    r.endQ    = maxI-1; r.endD = maxJ-1;
    r.fillUs  = duration_cast<microseconds>(fillEnd   - fillStart).count();
    r.traceUs = duration_cast<microseconds>(traceEnd  - traceStart).count();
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
             << "  fill=" << r.fillUs << "us"
             << "  trace=" << r.traceUs << "us\n";
    }

    // Aggregate timing
    long long totalFill = 0, totalTrace = 0;
    for (const auto& r : results) { totalFill += r.fillUs; totalTrace += r.traceUs; }
    long long seqTotal = totalFill + totalTrace;

    cout << "\n--- Timing Summary (Sequential Baseline) ---\n";
    cout << "Pairs:           " << N        << "\n";
    cout << "Wall-clock time: " << wallUs   << " us\n";
    cout << "Sum fill time:   " << totalFill  << " us  (" << (100.0*totalFill/seqTotal)  << "%)\n";
    cout << "Sum trace time:  " << totalTrace << " us  (" << (100.0*totalTrace/seqTotal) << "%)\n";
    cout << "Sum serial work: " << seqTotal << " us\n";

    return 0;
}
