#include <iostream>
#include <fstream>
#include <string>
#include <vector>
#include <algorithm>
#include <chrono>

using namespace std;
using namespace std::chrono;

const int MATCH    = 2;
const int MISMATCH = -1;
const int GAP      = -1;

struct SequenceData {
    string query;
    string database;
};

int max4(int a, int b, int c, int d) {
    return max(max(a, b), max(c, d));
}

// Reads single-pair format:  Q: <seq>  /  D: <seq>  (e.g. D1.txt)
SequenceData parseInput(const string& filename) {
    ifstream file(filename.c_str());
    if (!file.is_open()) {
        cerr << "Error: Could not open " << filename << endl;
        exit(1);
    }

    SequenceData data;
    string line;
    while (getline(file, line)) {
        if (line.empty()) continue;
        size_t colonPos = line.find(':');
        if (colonPos != string::npos) {
            string label = line.substr(0, colonPos);
            string seq = line.substr(colonPos + 1);
            size_t first = seq.find_first_not_of(" \t\r\n");
            size_t last  = seq.find_last_not_of(" \t\r\n");
            if (first != string::npos && last != string::npos)
                seq = seq.substr(first, (last - first + 1));

            if (label.find('Q') != string::npos) data.query    = seq;
            if (label.find('D') != string::npos) data.database = seq;
        }
    }
    return data;
}

void smithWaterman(const string& q, const string& d) {
    int n = q.length();
    int m = d.length();

    // --- Phase 1: Fill ---
    auto fillStart = high_resolution_clock::now();

    vector<vector<int>> H(n + 1, vector<int>(m + 1, 0));
    int maxScore = 0, maxI = 0, maxJ = 0;

    for (int i = 1; i <= n; i++) {
        for (int j = 1; j <= m; j++) {
            int score = (q[i-1] == d[j-1]) ? MATCH : MISMATCH;
            int diag  = H[i-1][j-1] + score;
            int up    = H[i-1][j]   + GAP;
            int left  = H[i][j-1]   + GAP;

            H[i][j] = max4(0, diag, up, left);

            if (H[i][j] >= maxScore) {
                maxScore = H[i][j];
                maxI = i; maxJ = j;
            }
        }
    }

    auto fillEnd = high_resolution_clock::now();

    // --- Phase 2: Traceback ---
    auto traceStart = high_resolution_clock::now();

    string alignQ = "", alignD = "", matchLine = "";
    int i = maxI, j = maxJ;

    while (i > 0 && j > 0 && H[i][j] > 0) {
        int current = H[i][j];
        int score   = (q[i-1] == d[j-1]) ? MATCH : MISMATCH;

        if (current == H[i-1][j-1] + score) {
            alignQ    = q[i-1] + alignQ;
            alignD    = d[j-1] + alignD;
            matchLine = (q[i-1] == d[j-1] ? "|" : " ") + matchLine;
            i--; j--;
        } else if (current == H[i-1][j] + GAP) {
            alignQ    = q[i-1] + alignQ;
            alignD    = "-"    + alignD;
            matchLine = " "    + matchLine;
            i--;
        } else {
            alignQ    = "-"    + alignQ;
            alignD    = d[j-1] + alignD;
            matchLine = " "    + matchLine;
            j--;
        }
    }

    auto traceEnd = high_resolution_clock::now();

    // --- Output ---
    long long fillUs  = duration_cast<microseconds>(fillEnd  - fillStart).count();
    long long traceUs = duration_cast<microseconds>(traceEnd - traceStart).count();
    long long totalUs = fillUs + traceUs;

    cout << "--- Smith-Waterman Baseline (Single Pair) ---" << endl;
    cout << "Sequence lengths: Query=" << n << "  Database=" << m << endl;
    cout << "Max Score: " << maxScore << endl;
    cout << "Start (0-indexed): Query=" << i      << "  Database=" << j      << endl;
    cout << "End   (0-indexed): Query=" << maxI-1 << "  Database=" << maxJ-1 << endl;
    cout << "\nLocal Alignment:" << endl;
    cout << "Query: " << alignQ    << endl;
    cout << "       " << matchLine << endl;
    cout << "Data:  " << alignD    << endl;
    cout << "\n--- Timing ---" << endl;
    cout << "Fill phase:      " << fillUs  << " us  (" << (100.0*fillUs /totalUs) << "%)" << endl;
    cout << "Traceback phase: " << traceUs << " us  (" << (100.0*traceUs/totalUs) << "%)" << endl;
    cout << "Total:           " << totalUs << " us" << endl;
}

int main(int argc, char* argv[]) {
    if (argc < 2) {
        cerr << "Usage: " << argv[0] << " <input_file.txt>" << endl;
        return 1;
    }

    SequenceData data = parseInput(argv[1]);
    if (data.query.empty() || data.database.empty()) {
        cerr << "Error: Could not find Q and D sequences." << endl;
        return 1;
    }

    smithWaterman(data.query, data.database);
    return 0;
}
