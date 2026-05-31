/*
 * hybrid_omp_simd.cpp — Hybrid: OpenMP + ARM NEON SIMD + Checkpoint Traceback + Affine Gap
 *
 * Optimisations:
 *   • Inter-sequence OpenMP   — one pair per thread, length-sorted + dynamic schedule
 *   • Intra-sequence SIMD     — Farrar striped NEON int16x8_t (8 DP cells/instruction)
 *   • Affine gap penalties    — separate E (horizontal) and F (vertical) gap vectors;
 *                               cross-lane lazy-F loop for correctness
 *   • Checkpoint traceback    — saves pvH+pvE every K columns; traceback re-fills only
 *                               the blocks it walks through using the SIMD kernel
 *   • SIMD block recompute    — block re-fills use striped int16_t storage with batch
 *                               vst1q_s16 stores (O(n/8) per column, not O(n) scalar)
 *
 * Scoring:
 *   match=+2  mismatch=-1  gap_open=-2  gap_extend=-1
 *   Gap of length k costs: -2 + k*(-1)   (k=1→-3, k=2→-4, ...)
 *
 * Build:
 *   clang++ -O3 -std=c++17 -march=native \
 *     -I/opt/homebrew/opt/libomp/include \
 *     -Xpreprocessor -fopenmp \
 *     -L/opt/homebrew/opt/libomp/lib -lomp \
 *     hybrid_omp_simd.cpp -o hybrid
 *
 * Run:
 *   ./hybrid datasets/medium.fasta [threads] [K]   (K default 128)
 */

#include <iostream>
#include <fstream>
#include <string>
#include <vector>
#include <array>
#include <algorithm>
#include <chrono>
#include <arm_neon.h>
#include <omp.h>

using namespace std;
using namespace std::chrono;

// ── Scoring constants ──────────────────────────────────────────────────────
static const int16_t SCORE_MATCH      =  2;
static const int16_t SCORE_MISMATCH   = -1;
static const int16_t SCORE_GAP_OPEN   = -2;   // extra open penalty (beyond first extend)
static const int16_t SCORE_GAP_EXTEND = -1;   // per-base extension penalty
// Gap of length k: SCORE_GAP_OPEN + k*SCORE_GAP_EXTEND  (k=1 → -3)
static const int16_t GAP_OE  = SCORE_GAP_OPEN + SCORE_GAP_EXTEND; // -3
static const int16_t GAP_E   = SCORE_GAP_EXTEND;                   // -1
static const int16_t NEG_INF = -16384;
static const int     LANES   = 8;

// ── Core data types ────────────────────────────────────────────────────────
struct Pair { string qid, query, did, database; };

struct Result {
    string    qid, did;
    int       maxScore, startQ, startD, endQ, endD;
    long long simdFillUs, traceUs;
};

// Checkpoint: H and E columns saved every K columns.
// prevH[i]=H[i][col-1] (>=0), prevE[i]=E[i][col-1] (may be NEG_INF).
struct Checkpoint {
    int col;
    vector<int> prevH, prevE;
};

// Block: striped int16_t storage for a range of columns.
// Index: val[c * segLen * LANES + s * LANES + k]
//   query row i (1-indexed): s=(i-1)%segLen, k=(i-1)/segLen
struct Block {
    vector<int16_t> H, E;
    int segLen, width;
};

// ── FASTA parser ───────────────────────────────────────────────────────────
static vector<Pair> parseFasta(const string& fn) {
    ifstream f(fn);
    if (!f) { cerr << "Cannot open " << fn << "\n"; exit(1); }
    vector<string> hdrs, seqs; string line, cur;
    while (getline(f, line)) {
        if (line.empty()) continue;
        if (line[0]=='>') { if (!cur.empty()){seqs.push_back(cur);cur.clear();} hdrs.push_back(line.substr(1)); }
        else cur += line;
    }
    if (!cur.empty()) seqs.push_back(cur);
    if (hdrs.size()!=seqs.size()||hdrs.size()%2!=0){cerr<<"FASTA error\n";exit(1);}
    vector<Pair> out;
    for (size_t i=0;i<hdrs.size();i+=2) out.push_back({hdrs[i],seqs[i],hdrs[i+1],seqs[i+1]});
    return out;
}

static inline int baseIdx(char c) {
    switch(c){ case 'A':case 'a':return 0; case 'C':case 'c':return 1;
               case 'G':case 'g':return 2; case 'T':case 't':return 3; default:return 4; }
}

// ── Query profile (striped) ────────────────────────────────────────────────
struct QueryProfile { int segLen; vector<array<int16x8_t,5>> seg; };

static QueryProfile buildProfile(const string& q) {
    int n=q.size(), segLen=(n+LANES-1)/LANES;
    QueryProfile p; p.segLen=segLen; p.seg.resize(segLen);
    for (int s=0;s<segLen;s++) for (int b=0;b<5;b++) {
        int16_t arr[LANES];
        for (int k=0;k<LANES;k++) { int pos=k*segLen+s;
            arr[k]=(pos<n)?((baseIdx(q[pos])==b)?SCORE_MATCH:SCORE_MISMATCH):NEG_INF; }
        p.seg[s][b]=vld1q_s16(arr);
    }
    return p;
}

// ── Column format converters ───────────────────────────────────────────────

// pvH → linear int (H always >= 0, clamp)
static void pvHToLinear(const vector<int16x8_t>& pvH, int segLen, int n, vector<int>& out) {
    out.assign(n+1,0); int16_t buf[LANES];
    for (int i=1;i<=n;i++) { vst1q_s16(buf,pvH[(i-1)%segLen]); out[i]=max(0,(int)buf[(i-1)/segLen]); }
}

// pvE → linear int (E can be negative, no clamp)
static void pvEToLinear(const vector<int16x8_t>& pvE, int segLen, int n, vector<int>& out) {
    out.assign(n+1,(int)NEG_INF); int16_t buf[LANES];
    for (int i=1;i<=n;i++) { vst1q_s16(buf,pvE[(i-1)%segLen]); out[i]=(int)buf[(i-1)/segLen]; }
}

// linear → pvH (sequential segment scan, cache-friendly)
static void linearToPvH(const vector<int>& col, int segLen, int n, vector<int16x8_t>& pvH) {
    pvH.assign(segLen,vdupq_n_s16(0)); int16_t arr[LANES];
    for (int s=0;s<segLen;s++) {
        for (int k=0;k<LANES;k++) { int i=k*segLen+s+1;
            arr[k]=(i<=n)?(int16_t)max(0,min(32767,col[i])):0; }
        pvH[s]=vld1q_s16(arr);
    }
}

// linear → pvE (E may be NEG_INF)
static void linearToPvE(const vector<int>& col, int segLen, int n, vector<int16x8_t>& pvE) {
    pvE.assign(segLen,vdupq_n_s16(NEG_INF)); int16_t arr[LANES];
    for (int s=0;s<segLen;s++) {
        for (int k=0;k<LANES;k++) { int i=k*segLen+s+1;
            arr[k]=(i<=n)?(int16_t)max((int)NEG_INF,min(32767,col[i])):NEG_INF; }
        pvE[s]=vld1q_s16(arr);
    }
}

// ── SIMD fill (affine gap) with checkpoint saves ───────────────────────────
static int simdFillCkpt(const QueryProfile& prof, const string& q,
                        const string& d, int K, int& j_max, vector<Checkpoint>& ckpts) {
    int n=q.size(), m=d.size(), segLen=prof.segLen;

    const int16x8_t vZero   = vdupq_n_s16(0);
    const int16x8_t vNegInf = vdupq_n_s16(NEG_INF);
    const int16x8_t vGapOE  = vdupq_n_s16(GAP_OE);
    const int16x8_t vGapE   = vdupq_n_s16(GAP_E);
          int16x8_t vMax    = vdupq_n_s16(0);

    vector<int16x8_t> pvH(segLen, vZero);
    vector<int16x8_t> pvE(segLen, vNegInf);  // E starts at NEG_INF (no gaps yet)

    ckpts.clear(); j_max=0; int16_t curMax=0;

    for (int j=0; j<m; j++) {
        // Checkpoint before processing column j
        if (j%K==0) {
            Checkpoint c; c.col=j;
            pvHToLinear(pvH,segLen,n,c.prevH);
            pvEToLinear(pvE,segLen,n,c.prevE);
            ckpts.push_back(std::move(c));
        }

        int b=baseIdx(d[j]);
        int16x8_t vH_diag = vextq_s16(vZero, pvH[segLen-1], 7);
        int16x8_t vF      = vNegInf;  // F: vertical gap (up), recomputed each column

        for (int s=0; s<segLen; s++) {
            // E[i][j]: horizontal gap (from left)
            int16x8_t vE = vmaxq_s16(vaddq_s16(pvH[s], vGapOE),
                                     vaddq_s16(pvE[s], vGapE));
            // H[i][j]
            int16x8_t vDiag = vaddq_s16(vH_diag, prof.seg[s][b]);
            int16x8_t vH   = vmaxq_s16(vmaxq_s16(vDiag, vE), vF);
            vH = vmaxq_s16(vH, vZero);
            // F for next row: vertical gap (from above)
            vF = vmaxq_s16(vaddq_s16(vH, vGapOE), vaddq_s16(vF, vGapE));

            pvE[s]  = vE;     // save E for next column
            vH_diag = pvH[s]; // old H becomes diagonal seed for next segment
            pvH[s]  = vH;
            vMax    = vmaxq_s16(vMax, vH);
        }

        // Cross-lane lazy-F correction
        // F at segment 0 uses the previous lane's H from the end of this sweep.
        // Any improvement propagates like the old E-carry loop but for F.
        int16x8_t vF_carry = vextq_s16(vZero, vF, 7);
        int16_t cbuf[LANES]; vst1q_s16(cbuf, vF_carry);
        bool carry = (*max_element(cbuf,cbuf+LANES) > 0);
        while (carry) {
            bool changed=false; int16x8_t vFp=vF_carry;
            for (int s=0; s<segLen; s++) {
                int16x8_t old=pvH[s], nw=vmaxq_s16(old,vFp);
                if (vmaxvq_u16(vcgtq_s16(nw,old))) { pvH[s]=nw; vMax=vmaxq_s16(vMax,nw); changed=true; }
                vFp=vmaxq_s16(vaddq_s16(pvH[s],vGapOE), vaddq_s16(vFp,vGapE));
            }
            vF_carry=vextq_s16(vZero,vFp,7);
            vst1q_s16(cbuf,vF_carry);
            carry=changed&&(*max_element(cbuf,cbuf+LANES)>0);
        }

        int16_t buf[LANES]; vst1q_s16(buf,vMax);
        int16_t cm=*max_element(buf,buf+LANES);
        if (cm>curMax) { curMax=cm; j_max=j; }
    }

    int16_t buf[LANES]; vst1q_s16(buf,vMax);
    return (int)*max_element(buf,buf+LANES);
}

// ── SIMD block fill (affine gap, stores H and E in striped int16_t) ────────
static Block simdFillBlock(const QueryProfile& prof, const string& q, const string& d,
                           int j_lo, int j_hi, const Checkpoint& ckpt) {
    int n=q.size(), segLen=prof.segLen;
    int width=j_hi-j_lo+1;

    Block blk; blk.segLen=segLen; blk.width=width;
    blk.H.assign((size_t)width*segLen*LANES, 0);
    blk.E.assign((size_t)width*segLen*LANES, (int16_t)NEG_INF);

    // Column 0 = ckpt.prevH / ckpt.prevE, store in striped layout
    {
        int16_t ah[LANES], ae[LANES];
        for (int s=0; s<segLen; s++) {
            for (int k=0; k<LANES; k++) {
                int i=k*segLen+s+1;
                ah[k]=(i<=n)?(int16_t)max(0,min(32767,ckpt.prevH[i])):0;
                ae[k]=(i<=n)?(int16_t)max((int)NEG_INF,min(32767,ckpt.prevE[i])):(int16_t)NEG_INF;
            }
            vst1q_s16(&blk.H[s*LANES], vld1q_s16(ah));
            vst1q_s16(&blk.E[s*LANES], vld1q_s16(ae));
        }
    }

    const int16x8_t vZero   = vdupq_n_s16(0);
    const int16x8_t vNegInf = vdupq_n_s16(NEG_INF);
    const int16x8_t vGapOE  = vdupq_n_s16(GAP_OE);
    const int16x8_t vGapE   = vdupq_n_s16(GAP_E);

    vector<int16x8_t> pvH(segLen), pvE(segLen);
    linearToPvH(ckpt.prevH, segLen, n, pvH);
    linearToPvE(ckpt.prevE, segLen, n, pvE);

    int16_t cbuf[LANES];

    for (int c=1; c<width; c++) {
        int b=baseIdx(d[j_lo+c-1]);
        int16x8_t vH_diag = vextq_s16(vZero, pvH[segLen-1], 7);
        int16x8_t vF      = vNegInf;

        for (int s=0; s<segLen; s++) {
            int16x8_t vE = vmaxq_s16(vaddq_s16(pvH[s], vGapOE),
                                     vaddq_s16(pvE[s], vGapE));
            int16x8_t vDiag = vaddq_s16(vH_diag, prof.seg[s][b]);
            int16x8_t vH   = vmaxq_s16(vmaxq_s16(vDiag, vE), vF);
            vH = vmaxq_s16(vH, vZero);
            vF = vmaxq_s16(vaddq_s16(vH, vGapOE), vaddq_s16(vF, vGapE));
            pvE[s]=vE; vH_diag=pvH[s]; pvH[s]=vH;
        }

        // Cross-lane lazy-F correction
        int16x8_t vF_carry=vextq_s16(vZero,vF,7);
        vst1q_s16(cbuf,vF_carry);
        bool carry=(*max_element(cbuf,cbuf+LANES)>0);
        while (carry) {
            bool changed=false; int16x8_t vFp=vF_carry;
            for (int s=0; s<segLen; s++) {
                int16x8_t old=pvH[s], nw=vmaxq_s16(old,vFp);
                if (vmaxvq_u16(vcgtq_s16(nw,old))) { pvH[s]=nw; changed=true; }
                vFp=vmaxq_s16(vaddq_s16(pvH[s],vGapOE), vaddq_s16(vFp,vGapE));
            }
            vF_carry=vextq_s16(vZero,vFp,7);
            vst1q_s16(cbuf,vF_carry);
            carry=changed&&(*max_element(cbuf,cbuf+LANES)>0);
        }

        // Batch-store H and E (O(segLen) vst1q_s16, not O(n) scalar writes)
        int16_t* dH=&blk.H[(size_t)c*segLen*LANES];
        int16_t* dE=&blk.E[(size_t)c*segLen*LANES];
        for (int s=0; s<segLen; s++) {
            vst1q_s16(dH+s*LANES, pvH[s]);
            vst1q_s16(dE+s*LANES, pvE[s]);
        }
    }
    return blk;
}

// ── Block cell lookup ──────────────────────────────────────────────────────
static inline int bGetH(const Block& b, int i, int c) {
    if (i<=0||c<0) return 0;
    int s=(i-1)%b.segLen, k=(i-1)/b.segLen;
    return max(0,(int)b.H[(size_t)c*b.segLen*LANES+s*LANES+k]);
}
static inline int bGetE(const Block& b, int i, int c) {
    if (i<=0||c<0) return (int)NEG_INF;
    int s=(i-1)%b.segLen, k=(i-1)/b.segLen;
    return (int)b.E[(size_t)c*b.segLen*LANES+s*LANES+k];
}

// ── Checkpoint traceback (affine gap, SIMD block re-fills) ────────────────
// Traceback priority: diagonal > E (horizontal gap) > F (vertical gap, inferred)
static void ckptTraceback(const QueryProfile& prof, const string& q, const string& d,
                          const vector<Checkpoint>& ckpts,
                          int maxScore, int j_max, int K,
                          int& i_max, int& startQ, int& startD) {
    int n=q.size(), m=d.size();

    int ckpt_idx=j_max/K, j_lo=ckpts[ckpt_idx].col;
    Block blk=simdFillBlock(prof,q,d,j_lo,j_max+1,ckpts[ckpt_idx]);

    int lc=j_max-j_lo+1; i_max=0;
    for (int i=1;i<=n;i++) if (bGetH(blk,i,lc)==maxScore){i_max=i;break;}

    int i=i_max, j=j_max;
    while (i>0&&j>=0) {
        while (j<j_lo&&ckpt_idx>0) {
            ckpt_idx--;
            j_lo=ckpts[ckpt_idx].col;
            int jhi=(ckpt_idx+1<(int)ckpts.size())?ckpts[ckpt_idx+1].col:m;
            blk=simdFillBlock(prof,q,d,j_lo,jhi,ckpts[ckpt_idx]);
        }
        int c=j-j_lo+1; if (c<0) break;
        int cur=bGetH(blk,i,c); if (cur<=0) break;

        int sc=(q[i-1]==d[j])?(int)SCORE_MATCH:(int)SCORE_MISMATCH;
        if      (cur==bGetH(blk,i-1,c-1)+sc) { i--;j--; }  // diagonal
        else if (cur==bGetE(blk,i,c))         {     j--; }  // horizontal gap (E)
        else                                   { i--;     }  // vertical gap (F, inferred)
    }
    startQ=i; startD=j+1;
}

// ── Per-pair alignment ─────────────────────────────────────────────────────
static Result alignPair(const Pair& p, int K) {
    const string& q=p.query, &d=p.database;
    QueryProfile prof=buildProfile(q);

    int j_max=0; vector<Checkpoint> ckpts;
    auto t0=high_resolution_clock::now();
    int maxScore=simdFillCkpt(prof,q,d,K,j_max,ckpts);
    auto t1=high_resolution_clock::now();

    int i_max=0,startQ=0,startD=0;
    auto t2=high_resolution_clock::now();
    ckptTraceback(prof,q,d,ckpts,maxScore,j_max,K,i_max,startQ,startD);
    auto t3=high_resolution_clock::now();

    Result r;
    r.qid=p.qid; r.did=p.did; r.maxScore=maxScore;
    r.startQ=startQ; r.startD=startD; r.endQ=i_max-1; r.endD=j_max;
    r.simdFillUs=duration_cast<microseconds>(t1-t0).count();
    r.traceUs   =duration_cast<microseconds>(t3-t2).count();
    return r;
}

// ── Main ──────────────────────────────────────────────────────────────────
int main(int argc, char* argv[]) {
    if (argc<2){ cerr<<"Usage: "<<argv[0]<<" <dataset.fasta> [threads] [K]\n"; return 1; }
    int numThreads=omp_get_max_threads(), K=128;
    if (argc>=3) numThreads=atoi(argv[2]);
    if (argc>=4) K=atoi(argv[3]);
    omp_set_num_threads(numThreads);

    vector<Pair> pairs=parseFasta(argv[1]);
    int N=pairs.size();
    cout<<"Loaded "<<N<<" pairs  |  Threads: "<<numThreads<<"  K: "<<K<<"\n\n";

    auto ts0=high_resolution_clock::now();
    sort(pairs.begin(),pairs.end(),[](const Pair& a,const Pair& b){
        return max(a.query.size(),a.database.size())>max(b.query.size(),b.database.size());});
    long long sortUs=duration_cast<microseconds>(high_resolution_clock::now()-ts0).count();

    vector<Result> results(N);
    auto wallStart=high_resolution_clock::now();
    #pragma omp parallel for schedule(dynamic,1)
    for (int k=0;k<N;k++) results[k]=alignPair(pairs[k],K);
    long long wallUs=duration_cast<microseconds>(high_resolution_clock::now()-wallStart).count();

    long long totFill=0,totTrace=0;
    for (const auto& r:results){totFill+=r.simdFillUs;totTrace+=r.traceUs;}
    long long totWork=totFill+totTrace;

    cout<<"--- Per-pair results (first 5) ---\n";
    for (int k=0;k<min(N,5);k++){
        const Result& r=results[k];
        cout<<r.qid<<" vs "<<r.did
            <<"  score="<<r.maxScore
            <<"  Q["<<r.startQ<<".."<<r.endQ<<"]"
            <<"  D["<<r.startD<<".."<<r.endD<<"]"
            <<"  fill="<<r.simdFillUs<<"us"
            <<"  trace="<<r.traceUs<<"us\n";
    }

    cout<<"\n--- Timing (Hybrid: OpenMP + NEON SIMD + Affine Gap + Ckpt Traceback) ---\n";
    cout<<"Pairs:               "<<N<<"\n";
    cout<<"Threads:             "<<numThreads<<"\n";
    cout<<"K (block width):     "<<K<<"\n";
    cout<<"Scoring:             match="<<SCORE_MATCH<<" mismatch="<<SCORE_MISMATCH
        <<" gap_open="<<SCORE_GAP_OPEN<<" gap_extend="<<SCORE_GAP_EXTEND<<"\n";
    cout<<"Length-sort time:    "<<sortUs<<" us\n";
    cout<<"Wall-clock time:     "<<wallUs<<" us\n";
    cout<<"  Sum SIMD fill:     "<<totFill<<" us\n";
    cout<<"  Sum SIMD traceback:"<<totTrace<<" us\n";
    cout<<"  Sum serial work:   "<<totWork<<" us\n";
    cout<<"Parallel efficiency: "<<(100.0*totWork/((double)numThreads*wallUs))<<"%\n";
    cout<<"Speedup over serial: "<<(double)totWork/wallUs<<"x\n";
    return 0;
}
