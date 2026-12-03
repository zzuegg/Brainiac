// Bitshift-trellis quantizer (QTIP-style), Viterbi per sequence of T values.
// state = last L bits; each step shifts in K bits; emitted value = cb[state].
// Optional per-value weights (importance). Build: gcc -O3 -march=native -fopenmp -shared -fPIC
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <float.h>

void trellis_quant(const float *x, const float *wt, float *out, int32_t *states_out, long nseq, int T,
                   int L, int K, const float *cb) {
    const int S = 1 << L;
    const int P = 1 << K;
    #pragma omp parallel
    {
        float *cost = malloc(sizeof(float) * S), *nc = malloc(sizeof(float) * S);
        uint8_t *back = malloc((size_t)T * S);
        #pragma omp for schedule(dynamic, 16)
        for (long q = 0; q < nseq; q++) {
            const float *xs = x + q * T;
            const float *ws = wt ? wt + q * T : NULL;
            for (int s = 0; s < S; s++) {
                float d = xs[0] - cb[s];
                cost[s] = (ws ? ws[0] : 1.f) * d * d;
            }
            for (int t = 1; t < T; t++) {
                float w = ws ? ws[t] : 1.f, v = xs[t];
                uint8_t *bk = back + (size_t)t * S;
                for (int s = 0; s < S; s++) {
                    int base = s >> K;
                    float best = FLT_MAX; int bj = 0;
                    for (int j = 0; j < P; j++) {
                        float c = cost[base | (j << (L - K))];
                        if (c < best) { best = c; bj = j; }
                    }
                    float d = v - cb[s];
                    nc[s] = best + w * d * d;
                    bk[s] = (uint8_t)bj;
                }
                float *tmp = cost; cost = nc; nc = tmp;
            }
            int st = 0; float best = FLT_MAX;
            for (int s = 0; s < S; s++) if (cost[s] < best) { best = cost[s]; st = s; }
            for (int t = T - 1; t >= 0; t--) {
                out[q * T + t] = cb[st];
                if (states_out) states_out[q * T + t] = st;
                if (t) { int j = back[(size_t)t * S + st]; st = (st >> K) | (j << (L - K)); }
            }
        }
        free(cost); free(nc); free(back);
    }
}
