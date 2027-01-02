#include "kernel.h"
#include <immintrin.h>
#include <stddef.h>
#include <stdint.h>

#define min(x, y) ((x) < (y) ? (x) : (y))

#ifndef NTHREADS
    #define NTHREADS 8
#endif

#define MC (16 * (40 / NTHREADS) * NTHREADS)
#define NC (6 * (800 / NTHREADS) * NTHREADS)
#define KC 500

#ifndef OMP_SCHEDULE
    #define OMP_SCHEDULE auto
#endif

#define PRAGMA_OMP_PARALLEL_FOR \
    _Pragma("omp parallel for schedule(OMP_SCHEDULE) num_threads(NTHREADS)")

static float blockA_packed[MC * KC] __attribute__((aligned(64)));
static float blockB_packed[NC * KC] __attribute__((aligned(64)));

static const int8_t pack_mask[32]
    __attribute__((aligned(64))) = {-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
                                    0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0};

void pack_panelB(float* restrict B, float* restrict blockB_packed, int nr, int kc, int K) {
    const size_t stride = (size_t)K;
    if (nr == 6) {
        const float* b0 = B;
        const float* b1 = B + stride;
        const float* b2 = B + 2 * stride;
        const float* b3 = B + 3 * stride;
        const float* b4 = B + 4 * stride;
        const float* b5 = B + 5 * stride;
        int p = 0;
        for (; p + 4 <= kc; p += 4) {
            __m128 r0 = _mm_loadu_ps(b0 + p);
            __m128 r1 = _mm_loadu_ps(b1 + p);
            __m128 r2 = _mm_loadu_ps(b2 + p);
            __m128 r3 = _mm_loadu_ps(b3 + p);
            __m128 r4 = _mm_loadu_ps(b4 + p);
            __m128 r5 = _mm_loadu_ps(b5 + p);

            __m128 t0 = _mm_unpacklo_ps(r0, r1);
            __m128 t1 = _mm_unpackhi_ps(r0, r1);
            __m128 t2 = _mm_unpacklo_ps(r2, r3);
            __m128 t3 = _mm_unpackhi_ps(r2, r3);
            __m128 c0 = _mm_movelh_ps(t0, t2);
            __m128 c1 = _mm_movehl_ps(t2, t0);
            __m128 c2 = _mm_movelh_ps(t1, t3);
            __m128 c3 = _mm_movehl_ps(t3, t1);

            __m128 u0 = _mm_unpacklo_ps(r4, r5);
            __m128 u1 = _mm_unpackhi_ps(r4, r5);

            _mm_storeu_ps(blockB_packed + 0, c0);
            _mm_storeu_si64(blockB_packed + 4, _mm_castps_si128(u0));
            _mm_storeu_ps(blockB_packed + 6, c1);
            _mm_storeu_si64(blockB_packed + 10, _mm_castps_si128(_mm_movehl_ps(u0, u0)));
            _mm_storeu_ps(blockB_packed + 12, c2);
            _mm_storeu_si64(blockB_packed + 16, _mm_castps_si128(u1));
            _mm_storeu_ps(blockB_packed + 18, c3);
            _mm_storeu_si64(blockB_packed + 22, _mm_castps_si128(_mm_movehl_ps(u1, u1)));
            blockB_packed += 24;
        }
        for (; p < kc; p++) {
            blockB_packed[0] = b0[p];
            blockB_packed[1] = b1[p];
            blockB_packed[2] = b2[p];
            blockB_packed[3] = b3[p];
            blockB_packed[4] = b4[p];
            blockB_packed[5] = b5[p];
            blockB_packed += 6;
        }
        return;
    }

    for (int p = 0; p < kc; p++) {
        for (int j = 0; j < nr; j++) {
            *blockB_packed++ = B[(size_t)j * stride + p];
        }
        for (int j = nr; j < 6; j++) {
            *blockB_packed++ = 0;
        }
    }
}

void pack_blockB(float* B, float* blockB_packed, int nc, int kc, int K) {
    PRAGMA_OMP_PARALLEL_FOR
    for (int j = 0; j < nc; j += 6) {
        int nr = min(6, nc - j);
        pack_panelB(&B[(size_t)j * K], &blockB_packed[(size_t)j * kc], nr, kc, K);
    }
}

void pack_panelA(float* restrict A, float* restrict blockA_packed, int mr, int kc, int M) {
    const size_t stride = (size_t)M;
    if (mr == 16) {
        int p = 0;
        for (; p + 4 <= kc; p += 4) {
            const float* a0 = A + (size_t)p * stride;
            const float* a1 = a0 + stride;
            const float* a2 = a1 + stride;
            const float* a3 = a2 + stride;
            _mm256_storeu_ps(blockA_packed + 0, _mm256_loadu_ps(a0));
            _mm256_storeu_ps(blockA_packed + 8, _mm256_loadu_ps(a0 + 8));
            _mm256_storeu_ps(blockA_packed + 16, _mm256_loadu_ps(a1));
            _mm256_storeu_ps(blockA_packed + 24, _mm256_loadu_ps(a1 + 8));
            _mm256_storeu_ps(blockA_packed + 32, _mm256_loadu_ps(a2));
            _mm256_storeu_ps(blockA_packed + 40, _mm256_loadu_ps(a2 + 8));
            _mm256_storeu_ps(blockA_packed + 48, _mm256_loadu_ps(a3));
            _mm256_storeu_ps(blockA_packed + 56, _mm256_loadu_ps(a3 + 8));
            blockA_packed += 64;
        }
        for (; p < kc; p++) {
            const float* ap = A + (size_t)p * stride;
            _mm256_storeu_ps(blockA_packed, _mm256_loadu_ps(ap));
            _mm256_storeu_ps(blockA_packed + 8, _mm256_loadu_ps(ap + 8));
            blockA_packed += 16;
        }
        return;
    }

    if (mr <= 8) {
        __m256 zero = _mm256_setzero_ps();
        if (mr == 8) {
            for (int p = 0; p < kc; p++) {
                _mm256_storeu_ps(blockA_packed, _mm256_loadu_ps(A + (size_t)p * stride));
                _mm256_storeu_ps(blockA_packed + 8, zero);
                blockA_packed += 16;
            }
        } else {
            __m256i m0 = _mm256_cvtepi8_epi32(_mm_loadu_si64(&pack_mask[16 - mr]));
            for (int p = 0; p < kc; p++) {
                _mm256_storeu_ps(blockA_packed, _mm256_maskload_ps(A + (size_t)p * stride, m0));
                _mm256_storeu_ps(blockA_packed + 8, zero);
                blockA_packed += 16;
            }
        }
        return;
    }

    __m256i m1 = _mm256_cvtepi8_epi32(_mm_loadu_si64(&pack_mask[24 - mr]));
    for (int p = 0; p < kc; p++) {
        const float* ap = A + (size_t)p * stride;
        _mm256_storeu_ps(blockA_packed, _mm256_loadu_ps(ap));
        _mm256_storeu_ps(blockA_packed + 8, _mm256_maskload_ps(ap + 8, m1));
        blockA_packed += 16;
    }
}

void pack_blockA(float* A, float* blockA_packed, int mc, int kc, int M) {
    PRAGMA_OMP_PARALLEL_FOR
    for (int i = 0; i < mc; i += 16) {
        int mr = min(16, mc - i);
        pack_panelA(&A[i], &blockA_packed[(size_t)i * kc], mr, kc, M);
    }
}

void matmul(float* A, float* B, float* C, int M, int N, int K) {

    // The function computes C[M x N] = A[M x K] @ B[K x N]
    // All operands are stored in column-major format, with lda=M, ldb=K, ldc=M

    for (int j = 0; j < N; j += NC) {
        int nc = min(NC, N - j);
        int kc = min(KC, K);
        pack_blockB(&B[(size_t)j * K], blockB_packed, nc, kc, K);
        for (int i = 0; i < M; i += MC) {
            int mc = min(MC, M - i);
            pack_blockA(&A[i], blockA_packed, mc, kc, M);
            PRAGMA_OMP_PARALLEL_FOR
            for (int jr = 0; jr < nc; jr += 6) {
                int nr = min(6, nc - jr);
                for (int ir = 0; ir < mc; ir += 16) {
                    int mr = min(16, mc - ir);
                    kernel_16x6_zero_init_accum(&blockA_packed[(size_t)ir * kc],
                                                &blockB_packed[(size_t)jr * kc],
                                                &C[(size_t)(j + jr) * M + (i + ir)],
                                                mr,
                                                nr,
                                                kc,
                                                M);
                }
            }
        }
        for (int p = kc; p < K; p += KC) {
            int kc = min(KC, K - p);
            pack_blockB(&B[(size_t)j * K + p], blockB_packed, nc, kc, K);
            for (int i = 0; i < M; i += MC) {
                int mc = min(MC, M - i);
                pack_blockA(&A[(size_t)p * M + i], blockA_packed, mc, kc, M);
                PRAGMA_OMP_PARALLEL_FOR
                for (int jr = 0; jr < nc; jr += 6) {
                    int nr = min(6, nc - jr);
                    for (int ir = 0; ir < mc; ir += 16) {
                        int mr = min(16, mc - ir);
                        kernel_16x6_load_accum(&blockA_packed[(size_t)ir * kc],
                                               &blockB_packed[(size_t)jr * kc],
                                               &C[(size_t)(j + jr) * M + (i + ir)],
                                               mr,
                                               nr,
                                               kc,
                                               M);
                    }
                }
            }
        }
    }
}

void matmul_naive(float* A, float* B, float* C, int m, int n, int k) {
#pragma omp parallel for collapse(2) num_threads(NTHREADS)
    for (int i = 0; i < m; i++) {
        for (int j = 0; j < n; j++) {
            float accumulator = 0;
            for (int p = 0; p < k; p++) {
                accumulator += A[p * m + i] * B[j * k + p];
            }
            C[j * m + i] = accumulator;
        }
    }
}
