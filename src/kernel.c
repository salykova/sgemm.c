#include "kernel.h"
#include <stddef.h>
#include <stdint.h>

static const int8_t mask[32]
    __attribute__((aligned(64))) = {-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
                                    0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0};

static inline __m256i build_mask_lo(int mr) {
    return _mm256_cvtepi8_epi32(_mm_loadu_si64(&mask[16 - mr]));
}

static inline __m256i build_mask_hi(int mr) {
    return _mm256_cvtepi8_epi32(_mm_loadu_si64(&mask[24 - mr]));
}

#define FMA_16X6_STEP(A, B, OA, OB)                  \
    do {                                             \
        __m256 a0 = _mm256_loadu_ps((A) + (OA));     \
        __m256 a1 = _mm256_loadu_ps((A) + (OA) + 8); \
        __m256 b = _mm256_broadcast_ss((B) + (OB));  \
        r00 = _mm256_fmadd_ps(a0, b, r00);           \
        r01 = _mm256_fmadd_ps(a1, b, r01);           \
        b = _mm256_broadcast_ss((B) + (OB) + 1);     \
        r10 = _mm256_fmadd_ps(a0, b, r10);           \
        r11 = _mm256_fmadd_ps(a1, b, r11);           \
        b = _mm256_broadcast_ss((B) + (OB) + 2);     \
        r20 = _mm256_fmadd_ps(a0, b, r20);           \
        r21 = _mm256_fmadd_ps(a1, b, r21);           \
        b = _mm256_broadcast_ss((B) + (OB) + 3);     \
        r30 = _mm256_fmadd_ps(a0, b, r30);           \
        r31 = _mm256_fmadd_ps(a1, b, r31);           \
        b = _mm256_broadcast_ss((B) + (OB) + 4);     \
        r40 = _mm256_fmadd_ps(a0, b, r40);           \
        r41 = _mm256_fmadd_ps(a1, b, r41);           \
        b = _mm256_broadcast_ss((B) + (OB) + 5);     \
        r50 = _mm256_fmadd_ps(a0, b, r50);           \
        r51 = _mm256_fmadd_ps(a1, b, r51);           \
    } while (0)

static inline void fma_loop_16x6(const float* restrict A,
                                 const float* restrict B,
                                 __m256* c00,
                                 __m256* c01,
                                 __m256* c10,
                                 __m256* c11,
                                 __m256* c20,
                                 __m256* c21,
                                 __m256* c30,
                                 __m256* c31,
                                 __m256* c40,
                                 __m256* c41,
                                 __m256* c50,
                                 __m256* c51,
                                 int kc) {
    __m256 r00 = *c00, r01 = *c01, r10 = *c10, r11 = *c11, r20 = *c20, r21 = *c21;
    __m256 r30 = *c30, r31 = *c31, r40 = *c40, r41 = *c41, r50 = *c50, r51 = *c51;
    int p = 0;
    for (; p + 2 <= kc; p += 2) {
        FMA_16X6_STEP(A, B, 0, 0);
        FMA_16X6_STEP(A, B, 16, 6);
        A += 32;
        B += 12;
    }
    for (; p < kc; p++) {
        FMA_16X6_STEP(A, B, 0, 0);
        A += 16;
        B += 6;
    }
    *c00 = r00;
    *c01 = r01;
    *c10 = r10;
    *c11 = r11;
    *c20 = r20;
    *c21 = r21;
    *c30 = r30;
    *c31 = r31;
    *c40 = r40;
    *c41 = r41;
    *c50 = r50;
    *c51 = r51;
}

static inline void fma_loop_16x5(const float* restrict A,
                                 const float* restrict B,
                                 __m256* c00,
                                 __m256* c01,
                                 __m256* c10,
                                 __m256* c11,
                                 __m256* c20,
                                 __m256* c21,
                                 __m256* c30,
                                 __m256* c31,
                                 __m256* c40,
                                 __m256* c41,
                                 int kc) {
    __m256 r00 = *c00, r01 = *c01, r10 = *c10, r11 = *c11, r20 = *c20, r21 = *c21;
    __m256 r30 = *c30, r31 = *c31, r40 = *c40, r41 = *c41;
    for (int p = 0; p < kc; p++) {
        __m256 a0 = _mm256_loadu_ps(A);
        __m256 a1 = _mm256_loadu_ps(A + 8);
        __m256 b = _mm256_broadcast_ss(B);
        r00 = _mm256_fmadd_ps(a0, b, r00);
        r01 = _mm256_fmadd_ps(a1, b, r01);
        b = _mm256_broadcast_ss(B + 1);
        r10 = _mm256_fmadd_ps(a0, b, r10);
        r11 = _mm256_fmadd_ps(a1, b, r11);
        b = _mm256_broadcast_ss(B + 2);
        r20 = _mm256_fmadd_ps(a0, b, r20);
        r21 = _mm256_fmadd_ps(a1, b, r21);
        b = _mm256_broadcast_ss(B + 3);
        r30 = _mm256_fmadd_ps(a0, b, r30);
        r31 = _mm256_fmadd_ps(a1, b, r31);
        b = _mm256_broadcast_ss(B + 4);
        r40 = _mm256_fmadd_ps(a0, b, r40);
        r41 = _mm256_fmadd_ps(a1, b, r41);
        A += 16;
        B += 6;
    }
    *c00 = r00;
    *c01 = r01;
    *c10 = r10;
    *c11 = r11;
    *c20 = r20;
    *c21 = r21;
    *c30 = r30;
    *c31 = r31;
    *c40 = r40;
    *c41 = r41;
}

static inline void fma_loop_16x4(const float* restrict A,
                                 const float* restrict B,
                                 __m256* c00,
                                 __m256* c01,
                                 __m256* c10,
                                 __m256* c11,
                                 __m256* c20,
                                 __m256* c21,
                                 __m256* c30,
                                 __m256* c31,
                                 int kc) {
    __m256 r00 = *c00, r01 = *c01, r10 = *c10, r11 = *c11;
    __m256 r20 = *c20, r21 = *c21, r30 = *c30, r31 = *c31;
    for (int p = 0; p < kc; p++) {
        __m256 a0 = _mm256_loadu_ps(A);
        __m256 a1 = _mm256_loadu_ps(A + 8);
        __m256 b = _mm256_broadcast_ss(B);
        r00 = _mm256_fmadd_ps(a0, b, r00);
        r01 = _mm256_fmadd_ps(a1, b, r01);
        b = _mm256_broadcast_ss(B + 1);
        r10 = _mm256_fmadd_ps(a0, b, r10);
        r11 = _mm256_fmadd_ps(a1, b, r11);
        b = _mm256_broadcast_ss(B + 2);
        r20 = _mm256_fmadd_ps(a0, b, r20);
        r21 = _mm256_fmadd_ps(a1, b, r21);
        b = _mm256_broadcast_ss(B + 3);
        r30 = _mm256_fmadd_ps(a0, b, r30);
        r31 = _mm256_fmadd_ps(a1, b, r31);
        A += 16;
        B += 6;
    }
    *c00 = r00;
    *c01 = r01;
    *c10 = r10;
    *c11 = r11;
    *c20 = r20;
    *c21 = r21;
    *c30 = r30;
    *c31 = r31;
}

static inline void fma_loop_16x3(const float* restrict A,
                                 const float* restrict B,
                                 __m256* c00,
                                 __m256* c01,
                                 __m256* c10,
                                 __m256* c11,
                                 __m256* c20,
                                 __m256* c21,
                                 int kc) {
    __m256 r00 = *c00, r01 = *c01, r10 = *c10, r11 = *c11, r20 = *c20, r21 = *c21;
    for (int p = 0; p < kc; p++) {
        __m256 a0 = _mm256_loadu_ps(A);
        __m256 a1 = _mm256_loadu_ps(A + 8);
        __m256 b = _mm256_broadcast_ss(B);
        r00 = _mm256_fmadd_ps(a0, b, r00);
        r01 = _mm256_fmadd_ps(a1, b, r01);
        b = _mm256_broadcast_ss(B + 1);
        r10 = _mm256_fmadd_ps(a0, b, r10);
        r11 = _mm256_fmadd_ps(a1, b, r11);
        b = _mm256_broadcast_ss(B + 2);
        r20 = _mm256_fmadd_ps(a0, b, r20);
        r21 = _mm256_fmadd_ps(a1, b, r21);
        A += 16;
        B += 6;
    }
    *c00 = r00;
    *c01 = r01;
    *c10 = r10;
    *c11 = r11;
    *c20 = r20;
    *c21 = r21;
}

static inline void fma_loop_16x2(const float* restrict A,
                                 const float* restrict B,
                                 __m256* c00,
                                 __m256* c01,
                                 __m256* c10,
                                 __m256* c11,
                                 int kc) {
    __m256 r00 = *c00, r01 = *c01, r10 = *c10, r11 = *c11;
    for (int p = 0; p < kc; p++) {
        __m256 a0 = _mm256_loadu_ps(A);
        __m256 a1 = _mm256_loadu_ps(A + 8);
        __m256 b = _mm256_broadcast_ss(B);
        r00 = _mm256_fmadd_ps(a0, b, r00);
        r01 = _mm256_fmadd_ps(a1, b, r01);
        b = _mm256_broadcast_ss(B + 1);
        r10 = _mm256_fmadd_ps(a0, b, r10);
        r11 = _mm256_fmadd_ps(a1, b, r11);
        A += 16;
        B += 6;
    }
    *c00 = r00;
    *c01 = r01;
    *c10 = r10;
    *c11 = r11;
}

static inline void
fma_loop_16x1(const float* restrict A, const float* restrict B, __m256* c00, __m256* c01, int kc) {
    __m256 r00 = *c00, r01 = *c01;
    for (int p = 0; p < kc; p++) {
        __m256 a0 = _mm256_loadu_ps(A);
        __m256 a1 = _mm256_loadu_ps(A + 8);
        __m256 b = _mm256_broadcast_ss(B);
        r00 = _mm256_fmadd_ps(a0, b, r00);
        r01 = _mm256_fmadd_ps(a1, b, r01);
        A += 16;
        B += 6;
    }
    *c00 = r00;
    *c01 = r01;
}

// Dedicated 8-row path for mr <= 8: skips the dead upper 8 rows and uses unmasked ops when mr == 8.
static inline void kernel_8xnr(const float* restrict A,
                               const float* restrict B,
                               float* restrict C,
                               int mr,
                               int nr,
                               int kc,
                               int M,
                               int load_c) {
    const size_t ldc = (size_t)M;
    const int full8 = (mr == 8);
    __m256i m0 = full8 ? _mm256_setzero_si256() : build_mask_lo(mr);

#define LOAD8(col)                                                                              \
    (load_c ?                                                                                   \
         (full8 ? _mm256_loadu_ps(C + (col) * ldc) : _mm256_maskload_ps(C + (col) * ldc, m0)) : \
         _mm256_setzero_ps())
#define STORE8(col, v)                                     \
    do {                                                   \
        if (full8)                                         \
            _mm256_storeu_ps(C + (col) * ldc, (v));        \
        else                                               \
            _mm256_maskstore_ps(C + (col) * ldc, m0, (v)); \
    } while (0)

    switch (nr) {
    case 6 : {
        __m256 c0 = LOAD8(0), c1 = LOAD8(1), c2 = LOAD8(2);
        __m256 c3 = LOAD8(3), c4 = LOAD8(4), c5 = LOAD8(5);
        int p = 0;
        for (; p + 2 <= kc; p += 2) {
            __m256 a0 = _mm256_loadu_ps(A);
            __m256 a1 = _mm256_loadu_ps(A + 16);
            c0 = _mm256_fmadd_ps(a0, _mm256_broadcast_ss(B + 0), c0);
            c1 = _mm256_fmadd_ps(a0, _mm256_broadcast_ss(B + 1), c1);
            c2 = _mm256_fmadd_ps(a0, _mm256_broadcast_ss(B + 2), c2);
            c3 = _mm256_fmadd_ps(a0, _mm256_broadcast_ss(B + 3), c3);
            c4 = _mm256_fmadd_ps(a0, _mm256_broadcast_ss(B + 4), c4);
            c5 = _mm256_fmadd_ps(a0, _mm256_broadcast_ss(B + 5), c5);
            c0 = _mm256_fmadd_ps(a1, _mm256_broadcast_ss(B + 6), c0);
            c1 = _mm256_fmadd_ps(a1, _mm256_broadcast_ss(B + 7), c1);
            c2 = _mm256_fmadd_ps(a1, _mm256_broadcast_ss(B + 8), c2);
            c3 = _mm256_fmadd_ps(a1, _mm256_broadcast_ss(B + 9), c3);
            c4 = _mm256_fmadd_ps(a1, _mm256_broadcast_ss(B + 10), c4);
            c5 = _mm256_fmadd_ps(a1, _mm256_broadcast_ss(B + 11), c5);
            A += 32;
            B += 12;
        }
        for (; p < kc; p++) {
            __m256 a0 = _mm256_loadu_ps(A);
            c0 = _mm256_fmadd_ps(a0, _mm256_broadcast_ss(B + 0), c0);
            c1 = _mm256_fmadd_ps(a0, _mm256_broadcast_ss(B + 1), c1);
            c2 = _mm256_fmadd_ps(a0, _mm256_broadcast_ss(B + 2), c2);
            c3 = _mm256_fmadd_ps(a0, _mm256_broadcast_ss(B + 3), c3);
            c4 = _mm256_fmadd_ps(a0, _mm256_broadcast_ss(B + 4), c4);
            c5 = _mm256_fmadd_ps(a0, _mm256_broadcast_ss(B + 5), c5);
            A += 16;
            B += 6;
        }
        STORE8(0, c0);
        STORE8(1, c1);
        STORE8(2, c2);
        STORE8(3, c3);
        STORE8(4, c4);
        STORE8(5, c5);
        break;
    }
    case 5 : {
        __m256 c0 = LOAD8(0), c1 = LOAD8(1), c2 = LOAD8(2), c3 = LOAD8(3), c4 = LOAD8(4);
        for (int p = 0; p < kc; p++) {
            __m256 a0 = _mm256_loadu_ps(A);
            c0 = _mm256_fmadd_ps(a0, _mm256_broadcast_ss(B + 0), c0);
            c1 = _mm256_fmadd_ps(a0, _mm256_broadcast_ss(B + 1), c1);
            c2 = _mm256_fmadd_ps(a0, _mm256_broadcast_ss(B + 2), c2);
            c3 = _mm256_fmadd_ps(a0, _mm256_broadcast_ss(B + 3), c3);
            c4 = _mm256_fmadd_ps(a0, _mm256_broadcast_ss(B + 4), c4);
            A += 16;
            B += 6;
        }
        STORE8(0, c0);
        STORE8(1, c1);
        STORE8(2, c2);
        STORE8(3, c3);
        STORE8(4, c4);
        break;
    }
    case 4 : {
        __m256 c0 = LOAD8(0), c1 = LOAD8(1), c2 = LOAD8(2), c3 = LOAD8(3);
        for (int p = 0; p < kc; p++) {
            __m256 a0 = _mm256_loadu_ps(A);
            c0 = _mm256_fmadd_ps(a0, _mm256_broadcast_ss(B + 0), c0);
            c1 = _mm256_fmadd_ps(a0, _mm256_broadcast_ss(B + 1), c1);
            c2 = _mm256_fmadd_ps(a0, _mm256_broadcast_ss(B + 2), c2);
            c3 = _mm256_fmadd_ps(a0, _mm256_broadcast_ss(B + 3), c3);
            A += 16;
            B += 6;
        }
        STORE8(0, c0);
        STORE8(1, c1);
        STORE8(2, c2);
        STORE8(3, c3);
        break;
    }
    case 3 : {
        __m256 c0 = LOAD8(0), c1 = LOAD8(1), c2 = LOAD8(2);
        for (int p = 0; p < kc; p++) {
            __m256 a0 = _mm256_loadu_ps(A);
            c0 = _mm256_fmadd_ps(a0, _mm256_broadcast_ss(B + 0), c0);
            c1 = _mm256_fmadd_ps(a0, _mm256_broadcast_ss(B + 1), c1);
            c2 = _mm256_fmadd_ps(a0, _mm256_broadcast_ss(B + 2), c2);
            A += 16;
            B += 6;
        }
        STORE8(0, c0);
        STORE8(1, c1);
        STORE8(2, c2);
        break;
    }
    case 2 : {
        __m256 c0 = LOAD8(0), c1 = LOAD8(1);
        for (int p = 0; p < kc; p++) {
            __m256 a0 = _mm256_loadu_ps(A);
            c0 = _mm256_fmadd_ps(a0, _mm256_broadcast_ss(B + 0), c0);
            c1 = _mm256_fmadd_ps(a0, _mm256_broadcast_ss(B + 1), c1);
            A += 16;
            B += 6;
        }
        STORE8(0, c0);
        STORE8(1, c1);
        break;
    }
    case 1 : {
        __m256 c0 = LOAD8(0);
        for (int p = 0; p < kc; p++) {
            __m256 a0 = _mm256_loadu_ps(A);
            c0 = _mm256_fmadd_ps(a0, _mm256_broadcast_ss(B + 0), c0);
            A += 16;
            B += 6;
        }
        STORE8(0, c0);
        break;
    }
    }
#undef LOAD8
#undef STORE8
}

// Partial-tile path for mr in 9..16: rows 0..7 are always unmasked, and the upper mask is rebuilt
// after the FMA loop so no YMM register is pinned across fma_loop_16x6.
static inline void kernel_hi_edge(const float* restrict A,
                                  const float* restrict B,
                                  float* restrict C,
                                  int mr,
                                  int nr,
                                  int kc,
                                  int M,
                                  int load_c) {
    const size_t ldc = (size_t)M;
    const int full16 = (mr == 16);
    __m256i m1_ld = (!full16 && load_c) ? build_mask_hi(mr) : _mm256_setzero_si256();

#define LD_LO(col) (load_c ? _mm256_loadu_ps(C + (col) * ldc) : _mm256_setzero_ps())
#define LD_HI(col)                                                        \
    (load_c ? (full16 ? _mm256_loadu_ps(C + (col) * ldc + 8) :            \
                        _mm256_maskload_ps(C + (col) * ldc + 8, m1_ld)) : \
              _mm256_setzero_ps())
#define ST_LO(col, v) _mm256_storeu_ps(C + (col) * ldc, (v))
#define ST_HI(col, v)                                             \
    do {                                                          \
        if (full16)                                               \
            _mm256_storeu_ps(C + (col) * ldc + 8, (v));           \
        else                                                      \
            _mm256_maskstore_ps(C + (col) * ldc + 8, m1_st, (v)); \
    } while (0)

    switch (nr) {
    case 1 : {
        __m256 c00 = LD_LO(0), c01 = LD_HI(0);
        fma_loop_16x1(A, B, &c00, &c01, kc);
        __m256i m1_st = full16 ? _mm256_setzero_si256() : build_mask_hi(mr);
        ST_LO(0, c00);
        ST_HI(0, c01);
        break;
    }
    case 2 : {
        __m256 c00 = LD_LO(0), c01 = LD_HI(0), c10 = LD_LO(1), c11 = LD_HI(1);
        fma_loop_16x2(A, B, &c00, &c01, &c10, &c11, kc);
        __m256i m1_st = full16 ? _mm256_setzero_si256() : build_mask_hi(mr);
        ST_LO(0, c00);
        ST_HI(0, c01);
        ST_LO(1, c10);
        ST_HI(1, c11);
        break;
    }
    case 3 : {
        __m256 c00 = LD_LO(0), c01 = LD_HI(0), c10 = LD_LO(1), c11 = LD_HI(1);
        __m256 c20 = LD_LO(2), c21 = LD_HI(2);
        fma_loop_16x3(A, B, &c00, &c01, &c10, &c11, &c20, &c21, kc);
        __m256i m1_st = full16 ? _mm256_setzero_si256() : build_mask_hi(mr);
        ST_LO(0, c00);
        ST_HI(0, c01);
        ST_LO(1, c10);
        ST_HI(1, c11);
        ST_LO(2, c20);
        ST_HI(2, c21);
        break;
    }
    case 4 : {
        __m256 c00 = LD_LO(0), c01 = LD_HI(0), c10 = LD_LO(1), c11 = LD_HI(1);
        __m256 c20 = LD_LO(2), c21 = LD_HI(2), c30 = LD_LO(3), c31 = LD_HI(3);
        fma_loop_16x4(A, B, &c00, &c01, &c10, &c11, &c20, &c21, &c30, &c31, kc);
        __m256i m1_st = full16 ? _mm256_setzero_si256() : build_mask_hi(mr);
        ST_LO(0, c00);
        ST_HI(0, c01);
        ST_LO(1, c10);
        ST_HI(1, c11);
        ST_LO(2, c20);
        ST_HI(2, c21);
        ST_LO(3, c30);
        ST_HI(3, c31);
        break;
    }
    case 5 : {
        __m256 c00 = LD_LO(0), c01 = LD_HI(0), c10 = LD_LO(1), c11 = LD_HI(1);
        __m256 c20 = LD_LO(2), c21 = LD_HI(2), c30 = LD_LO(3), c31 = LD_HI(3);
        __m256 c40 = LD_LO(4), c41 = LD_HI(4);
        fma_loop_16x5(A, B, &c00, &c01, &c10, &c11, &c20, &c21, &c30, &c31, &c40, &c41, kc);
        __m256i m1_st = full16 ? _mm256_setzero_si256() : build_mask_hi(mr);
        ST_LO(0, c00);
        ST_HI(0, c01);
        ST_LO(1, c10);
        ST_HI(1, c11);
        ST_LO(2, c20);
        ST_HI(2, c21);
        ST_LO(3, c30);
        ST_HI(3, c31);
        ST_LO(4, c40);
        ST_HI(4, c41);
        break;
    }
    case 6 : {
        __m256 c00 = LD_LO(0), c01 = LD_HI(0), c10 = LD_LO(1), c11 = LD_HI(1);
        __m256 c20 = LD_LO(2), c21 = LD_HI(2), c30 = LD_LO(3), c31 = LD_HI(3);
        __m256 c40 = LD_LO(4), c41 = LD_HI(4), c50 = LD_LO(5), c51 = LD_HI(5);
        fma_loop_16x6(A,
                      B,
                      &c00,
                      &c01,
                      &c10,
                      &c11,
                      &c20,
                      &c21,
                      &c30,
                      &c31,
                      &c40,
                      &c41,
                      &c50,
                      &c51,
                      kc);
        __m256i m1_st = build_mask_hi(mr);
        ST_LO(0, c00);
        _mm256_maskstore_ps(C + 8, m1_st, c01);
        ST_LO(1, c10);
        _mm256_maskstore_ps(C + ldc + 8, m1_st, c11);
        ST_LO(2, c20);
        _mm256_maskstore_ps(C + 2 * ldc + 8, m1_st, c21);
        ST_LO(3, c30);
        _mm256_maskstore_ps(C + 3 * ldc + 8, m1_st, c31);
        ST_LO(4, c40);
        _mm256_maskstore_ps(C + 4 * ldc + 8, m1_st, c41);
        ST_LO(5, c50);
        _mm256_maskstore_ps(C + 5 * ldc + 8, m1_st, c51);
        break;
    }
    }
#undef LD_LO
#undef LD_HI
#undef ST_LO
#undef ST_HI
}

static inline void kernel_dispatch(const float* restrict A,
                                   const float* restrict B,
                                   float* restrict C,
                                   int mr,
                                   int nr,
                                   int kc,
                                   int M,
                                   int load_c) {
    if (__builtin_expect(mr == 16 && nr == 6, 1)) {
        const size_t ldc = (size_t)M;
        __m256 c00, c01, c10, c11, c20, c21, c30, c31, c40, c41, c50, c51;
        if (load_c) {
            c00 = _mm256_loadu_ps(C);
            c01 = _mm256_loadu_ps(C + 8);
            c10 = _mm256_loadu_ps(C + ldc);
            c11 = _mm256_loadu_ps(C + ldc + 8);
            c20 = _mm256_loadu_ps(C + 2 * ldc);
            c21 = _mm256_loadu_ps(C + 2 * ldc + 8);
            c30 = _mm256_loadu_ps(C + 3 * ldc);
            c31 = _mm256_loadu_ps(C + 3 * ldc + 8);
            c40 = _mm256_loadu_ps(C + 4 * ldc);
            c41 = _mm256_loadu_ps(C + 4 * ldc + 8);
            c50 = _mm256_loadu_ps(C + 5 * ldc);
            c51 = _mm256_loadu_ps(C + 5 * ldc + 8);
        } else {
            c00 = _mm256_setzero_ps();
            c01 = _mm256_setzero_ps();
            c10 = _mm256_setzero_ps();
            c11 = _mm256_setzero_ps();
            c20 = _mm256_setzero_ps();
            c21 = _mm256_setzero_ps();
            c30 = _mm256_setzero_ps();
            c31 = _mm256_setzero_ps();
            c40 = _mm256_setzero_ps();
            c41 = _mm256_setzero_ps();
            c50 = _mm256_setzero_ps();
            c51 = _mm256_setzero_ps();
        }
        fma_loop_16x6(A,
                      B,
                      &c00,
                      &c01,
                      &c10,
                      &c11,
                      &c20,
                      &c21,
                      &c30,
                      &c31,
                      &c40,
                      &c41,
                      &c50,
                      &c51,
                      kc);
        _mm256_storeu_ps(C, c00);
        _mm256_storeu_ps(C + 8, c01);
        _mm256_storeu_ps(C + ldc, c10);
        _mm256_storeu_ps(C + ldc + 8, c11);
        _mm256_storeu_ps(C + 2 * ldc, c20);
        _mm256_storeu_ps(C + 2 * ldc + 8, c21);
        _mm256_storeu_ps(C + 3 * ldc, c30);
        _mm256_storeu_ps(C + 3 * ldc + 8, c31);
        _mm256_storeu_ps(C + 4 * ldc, c40);
        _mm256_storeu_ps(C + 4 * ldc + 8, c41);
        _mm256_storeu_ps(C + 5 * ldc, c50);
        _mm256_storeu_ps(C + 5 * ldc + 8, c51);
        return;
    }
    if (mr <= 8) {
        kernel_8xnr(A, B, C, mr, nr, kc, M, load_c);
        return;
    }
    kernel_hi_edge(A, B, C, mr, nr, kc, M, load_c);
}

void kernel_16x6_load_accum(float* blockA_packed,
                            float* blockB_packed,
                            float* C,
                            int mr,
                            int nr,
                            int kc,
                            int M) {
    kernel_dispatch(blockA_packed, blockB_packed, C, mr, nr, kc, M, 1);
}

void kernel_16x6_zero_init_accum(float* blockA_packed,
                                 float* blockB_packed,
                                 float* C,
                                 int mr,
                                 int nr,
                                 int kc,
                                 int M) {
    kernel_dispatch(blockA_packed, blockB_packed, C, mr, nr, kc, M, 0);
}
