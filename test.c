#include "matmul.h"
#include "utils.h"
#include <immintrin.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifdef OPENBLAS
    #include <cblas.h>
#endif

static int run_case(int m, int n, int k) {
    float* A = (float*)_mm_malloc((size_t)m * k * sizeof(float), 64);
    float* B = (float*)_mm_malloc((size_t)n * k * sizeof(float), 64);
    float* C = (float*)_mm_malloc((size_t)m * n * sizeof(float), 64);
    float* C_ref = (float*)_mm_malloc((size_t)m * n * sizeof(float), 64);
    init_rand(A, (size_t)m * k);
    init_rand(B, (size_t)k * n);

#ifdef OPENBLAS
    cblas_sgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, m, n, k, 1, A, m, B, k, 0, C, m);
#else
    matmul(A, B, C, m, n, k);
#endif
    matmul_naive(A, B, C_ref, m, n, k);

    struct val_stat_t result = validate_mat(C, C_ref, (size_t)m * n, 1e-4);
    _mm_free(A);
    _mm_free(B);
    _mm_free(C);
    _mm_free(C_ref);
    return result.n_error > 0;
}

int main(int argc, char* argv[]) {
    srand(time(NULL));
    int matsize_min = 8;
    int matsize_max = 256;
    int matsize_step = 1;

    if (argc > 3) {
        matsize_min = atoi(argv[1]);
        matsize_max = atoi(argv[2]);
        matsize_step = atoi(argv[3]);
    }
    printf("================\n");
    printf("MINSIZE = %i\nMAXSIZE = %i\nSTEP = %i\n", matsize_min, matsize_max, matsize_step);
    printf("================\n");

    int n_tests = (matsize_max - matsize_min) / matsize_step;
    int n_failed = 0;

    for (int i = 0; i < n_tests; i += 1) {
        int matsize = matsize_min + i * matsize_step;
        if (run_case(matsize, matsize, matsize)) {
            n_failed += 1;
            printf("Test #%i: FAILED\n", i + 1);
        } else {
            printf("Test #%i: PASSED\n", i + 1);
        }
    }

    // Rectangular and tail-coverage shapes exercising full/partial mr, nr, kc % 4, and K > KC.
    const int rect_cases[][3] = {
        {1, 1, 1},
        {7, 5, 1},
        {8, 6, 3},
        {9, 4, 2},
        {15, 6, 5},
        {16, 6, 1},
        {16, 6, 2},
        {16, 6, 3},
        {16, 6, 4},
        {16, 6, 5},
        {8, 6, 501},
        {7, 5, 502},
        {15, 6, 503},
        {16, 6, 501},
        {16, 5, 502},
        {17, 7, 503},
        {313, 197, 523},
    };
    const int n_rect = (int)(sizeof(rect_cases) / sizeof(rect_cases[0]));
    for (int i = 0; i < n_rect; i++) {
        int m = rect_cases[i][0], n = rect_cases[i][1], k = rect_cases[i][2];
        if (run_case(m, n, k)) {
            n_failed += 1;
            printf("Rect %ix%ix%i: FAILED\n", m, n, k);
        } else {
            printf("Rect %ix%ix%i: PASSED\n", m, n, k);
        }
    }

    int total = n_tests + n_rect;
    printf("=====================\n");
    printf("PASSED: %i / %i\n", total - n_failed, total);
    return n_failed != 0;
}
