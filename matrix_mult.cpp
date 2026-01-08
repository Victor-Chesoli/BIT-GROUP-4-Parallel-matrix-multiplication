#include <iostream>
#include <vector>
#include <chrono>
#include <random>
#include <cmath>
#include <omp.h>

// Alias for a 2D matrix
using Matrix = std::vector<std::vector<double>>;

/*
 * Generate an n x n matrix with random values
 */
Matrix random_matrix(int n) {
    Matrix m(n, std::vector<double>(n));

    std::mt19937 gen(42); // Fixed seed for reproducibility
    std::uniform_real_distribution<> dist(0.0, 1.0);

    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++)
            m[i][j] = dist(gen);

    return m;
}

/*
 * Serial matrix multiplication (baseline implementation)
 */
Matrix multiply_serial(const Matrix& A, const Matrix& B) {
    int n = A.size();
    Matrix C(n, std::vector<double>(n, 0.0));

    // Standard triple-loop matrix multiplication
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++)
            for (int k = 0; k < n; k++)
                C[i][j] += A[i][k] * B[k][j];

    return C;
}

/*
 * Parallel matrix multiplication (row-wise parallelism)
 * Each thread computes independent rows of the result matrix
 */
Matrix multiply_parallel_rows(const Matrix& A, const Matrix& B) {
    int n = A.size();
    Matrix C(n, std::vector<double>(n, 0.0));

    // Parallelize outer loop over rows
    #pragma omp parallel for
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++)
            for (int k = 0; k < n; k++)
                C[i][j] += A[i][k] * B[k][j];

    return C;
}

/*
 * Parallel blocked (tiled) matrix multiplication
 * Blocking improves cache locality and performance
 */
Matrix multiply_parallel_blocked(const Matrix& A, const Matrix& B, int blockSize) {
    int n = A.size();
    Matrix C(n, std::vector<double>(n, 0.0));

    // Parallelize over block indices
    #pragma omp parallel for collapse(2)
    for (int ii = 0; ii < n; ii += blockSize)
        for (int jj = 0; jj < n; jj += blockSize)
            for (int kk = 0; kk < n; kk += blockSize)
                for (int i = ii; i < std::min(ii + blockSize, n); i++)
                    for (int j = jj; j < std::min(jj + blockSize, n); j++)
                        for (int k = kk; k < std::min(kk + blockSize, n); k++)
                            C[i][j] += A[i][k] * B[k][j];

    return C;
}

/*
 * Compare two matrices to verify correctness
 */
bool compare(const Matrix& A, const Matrix& B, double eps = 1e-6) {
    int n = A.size();

    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++)
            if (std::fabs(A[i][j] - B[i][j]) > eps)
                return false;

    return true;
}

/*
 * Measure execution time of a function
 */
template <typename Func>
double time_function(Func f) {
    auto start = std::chrono::high_resolution_clock::now();
    f();
    auto end = std::chrono::high_resolution_clock::now();
    return std::chrono::duration<double>(end - start).count();
}

int main() {
    const int N = 500;          // Matrix size
    const int BLOCK_SIZE = 32;  // Tile size for blocked version

    std::cout << "Matrix size: " << N << " x " << N << "\n";
    std::cout << "Threads used: " << omp_get_max_threads() << "\n\n";

    // Generate input matrices
    Matrix A = random_matrix(N);
    Matrix B = random_matrix(N);

    Matrix C_serial, C_parallel_rows, C_parallel_blocked;

    // Run and time serial multiplication
    double t_serial = time_function([&]() {
        C_serial = multiply_serial(A, B);
    });

    // Run and time row-wise parallel multiplication
    double t_parallel_rows = time_function([&]() {
        C_parallel_rows = multiply_parallel_rows(A, B);
    });

    // Run and time blocked parallel multiplication
    double t_parallel_blocked = time_function([&]() {
        C_parallel_blocked = multiply_parallel_blocked(A, B, BLOCK_SIZE);
    });

    // Validate results
    bool rows_ok = compare(C_serial, C_parallel_rows);
    bool blocks_ok = compare(C_serial, C_parallel_blocked);

    // Performance report
    std::cout << "===== Performance Report =====\n";
    std::cout << "Serial Time:            " << t_serial << " seconds\n";
    std::cout << "Parallel (Rows) Time:   " << t_parallel_rows << " seconds\n";
    std::cout << "Parallel (Blocked) Time:" << t_parallel_blocked << " seconds\n\n";

    std::cout << "Speedup (Rows):   " << t_serial / t_parallel_rows << "x\n";
    std::cout << "Speedup (Blocked):" << t_serial / t_parallel_blocked << "x\n\n";

    std::cout << "Correctness Check:\n";
    std::cout << "Row-wise Parallel: " << (rows_ok ? "PASS" : "FAIL") << "\n";
    std::cout << "Blocked Parallel:  " << (blocks_ok ? "PASS" : "FAIL") << "\n";

    return 0;
}
