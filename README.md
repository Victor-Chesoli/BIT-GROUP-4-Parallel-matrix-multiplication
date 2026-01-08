# Parallel matrix multiplication

# Description
This project focuses on how to use multiple threads for optimization of a matrix-matrix multiplication to gain better performance. C++ and OpenMP library will be used to compare performance and speedup.

## Features
-	Serial matrix multiplication
- Parallel row-wise matrix multiplication
-	Parallel blocked (tiled) matrix multiplication
-	Execution time measurement
-	Performance comparison and correctness verification

  ## How to compile
  Make sure you have a compiler that supports OpenMP (CodeBlocks with MinGW suite).
The -fopenmp flag is required to enable OpenMP parallelization. It should be ensured that OpenMP is enabled by:
1.	Open the project; go to the project tab and select build options.
2.	Select the project name at the top of the list and not the debug or release.
3.	Go to compiler flags under compiler settings and check “enable OpenMP support” if present in the compiler flags.
4.	If “enable OpenMP support” is not present in the compiler flags add ‘-fopenmp’ line in the other compiler options tab.
5.	Select the linker settings after and add ‘-fopenmp’ line under the other linker options then click ok to save. 

## How to run
After successful compilation, build and run the program; The program will:
1.	Generate random input matrices
2.	Execute serial and parallel matrix multiplications
3.	Measure execution time
4.	Display speedup and correctness results
