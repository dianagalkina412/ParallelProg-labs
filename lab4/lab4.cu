#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <iostream>
#include <sstream>
#include <iomanip>
#include <fstream>
#include <filesystem>
#include <chrono>
#include <random>
#include <locale>
using namespace std;

const int MATRIX_SIZE = 256;
const int MAX_MATRIX_SIZE = 2048;
const int BLOCK_SIZE = 4;

void MatrixGeneration(double* M, const int& matrix_size) {
    random_device rd;
    mt19937 g(rd());
    uniform_real_distribution<double> double_dist(-10.0, 10.0);
    for (int i = 0; i < matrix_size; i++) {
        for (int j = 0; j < matrix_size; j++) {
            M[i * matrix_size + j] = double_dist(g);
        }
    }
}

void WriteCSV(const string& filename, const double* M, const int& matrix_size) {
    ofstream out(filename);
    if (!out) {
        throw runtime_error("Unable to open file for writing");
    }

    // Фиксируем формат чисел: точка как разделитель, 15 знаков после запятой
    out << fixed << setprecision(15);
    // устанавливаем локаль, чтобы у дробей всегда был '.'
    out.imbue(locale::classic());
    for (int i = 0; i < matrix_size; i++) {
        out << M[i * matrix_size + 0]; // первое значение в строке
        for (int j = 1; j < matrix_size; j++) {
            out << ',' << M[i * matrix_size + j]; // остальные с запятой
        }

        out << endl; // перевод строки после строки
    }
}

// Функция для преобразования строки в double
double StringToDouble(const string& str) {
    istringstream iss(str);
    double value;
    if (!(iss >> value)) {
        // Обработка ошибки преобразования
        throw runtime_error("Invalid double value in CSV file");
    }

    return value;
}

// Функция для чтения CSV-файла в двумерный массив
void ReadCSV(const string& filename, double*& M, const int& matrix_size) {
    ifstream in(filename);
    if (!in) {
        throw runtime_error("Unable to open file for reading");
    }

    string line;
    for (int i = 0; i < matrix_size; i++) {
        if (!getline(in, line)) {
            throw runtime_error("Not enough rows in CSV file");
        }

        stringstream ss(line);
        string cell;
        for (int j = 0; j < matrix_size; j++) {
            if (!getline(ss, cell, ',')) {
                throw runtime_error("Not enough columns in CSV file");
            }

            M[i * matrix_size + j] = StringToDouble(cell);
        }
    }

    in.close();
}

__global__ void matmul(double* A, double* B, int matrix_size, double* C)
{
    // Base indexes inside A and B
    int ia = (blockDim.y * blockIdx.y) * matrix_size;
    int ib = blockDim.x * blockIdx.x;

    // Subindex inside a "tile"
    int tileidx = matrix_size * threadIdx.y + threadIdx.x;

    // Index in C
    int ic = ia + ib + tileidx;

    double sum = 0.0;
    int aoff = 0, boff = 0;

    // Shared memory for the "tile" sub-matrices of A and B
    __shared__ double as[BLOCK_SIZE][BLOCK_SIZE];
    __shared__ double bs[BLOCK_SIZE][BLOCK_SIZE];

    for (; aoff < matrix_size; aoff += blockDim.x, boff += blockDim.y * matrix_size)
    {
        // Load the "tile" from global memory to shared memory
        as[threadIdx.y][threadIdx.x] = A[ia + aoff + tileidx];
        bs[threadIdx.y][threadIdx.x] = B[ib + boff + tileidx];

        // Wait until the tile is loaded
        __syncthreads();

        // Multiply the two tiles
        for (int k = 0; k < BLOCK_SIZE; k++)
            sum += as[threadIdx.y][k] * bs[k][threadIdx.x];

        // Make sure computation is done before loading the next tile
        __syncthreads();
    }

    C[ic] = sum;
}

int main(int argc, char* argv[])
{
    bool Single_Size = false;
    int Matrix_Size = MATRIX_SIZE;
    bool ReadFile = false;
    if (argc > 1) {
        try {
            Matrix_Size = stoi(argv[1]);
        }
        catch (const exception&) {
            // обработка ошибки
            Matrix_Size = MATRIX_SIZE;
        }

        Single_Size = true;
    }

    if (argc > 2) {
        ReadFile = true;
    }

    ofstream out("Duration.txt", ios::app);
    if (!out.is_open()) {
        throw runtime_error("Unable to open file for writing");
    }

    // ---- Данные ----
    if (Matrix_Size % BLOCK_SIZE != 0) {
        cout << "Error: Matrix_Size (" << Matrix_Size << ") must be a multiple of BLOCK_SIZE (" << BLOCK_SIZE << ")" << endl;
        out << "Error: Matrix_Size (" << Matrix_Size << ") must be a multiple of BLOCK_SIZE (" << BLOCK_SIZE << ")" << endl;
        return 1;
    }

    cout << "Matrix_Size (" << Matrix_Size << ") multiple of BLOCK_SIZE (" << BLOCK_SIZE << ")" << endl;
    out << "Matrix_Size (" << Matrix_Size << ") multiple of BLOCK_SIZE (" << BLOCK_SIZE << ")" << endl;

    // ---- Диагностика устройства ----
    int count = 0;
    cudaError_t e = cudaGetDeviceCount(&count);
    cout << "cudaGetDeviceCount = " << e << " (" << cudaGetErrorString(e) << ")" << endl;
    out << "cudaGetDeviceCount = " << e << " (" << cudaGetErrorString(e) << ")" << endl;
    cout << "devices found: " << count << endl;
    out << "devices found: " << count << endl;

    if (count == 0) {
        cout << "NO CUDA DEVICE DETECTED - this machine has only integrated graphics." << endl;
        out << "NO CUDA DEVICE DETECTED - this machine has only integrated graphics." << endl;
        return 1;
    }

    // Информация о первом устройстве
    cudaDeviceProp prop;
    e = cudaGetDeviceProperties(&prop, 0);
    if (e == cudaSuccess) {
        cout << "GPU: " << prop.name << ", compute capability: " << prop.major << "." << prop.minor << endl;
        out << "GPU: " << prop.name << ", compute capability: " << prop.major << "." << prop.minor << endl;
    }
    else {
        cout << "cudaGetDeviceProperties failed: " << e << " (" << cudaGetErrorString(e) << ")" << endl;
        out << "cudaGetDeviceProperties failed: " << e << " (" << cudaGetErrorString(e) << ")" << endl;
        return 1;
    }

    // ---- События CUDA для замера времени ядра ----
    cudaEvent_t evStart, evStop;
    if (cudaEventCreate(&evStart) != cudaSuccess ||
        cudaEventCreate(&evStop) != cudaSuccess) {
        cout << "cudaEventCreate failed: " << cudaGetErrorString(cudaGetLastError()) << endl;
        out << "cudaEventCreate failed: " << cudaGetErrorString(cudaGetLastError()) << endl;
        return 1;
    }

    do {
        size_t bytes = (size_t)Matrix_Size * Matrix_Size * sizeof(double);
        double* A = (double*)malloc(bytes);
        double* B = (double*)malloc(bytes);
        double* C = (double*)malloc(bytes);
        if (!A || !B || !C) {
            cout << "Host memory allocation failed" << endl;
            out << "Host memory allocation failed" << endl;
            return 1;
        }

        string fn;
        fn = "MatrixA_" + to_string(Matrix_Size) + ".csv";
        if (ReadFile && filesystem::exists(fn)) {
            cout << "Чтение массива A из файла" << endl;
            ReadCSV(fn, A, Matrix_Size);
        }
        else {
            cout << "Генерация массива A случайными значениями" << endl;
            MatrixGeneration(A, Matrix_Size);
            cout << "Сохранение массива A в файл" << endl;
            WriteCSV(fn, A, Matrix_Size);
        }

        fn = "MatrixB_" + to_string(Matrix_Size) + ".csv";
        if (ReadFile && filesystem::exists(fn)) {
            cout << "Чтение массива B из файла" << endl;
            ReadCSV(fn, B, Matrix_Size);
        }
        else {
            cout << "Генерация массива B случайными значениями" << endl;
            MatrixGeneration(B, Matrix_Size);
            cout << "Сохранение массива B в файл" << endl;
            WriteCSV(fn, B, Matrix_Size);
        }

        // ---- Выделение памяти на GPU ----
        double* da = NULL, * db = NULL, * dc = NULL;

        if (cudaMalloc(&da, bytes) != cudaSuccess ||
            cudaMalloc(&db, bytes) != cudaSuccess ||
            cudaMalloc(&dc, bytes) != cudaSuccess) {
            cout << "cudaMalloc failed: " << cudaGetErrorString(cudaGetLastError()) << endl;
            out << "cudaMalloc failed: " << cudaGetErrorString(cudaGetLastError()) << endl;
            cudaFree(da);
            cudaFree(db);
            cudaFree(dc);
            free(A);
            free(B);
            free(C);
            return 1;
        }

        if (cudaMemcpy(da, A, bytes, cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(db, B, bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
            cout << "cudaMemcpy H2D failed: " << cudaGetErrorString(cudaGetLastError()) << endl;
            out << "cudaMemcpy H2D failed: " << cudaGetErrorString(cudaGetLastError()) << endl;
            cudaFree(da);
            cudaFree(db);
            cudaFree(dc);
            free(A);
            free(B);
            free(C);
            return 1;
        }

        // ---- Запуск ядра ----
        dim3 block(BLOCK_SIZE, BLOCK_SIZE);
        dim3 grid(Matrix_Size / BLOCK_SIZE, Matrix_Size / BLOCK_SIZE);

        int cnt = 10;
        double sum_duration = 0.0;
        cout << "Вычисление произведения матриц A и B (" << cnt << " попыток):" << endl;
        for (int i = 0; i <= cnt; i++) {
            // Замеряем время ТОЛЬКО ядра через события CUDA
            cudaEventRecord(evStart);

            matmul<<<grid, block>>>(da, db, Matrix_Size, dc);

            cudaEventRecord(evStop);

            cudaError_t err = cudaGetLastError();
            if (err != cudaSuccess) {
                cout << "CUDA error after kernel launch: " << cudaGetErrorString(err) << endl;
                out << "CUDA error after kernel launch: " << cudaGetErrorString(err) << endl;
                cudaFree(da);
                cudaFree(db);
                cudaFree(dc);
                free(A);
                free(B);
                free(C);
                cudaEventDestroy(evStart);
                cudaEventDestroy(evStop);
                return 1;
            }

            // Дожидаемся завершения ядра и события evStop
            err = cudaEventSynchronize(evStop);
            if (err != cudaSuccess) {
                cout << "Kernel execution error: " << cudaGetErrorString(err) << endl;
                out << "Kernel execution error: " << cudaGetErrorString(err) << endl;
                cudaFree(da);
                cudaFree(db);
                cudaFree(dc);
                free(A);
                free(B);
                free(C);
                cudaEventDestroy(evStart);
                cudaEventDestroy(evStop);
                return 1;
            }

            float ms = 0.0f;
            if (cudaEventElapsedTime(&ms, evStart, evStop) != cudaSuccess) {
                cout << "cudaEventElapsedTime failed: " << cudaGetErrorString(cudaGetLastError()) << endl;
                out << "cudaEventElapsedTime failed: " << cudaGetErrorString(cudaGetLastError()) << endl;
                cudaFree(da);
                cudaFree(db);
                cudaFree(dc);
                free(A);
                free(B);
                free(C);
                cudaEventDestroy(evStart);
                cudaEventDestroy(evStop);
                return 1;
            }

            if (i > 0) {
                sum_duration += ms;
            }

            // Выводим результат
            cout << "Время выполнения попытки №" << i << (i == 0 ? " (warmup)" : "") << ": " << ms << " мс" << endl;
            out << "Время выполнения попытки №" << i << (i == 0 ? " (warmup)" : "") << ": " << ms << " мс" << endl;
        }

        cout << "-------------------------------------" << endl;
        out << "-------------------------------------" << endl;
        cout << "Среднее время выполнения ядра: " << sum_duration / cnt << " мс" << endl;
        out << "Среднее время выполнения ядра: " << sum_duration / cnt << " мс" << endl;

        // ---- Чтение результата ----
        if (cudaMemcpy(C, dc, bytes, cudaMemcpyDeviceToHost) != cudaSuccess) {
            cout << "cudaMemcpy D2H failed: " << cudaGetErrorString(cudaGetLastError()) << endl;
            out << "cudaMemcpy D2H failed: " << cudaGetErrorString(cudaGetLastError()) << endl;
            cudaFree(da);
            cudaFree(db);
            cudaFree(dc);
            free(A);
            free(B);
            free(C);
            return 1;
        }

        fn = "MatrixC_" + to_string(Matrix_Size) + ".csv";
        cout << "Сохранение массива C в файл" << endl;
        WriteCSV(fn, C, Matrix_Size);

        // ---- Освобождение ----
        cudaFree(da);
        cudaFree(db);
        cudaFree(dc);
        free(A);
        free(B);
        free(C);

        Matrix_Size *= 2;
    } while (!Single_Size && Matrix_Size <= MAX_MATRIX_SIZE);

    cudaEventDestroy(evStart);
    cudaEventDestroy(evStop);
    out.close();
    return 0;
}
