#include <stdio.h>
#include <thread>

#include "CycleTimer.h"

// 0 — разбиение на равные блоки (пункты 1-2)
// 1 — чередование строк (пункты 4-5, целевое решение)
#define USE_INTERLEAVED 1

typedef struct {
    float x0, x1;
    float y0, y1;
    unsigned int width;
    unsigned int height;
    int maxIterations;
    int* output;
    int threadId;
    int numThreads;
} WorkerArgs;

extern void mandelbrotSerial(
    float x0, float y0, float x1, float y1,
    int width, int height,
    int startRow, int numRows,
    int maxIterations,
    int output[]);

extern int useInterleaved = USE_INTERLEAVED;
//
// workerThreadStart --
//
void workerThreadStart(WorkerArgs* const args) {

    double startTime = CycleTimer::currentSeconds();

#if USE_INTERLEAVED
    // Пункт 4: чередование строк.
    // Поток i берёт строки i, i + numThreads, i + 2*numThreads, ...
    // Строки чередуются, поэтому вычислительно "тяжёлые" строки
    // (проходящие через множество) распределяются между потоками
    // почти равномерно при любом числе потоков и на обоих view.
    // Синхронизация не нужна: диапазоны строк не пересекаются.
    for (unsigned int row = args->threadId; row < args->height; row += args->numThreads) {
        mandelbrotSerial(
            args->x0, args->y0, args->x1, args->y1,
            args->width, args->height,
            row, 1,
            args->maxIterations,
            args->output);
    }
#else
    // Пункты 1-2: разбиение на равные блоки строк.
    // При 2 потоках это в точности "верхняя половина / нижняя половина".
    unsigned int rowsPerThread = args->height / args->numThreads;
    int startRow = args->threadId * rowsPerThread;
    int numRows = rowsPerThread;
    if (args->threadId == args->numThreads - 1) {
        numRows += args->height % args->numThreads;
    }

    mandelbrotSerial(
        args->x0, args->y0, args->x1, args->y1,
        args->width, args->height,
        startRow, numRows,
        args->maxIterations,
        args->output);
#endif

    double endTime = CycleTimer::currentSeconds();

    // Пункт 3: время работы каждого потока
    printf("[mandelbrot thread %d]:\t\t[%.3f] ms\n",
        args->threadId, (endTime - startTime) * 1000);
}

//
// MandelbrotThread --
//
void mandelbrotThread(
    int numThreads,
    float x0, float y0, float x1, float y1,
    int width, int height,
    int maxIterations, int output[])
{
    static constexpr int MAX_THREADS = 32;

    if (numThreads > MAX_THREADS)
    {
        fprintf(stderr, "Error: Max allowed threads is %d\n", MAX_THREADS);
        exit(1);
    }

    std::thread workers[MAX_THREADS];
    WorkerArgs args[MAX_THREADS];

    for (int i = 0; i < numThreads; i++) {
        args[i].x0 = x0;
        args[i].y0 = y0;
        args[i].x1 = x1;
        args[i].y1 = y1;
        args[i].width = width;
        args[i].height = height;
        args[i].maxIterations = maxIterations;
        args[i].numThreads = numThreads;
        args[i].output = output;
        args[i].threadId = i;
    }

    // Создаём numThreads-1 потоков, главный поток работает как поток 0
    for (int i = 1; i < numThreads; i++) {
        workers[i] = std::thread(workerThreadStart, &args[i]);
    }

    workerThreadStart(&args[0]);

    for (int i = 1; i < numThreads; i++) {
        workers[i].join();
    }
}
