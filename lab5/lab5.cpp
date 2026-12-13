#include <algorithm>
#include "CycleTimer.h"

extern void mandelbrotSerial(
    float x0, float y0, float x1, float y1,
    int width, int height,
    int startRow, int numRows,
    int maxIterations,
    int output[]);

extern void mandelbrotThread(
    int numThreads,
    float x0, float y0, float x1, float y1,
    int width, int height,
    int maxIterations,
    int output[]);

extern void writePPMImage(
    int* data,
    int width, int height,
    const char* filename,
    int maxIterations);

extern int useInterleaved;

void scaleAndShift(float& x0, float& x1, float& y0, float& y1, float scale, float shiftX, float shiftY)
{
    x0 *= scale;
    x1 *= scale;
    y0 *= scale;
    y1 *= scale;
    x0 += shiftX;
    x1 += shiftX;
    y0 += shiftY;
    y1 += shiftY;
}

bool verifyResult(int* gold, int* result, int width, int height) {
    for (int i = 0; i < height; i++) {
        for (int j = 0; j < width; j++) {
            if (gold[i * width + j] != result[i * width + j]) {
                printf("Mismatch : [%d][%d], Expected : %d, Actual : %d\n", i, j, gold[i * width + j], result[i * width + j]);
                return 0;
            }
        }
    }

    return 1;
}

// Применить настройки view к копии координат
void applyView(int viewIndex, float& x0, float& x1, float& y0, float& y1) {
    if (viewIndex == 2) {
        float scaleValue = .015f;
        float shiftX = -.986f;
        float shiftY = .30f;
        scaleAndShift(x0, x1, y0, y1, scaleValue, shiftX, shiftY);
    }
}

int main(int argc, char** argv) {
    const unsigned int width = 1600;
    const unsigned int height = 1200;
    const int maxIterations = 256;

    // Базовые координаты (view 1)
    const float baseX0 = -2, baseX1 = 1, baseY0 = -1, baseY1 = 1;

    // Список конфигураций: 1 записываем как "последовательный" запуск
    const int threadCounts[] = { 1, 2, 3, 4, 5, 6, 7, 8, 16 };
    const int numThreadConfigs = sizeof(threadCounts) / sizeof(threadCounts[0]);
    const int viewIndices[] = { 1, 2 };
    const int numViews = sizeof(viewIndices) / sizeof(viewIndices[0]);

    const char* csvFilename;
    if (useInterleaved == 0) {
        csvFilename = "mandelbrot_benchmark_block.csv";
    }
    else {
        csvFilename = "mandelbrot_benchmark_interleaved.csv";
    }

    int* output_serial = new int[width * height];
    int* output_thread = new int[width * height];

    FILE* csv = fopen(csvFilename, "w");
    if (!csv) {
        fprintf(stderr, "Error: cannot open %s for writing\n", csvFilename);
        return 1;
    }
    fprintf(csv, "view,threads,speedup,serial_ms,parallel_ms\n");

    for (int v = 0; v < numViews; v++) {
        int viewIndex = viewIndices[v];

        float x0 = baseX0, x1 = baseX1, y0 = baseY0, y1 = baseY1;
        applyView(viewIndex, x0, x1, y0, y1);

        printf("\n===== VIEW %d =====\n", viewIndex);

        // Последовательный запуск (эталон)
        double minSerial = 1e30;
        for (int i = 0; i < 5; ++i) {
            memset(output_serial, 0, width * height * sizeof(int));
            double startTime = CycleTimer::currentSeconds();
            mandelbrotSerial(x0, y0, x1, y1, width, height, 0, height, maxIterations, output_serial);
            double endTime = CycleTimer::currentSeconds();
            minSerial = std::min(minSerial, endTime - startTime);
        }

        printf("[mandelbrot serial]:\t\t[%.3f] ms\n", minSerial * 1000);

        char ppmName[64];
        snprintf(ppmName, sizeof(ppmName), "mandelbrot-serial-view%d.ppm", viewIndex);
        writePPMImage(output_serial, width, height, ppmName, maxIterations);

        // Строка для последовательного запуска: threads = 1, speedup = 1
        fprintf(csv, "%d,1,%.3f,%.3f,%.3f\n", viewIndex, 1.0, minSerial * 1000, minSerial * 1000);

        // Многопоточные прогоны
        for (int t = 1; t < numThreadConfigs; t++) {
            int numThreads = threadCounts[t];

            double minThread = 1e30;
            for (int i = 0; i < 5; ++i) {
                memset(output_thread, 0, width * height * sizeof(int));
                double startTime = CycleTimer::currentSeconds();
                mandelbrotThread(numThreads, x0, y0, x1, y1, width, height, maxIterations, output_thread);
                double endTime = CycleTimer::currentSeconds();
                minThread = std::min(minThread, endTime - startTime);
            }

            printf("[mandelbrot thread x%d]:\t\t[%.3f] ms\n", numThreads, minThread * 1000);

            char ppmName[64];
            snprintf(ppmName, sizeof(ppmName), "mandelbrot-thread_%d-view%d.ppm", numThreads, viewIndex);
            writePPMImage(output_thread, width, height, ppmName, maxIterations);

            if (!verifyResult(output_serial, output_thread, width, height)) {
                printf("Error : Output from threads does not match serial output\n");
                delete[] output_serial;
                delete[] output_thread;
                fclose(csv);
                return 1;
            }

            double speedup = minSerial / minThread;
            printf("\t\t\t\t(%.2fx speedup from %d threads)\n", speedup, numThreads);

            fprintf(csv, "%d,%d,%.3f,%.3f,%.3f\n", viewIndex, numThreads, speedup, minSerial * 1000, minThread * 1000);
        }
    }

    fclose(csv);
    printf("\nResults saved to %s\n", csvFilename);

    delete[] output_serial;
    delete[] output_thread;

    return 0;
}
