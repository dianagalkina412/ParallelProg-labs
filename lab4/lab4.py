import pandas as pd
import numpy as np

def fill_matrix(filename, size):
    # Читаем CSV в DataFrame и преобразуем в массив NumPy
    return pd.read_csv(filename, header=None).values.reshape(size, size).astype(float)

def check(size):
    a = fill_matrix(f"MatrixA_{size}.csv", size)
    b = fill_matrix(f"MatrixB_{size}.csv", size)
    c = fill_matrix(f"MatrixC_{size}.csv", size)
    ab = a @ b
    print(f"Размер {size}x{size}")
    # Точное совпадение поэлементно
    count_equal = np.sum(c == ab)
    print("Количество совпадающих элементов:", count_equal)
    # Сравнение с допуском
    print("Матрицы близки (с допуском):", np.allclose(c, ab, rtol=1e-10, atol=1e-8))

def main():
    for size in (256, 512, 1024, 2048):
        check(size)

if __name__ == '__main__':
    main()
