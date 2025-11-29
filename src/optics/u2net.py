import numpy as np
from scipy.stats import unitary_group
from tqdm import tqdm
import numpy as np
import matplotlib.pyplot as plt

def T_mn(dim, m, n, phi, theta):
    assert m < n < dim
    T = np.eye(dim, dtype=np.complex128)
    T[m, m] = np.exp(1j * phi) * np.cos(theta)
    T[m, n] = 1j * np.sin(theta)
    T[n, m] = 1j * np.exp(1j * phi) * np.sin(theta)
    T[n, n] = np.cos(theta)
    return T


def decompose(U):
    U = U.copy()
    N = U.shape[0]
    left_thetas = []
    right_thetas = []
    left_phis, right_phis = [], []

    for i in range(1, N):
        if i % 2 != 0:
            for j in range(0, i):
                theta = np.arctan2(np.abs(U[N - j - 1, i - j - 1]), np.abs(U[N - j - 1, i - j]))
                phi = - np.angle(U[N - j - 1, i - j]) + np.angle(U[N - j - 1, i - j - 1]) - np.pi / 2
                T = T_mn(N, i - j - 1, i - j, phi, theta)
                U = U @ T.conj().T
                right_thetas.append((theta, i - j - 1, i - j))
                right_phis.append((phi, i - j - 1, i - j))
        else:
            for j in range(1, i + 1):
                theta = np.arctan2(np.abs(U[N - i + j - 1, j - 1]), np.abs(U[N - i + j - 2, j - 1]))
                phi = - np.angle(U[N - i + j - 2, j - 1]) + np.angle(U[N - i + j - 1, j - 1]) + np.pi / 2
                T = T_mn(N, N - i + j - 2, N - i + j - 1, phi, theta)
                U = T @ U
                left_thetas.append((theta, N - i + j - 2, N - i + j - 1))
                left_phis.append((phi, N - i + j - 2, N - i + j - 1))

    D = U.copy()


    thetas_ordered = left_thetas + right_thetas[::-1]
    phis_ordered = left_phis + right_phis[::-1]

    return left_phis, left_thetas, right_phis[::-1], right_thetas[::-1], D



import numpy as np

def generate_patterns(N):
    if N % 2 == 0:
        true_pairs = [(i, i+1) for i in range(0, N, 2)]
        false_pairs = [(i, i+1) for i in range(1, N-1, 2)]
    else:
        true_pairs = [(i, i+1) for i in range(0, N-1, 2)]
        false_pairs = [(i, i+1) for i in range(1, N, 2)]
    return {True: true_pairs, False: false_pairs}

def reorganize_array(arr, N, var='tp'):
    n = len(arr)
    used = [False] * n
    result = []
    toggle = True

    patterns = generate_patterns(N)

    while not all(used):

        group = []
        for p in patterns[toggle]:
            # ищем элемент с нужной парой, начиная с начала
            for idx, item in enumerate(arr):
                if not used[idx] and (item[1], item[2]) == p:
                    group.append(item[0])
                    used[idx] = True
                    break
        if group:
            result.append(group)
        toggle = not toggle

    return result


if __name__ == "__main__":
    #g = [13, 14, 17, 22, 15, 18, 23, 16, 19, 24, 1, 20, 25, 2, 21, 26, 3, 7, 27, 4, 8, 28, 5, 9, 11, 6, 10, 12]
    #g = [10, 12, 16, 11, 13, 17, 14, 18, 1, 15, 19, 2, 20, 3, 6, 21, 4, 7, 5, 8, 9]

    N = 8
    U = unitary_group.rvs(N)

    left_thetas, left_phis, right_phis, right_thetas, D = decompose(U)
    # print(phis_ordered, "\n", thetas_ordered, "\n")
    # СТРОЧКОЙ НИЖЕ ЧЕТКИЙ ПОРЯДОК ПАРАМЕТРОВ ДЛЯ ПЕРЕДАЧИ В ФУНКЦИЮ РЕОРГАНИЗАЦИИ  !!!!! ЭТО ОШИБКА, ОШИБКА !!!!! left_thetas[::-1] ---> left_thetas
    #print([i[1] for i in right_thetas[::-1]], [i[1] for i in left_thetas[::-1]])


    arr = [(13, 0, 1), (14, 2, 3), (15, 1, 2), (16, 0, 1), (17, 4, 5), (18, 3, 4), (19, 2, 3), (20, 1, 2), (21, 0, 1), (22, 6, 7), (23, 5, 6), (24, 4, 5), (25, 3, 4), (26, 2, 3), (27, 1, 2), (28, 0, 1), (1, 6, 7), (2, 5, 6), (3, 4, 5), (4, 3, 4), (5, 2, 3), (6, 1, 2), (7, 6, 7), (8, 5, 6), (9, 4, 5), (10, 3, 4), (11, 6, 7), (12, 5, 6)]
    

    #arr = [(3, 0, 1), (2, 0, 1), (1, 1, 2)]


    print(reorganize_array(arr, 8))


    '''
    """ПРОВЕРКА НА РАБОТОСПОСОБНОСТЬ"""
    U_ = np.eye(N)
    for T in [T_mn(N, phi[1], phi[2], phi[0], theta[0]) for phi, theta in zip(left_phis, left_thetas)][::-1]:
        U_ = T.conj().T @ U_
    U_ = U_ @ D
    for T in [T_mn(N, phi[1], phi[2], phi[0], theta[0]) for phi, theta in zip(right_phis, right_thetas)]:
        U_ = U_ @ T
        
    #print(round(np.linalg.norm(U - U_), 9))
    """РАБОТАЕТ"""
    '''
    # print([(phi[1], phi[2]) for phi in right_phis])
    # print([(phi[1], phi[2]) for phi in new_left_phis][::-1])

