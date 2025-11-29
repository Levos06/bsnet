"""
Utility functions for matrix traversals used in the bsnet module.
"""

from typing import List, Tuple


def diagonal_traverse(matrix: List[List[int]]) -> Tuple[List[int], List[int]]:
    """
    Traverse a 2D array along anti-diagonals (down-left direction) and
    collect elements from even-numbered diagonals, splitting the result
    into two halves.
    """
    if not matrix or not matrix[0]:
        return [], []

    rows = len(matrix)
    cols = len(matrix[0])
    first_half: List[int] = []
    second_half: List[int] = []
    total_diagonals = rows + cols - 1

    for k in range(total_diagonals):
        if k % 2 == 0:
            r = max(0, k - (cols - 1))
            c = k - r

            while r < rows and c >= 0:
                if k < total_diagonals / 2:
                    first_half.append(matrix[r][c])
                else:
                    second_half.append(matrix[r][c])

                r += 1
                c -= 1

    return first_half, second_half

