"""Small dense perspective SDP. Only proposes candidates for check.py."""
import numpy as np
from scipy import sparse
import clarabel


def solve(tasks):
    # Each independent upper triangle is packed column by column, with raw
    # entries as variables. Clarabel's PSD cone scales off-diagonals by sqrt(2).
    h = np.array([cap for _, cap in tasks], dtype=float)
    idx, cost, cones, entries = [], [], [], []
    for l, (D, _) in enumerate(tasks[0][0]):
        m, n = D.shape
        J = np.empty((m+n, m+n), int)
        for j in range(m+n):
            for i in range(j+1):
                J[i, j] = J[j, i] = len(cost)
                cost.append(float(i == j and i < m))
        idx.append((m, J))
        for size, sign in [(m+n, -1), (m, 1)]:
            cones.append(clarabel.PSDTriangleConeT(size))
            for j in range(size):
                for i in range(j+1):
                    entries.append((J[i, j], sign*(1 if i == j else np.sqrt(2)),
                                    float(i == j and sign == 1)))
    N = len(cost)
    A = np.zeros((len(tasks), N))
    for r, (blocks, _) in enumerate(tasks):
        for (D, G), (m, J) in zip(blocks, idx):
            h[r] -= np.sum((D @ G)*D)
            A[r, J[:m, m:]] = -2*D @ G
            np.add.at(A[r], J[m:, m:], G)
    eq = sparse.csc_matrix(([a for _, a, _ in entries],
                            (range(len(entries)), [j for j, _, _ in entries])),
                           shape=(len(entries), N))
    settings = clarabel.DefaultSettings()
    settings.max_threads = 1
    settings.verbose = False
    settings.max_iter = 100
    settings.direct_solve_method = "qdldl"
    settings.chordal_decomposition_enable = False
    sol = clarabel.DefaultSolver(sparse.csc_matrix((N, N)), np.array(cost),
           sparse.vstack([sparse.csc_matrix(A), eq], format="csc"),
           np.r_[h, [b for _, _, b in entries]],
           [clarabel.NonnegativeConeT(len(tasks))]+cones, settings).solve()
    if str(sol.status) not in ("Solved", "AlmostSolved"):
        return str(sol.status), [], []
    blocks = []
    for m, J in idx:
        Y = np.array(sol.x)[J]
        blocks.append((Y[:m, :m], Y[:m, m:]))
    return str(sol.status), blocks, np.maximum(0., sol.z[:len(tasks)])
