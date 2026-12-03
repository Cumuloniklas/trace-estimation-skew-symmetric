import numpy as np

def hutchinson(A, m, rng, dist="gaussian"):
    n = A.shape[0]
    if dist == "gaussian":
        G = rng.standard_normal((n, m))
    elif dist == "rademacher":
        G = rng.choice([-1.0, 1.0], size=(n, m))
    else:
        raise ValueError(dist)
    return np.sum(G * (A @ G)) / m

def hutchpp(A, m, rng, dist="gaussian"):
    n = A.shape[0]
    k = m // 3
    s = m - 2 * k
    if dist == "gaussian":
        S = rng.standard_normal((n, k))
        G = rng.standard_normal((n, s))
    elif dist == "rademacher":
        S = rng.choice([-1.0, 1.0], size=(n, k))
        G = rng.choice([-1.0, 1.0], size=(n, s))
    Q, _ = np.linalg.qr(A @ S, mode='reduced')
    t1 = np.sum(Q * (A @ Q))
    G_proj = G - Q @ (Q.T @ G)
    t2 = np.sum(G_proj * (A @ G_proj)) / s
    return t1 + t2

def sym_hutchpp(A, m, rng, dist="gaussian"):
    """Fair budget: 2k matvecs for A_s*Omega, k for A*Q, s for residual. Total = 3k + s = m."""
    n = A.shape[0]
    k = m // 4
    s = m - 3 * k
    if dist == "gaussian":
        Omega = rng.standard_normal((n, k))
        G = rng.standard_normal((n, s))
    elif dist == "rademacher":
        Omega = rng.choice([-1.0, 1.0], size=(n, k))
        G = rng.choice([-1.0, 1.0], size=(n, s))
    As_Omega = 0.5 * (A @ Omega + A.T @ Omega)
    Q, _ = np.linalg.qr(As_Omega, mode='reduced')
    t1 = np.sum(Q * (A @ Q))
    G_proj = G - Q @ (Q.T @ G)
    t2 = np.sum(G_proj * (A @ G_proj)) / s
    return t1 + t2

def xtrace_fair(A, m, rng):
    """
    Fair matvec budget m: uses m_vec = m // 2 test vectors (m/2 matvecs with A, m/2 with A^T).
    Uses leave-one-out Q_(i) = orth(Y_{-i}) with spherical normalization.
    """
    n = A.shape[0]
    m_vec = m // 2
    Omega = rng.standard_normal((n, m_vec))
    Y = A @ Omega
    est = 0.0
    for i in range(m_vec):
        idx = [j for j in range(m_vec) if j != i]
        Q_i, _ = np.linalg.qr(Y[:, idx], mode='reduced')
        w_i = Omega[:, i]
        z_i = w_i - Q_i @ (Q_i.T @ w_i)
        norm_z = np.linalg.norm(z_i)
        if norm_z > 0:
            z_i = z_i * (np.sqrt(n - (m_vec - 1)) / norm_z)
        t1 = np.sum(Q_i * (A @ Q_i))
        t2 = z_i @ (A @ z_i)
        est += (t1 + t2)
    return est / m_vec

def bootstrap_ratio_ci(e_num, e_den, n_boot=500, seed=0):
    rng = np.random.default_rng(seed)
    n = len(e_num)
    ratios = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        ratios.append(np.mean(e_num[idx]) / np.mean(e_den[idx]))
    return np.percentile(ratios, [2.5, 97.5])

def main():
    n, m, n_trials = 200, 30, 200
    rng_mat = np.random.default_rng(123)
    evals = np.exp(-0.2 * np.arange(n))
    U, _ = np.linalg.qr(rng_mat.standard_normal((n, n)))
    S_dense = (U * evals) @ U.T
    S_dense /= np.linalg.norm(S_dense, 'fro')

    S_diag = np.diag(evals)
    S_diag /= np.linalg.norm(S_diag, 'fro')

    R = rng_mat.standard_normal((n, n))
    K = 0.5 * (R - R.T)
    K /= np.linalg.norm(K, 'fro')

    print("=== 1. FAIR XTRACE & SKETCH-VERTEILUNG (GAUSSIAN vs RADEMACHER) ===")
    for name, S, dist in [
        ("Dense S, Gaussian", S_dense, "gaussian"),
        ("Dense S, Rademacher", S_dense, "rademacher"),
        ("Diag S, Rademacher", S_diag, "rademacher"),
    ]:
        true_tr = np.trace(S)
        print(f"\n--- {name} (n={n}, m={m}) ---")
        for gamma in [0.0, 100.0]:
            A = S + gamma * K
            rng = np.random.default_rng(999)
            eh, ehpp, esh, ext = [], [], [], []
            for _ in range(n_trials):
                eh.append((hutchinson(A, m, rng, dist) - true_tr)**2)
                ehpp.append((hutchpp(A, m, rng, dist) - true_tr)**2)
                esh.append((sym_hutchpp(A, m, rng, dist) - true_tr)**2)
                if dist == "gaussian":
                    ext.append((xtrace_fair(A, m, rng) - true_tr)**2)
            eh, ehpp, esh = np.array(eh), np.array(ehpp), np.array(esh)
            if np.mean(eh) > 1e-25:
                ci_lo, ci_hi = bootstrap_ratio_ci(ehpp, eh)
                ratio_str = f"{np.mean(ehpp)/np.mean(eh):.3f} [{ci_lo:.2f}, {ci_hi:.2f}]"
            else:
                ratio_str = "inf (Hutch=0)"
            xt_str = f"{np.mean(ext):.3e}" if dist == "gaussian" else "N/A"
            print(f"gamma={gamma:5.1f} | Hutch={np.mean(eh):.3e} | Hutch++={np.mean(ehpp):.3e} (Ratio {ratio_str}) | Sym-H++={np.mean(esh):.3e} | XTrace(fair)={xt_str}")

if __name__ == "__main__":
    main()
