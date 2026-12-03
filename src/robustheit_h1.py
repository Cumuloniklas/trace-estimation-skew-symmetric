import numpy as np

def hutchinson(A, m, rng):
    n = A.shape[0]
    G = rng.standard_normal((n, m))
    return np.sum(G * (A @ G)) / m

def hutchpp(A, m, rng):
    n = A.shape[0]
    k = m // 3
    s = m - 2 * k
    S = rng.standard_normal((n, k))
    G = rng.standard_normal((n, s))
    Q, _ = np.linalg.qr(A @ S, mode='reduced')
    t1 = np.sum(Q * (A @ Q))
    G_proj = G - Q @ (Q.T @ G)
    t2 = np.sum(G_proj * (A @ G_proj)) / s
    return t1 + t2

def sym_hutchpp(A, m, rng):
    """Uses A_s = 0.5*(A + A^T) for Q (2k matvecs), A for tr(Q^T A Q) (k matvecs), A for residual (s matvecs). Total = 3k + s = m."""
    n = A.shape[0]
    k = m // 4
    s = m - 3 * k
    Omega = rng.standard_normal((n, k))
    G = rng.standard_normal((n, s))
    As_Omega = 0.5 * (A @ Omega + A.T @ Omega)
    Q, _ = np.linalg.qr(As_Omega, mode='reduced')
    t1 = np.sum(Q * (A @ Q))
    G_proj = G - Q @ (Q.T @ G)
    t2 = np.sum(G_proj * (A @ G_proj)) / s
    return t1 + t2

def make_S(n, spectrum_type, rng):
    if spectrum_type == "exp":
        evals = np.exp(-0.2 * np.arange(n))
    elif spectrum_type == "power":
        evals = (np.arange(1, n + 1, dtype=float)) ** (-2.0)
    elif spectrum_type == "flat":
        evals = np.ones(n)
    else:
        raise ValueError(spectrum_type)
    U, _ = np.linalg.qr(rng.standard_normal((n, n)))
    S = (U * evals) @ U.T
    S = S / np.linalg.norm(S, 'fro')
    return S

def eval_methods(A, true_tr, m, n_trials, seed):
    rng = np.random.default_rng(seed)
    e_h, e_hpp, e_shpp = [], [], []
    for _ in range(n_trials):
        e_h.append((hutchinson(A, m, rng) - true_tr)**2)
        e_hpp.append((hutchpp(A, m, rng) - true_tr)**2)
        e_shpp.append((sym_hutchpp(A, m, rng) - true_tr)**2)
    def stats(arr):
        arr = np.array(arr)
        return np.mean(arr), 1.96 * np.std(arr, ddof=1) / np.sqrt(len(arr))
    return stats(e_h), stats(e_hpp), stats(e_shpp)

def main():
    n_trials = 250
    print("=== 1. ROBUSTHEIT: SPEKTREN, DIMENSIONEN, BUDGETS ===")
    configs = [
        (100, 18, "exp"),
        (300, 30, "exp"),
        (200, 60, "exp"),
        (200, 30, "power"),
        (200, 30, "flat"),
    ]
    for n, m, spec in configs:
        rng_mat = np.random.default_rng(42 + n + m)
        S = make_S(n, spec, rng_mat)
        R = rng_mat.standard_normal((n, n))
        K = 0.5 * (R - R.T)
        K = K / np.linalg.norm(K, 'fro')
        true_tr = np.trace(S)
        print(f"\nConfig: n={n}, m={m}, spectrum={spec}")
        print(f"{'gamma':>6} | {'Hutch MSE ± CI':>21} | {'Hutch++ MSE ± CI':>21} | {'Ratio H++/H':>11} | {'Sym-H++ MSE ± CI':>21}")
        for gamma in [0.0, 10.0, 100.0]:
            A = S + gamma * K
            (mh, ch), (mhpp, chpp), (msh, csh) = eval_methods(A, true_tr, m, n_trials, seed=1000)
            print(f"{gamma:6.1f} | {mh:9.3e} ± {ch:8.2e} | {mhpp:9.3e} ± {chpp:8.2e} | {mhpp/mh:11.3f} | {msh:9.3e} ± {csh:8.2e}")

    print("\n=== 2. AKTIVER WIDERLEGUNGSVERSUCH: GEMEINSAMER UNTERRAUM (R1) ===")
    n, m = 200, 30
    rng_mat = np.random.default_rng(777)
    u = rng_mat.standard_normal(n); u /= np.linalg.norm(u)
    v = rng_mat.standard_normal(n); v -= (u @ v) * u; v /= np.linalg.norm(v)
    S_r1 = np.outer(u, u)
    K_r1 = (np.outer(u, v) - np.outer(v, u)) / np.sqrt(2.0)
    true_tr = np.trace(S_r1)
    for gamma in [0.0, 100.0]:
        A = S_r1 + gamma * K_r1
        (mh, ch), (mhpp, chpp), (msh, csh) = eval_methods(A, true_tr, m, n_trials, seed=2000)
        print(f"R1 gamma={gamma:5.1f} | Hutch={mh:.3e} | Hutch++={mhpp:.3e} (Ratio={mhpp/mh:.3e}) | Sym-H++={msh:.3e}")

if __name__ == "__main__":
    main()
