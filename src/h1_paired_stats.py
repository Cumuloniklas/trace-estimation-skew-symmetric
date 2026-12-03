import numpy as np
from h1_erweitert import hutchinson, hutchpp, sym_hutchpp, xtrace_fair, bootstrap_ratio_ci

def main():
    n, m, n_trials = 200, 30, 300
    rng_mat = np.random.default_rng(123)
    evals = np.exp(-0.2 * np.arange(n))
    U, _ = np.linalg.qr(rng_mat.standard_normal((n, n)))
    S = (U * evals) @ U.T
    S /= np.linalg.norm(S, 'fro')
    R = rng_mat.standard_normal((n, n))
    K = 0.5 * (R - R.T)
    K /= np.linalg.norm(K, 'fro')
    true_tr = np.trace(S)

    for gamma in [0.0, 100.0]:
        A = S + gamma * K
        ests = {k: [] for k in ["Hutch", "Hutch++", "Sym-H++", "XTrace"]}
        for t in range(n_trials):
            # Paired: same seed per trial for each method
            ests["Hutch"].append(hutchinson(A, m, np.random.default_rng(10000 + t), "gaussian"))
            ests["Hutch++"].append(hutchpp(A, m, np.random.default_rng(10000 + t), "gaussian"))
            ests["Sym-H++"].append(sym_hutchpp(A, m, np.random.default_rng(10000 + t), "gaussian"))
            ests["XTrace"].append(xtrace_fair(A, m, np.random.default_rng(10000 + t)))
        print(f"\n=== Paired Stats: n={n}, m={m}, gamma={gamma} (n_trials={n_trials}) ===")
        errs = {}
        for k, v in ests.items():
            v = np.array(v)
            bias2 = (np.mean(v) - true_tr)**2
            var = np.var(v, ddof=1)
            mse = np.mean((v - true_tr)**2)
            errs[k] = (v - true_tr)**2
            print(f"{k:8s} | Bias^2={bias2:.3e} | Var={var:.3e} | MSE={mse:.3e}")
        for num, den in [("Hutch++", "Hutch"), ("XTrace", "Hutch"), ("Sym-H++", "Hutch++")]:
            ci_lo, ci_hi = bootstrap_ratio_ci(errs[num], errs[den], n_boot=1000, seed=42)
            print(f"Paired Ratio {num}/{den}: {np.mean(errs[num])/np.mean(errs[den]):.3f} (95% CI [{ci_lo:.3f}, {ci_hi:.3f}])")

if __name__ == "__main__":
    main()
