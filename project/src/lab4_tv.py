import numpy as np

from src.operators import grad_xy, divergence


def tv_value(I, lam_tv, eps=5e-3):
    gx, gy = grad_xy(I)
    mag = np.sqrt(gx * gx + gy * gy + eps * eps)
    return float(lam_tv * np.sum(mag))


def tv_grad(I, lam_tv, eps=5e-3):
    gx, gy = grad_xy(I)
    mag = np.sqrt(gx * gx + gy * gy + eps * eps)
    px = gx / mag
    py = gy / mag
    return -lam_tv * divergence(px, py)


def energy_tv(I, noisy, lam_tv, eps=5e-3):
    fit = 0.5 * float(np.sum((I - noisy) ** 2))
    return fit + tv_value(I, lam_tv, eps)


def energy_tv_grad(I, noisy, lam_tv, eps=5e-3):
    return (I - noisy) + tv_grad(I, lam_tv, eps)


def nesterov_tv(noisy, lam_tv, eps=5e-3, max_iter=500, tol=1e-6):
    L = 1.0 + 8.0 * lam_tv / eps
    h = 1.0 / L
    mu = 1.0
    beta = ((np.sqrt(L) - np.sqrt(mu)) / (np.sqrt(L) + np.sqrt(mu))) ** 2

    I = noisy.copy()
    I_prev = I.copy()
    n_f = n_grad = 0
    rows = []
    converged = False

    for k in range(1, max_iter + 1):
        Y = I + beta * (I - I_prev)
        g = energy_tv_grad(Y, noisy, lam_tv, eps)
        n_grad += 1
        g_norm = float(np.linalg.norm(g))
        I_new = Y - h * g

        e_k = energy_tv(I, noisy, lam_tv, eps)
        n_f += 1
        rows.append(
            {
                "k": k - 1,
                "E": e_k,
                "grad": g_norm,
                "n_f": n_f,
                "n_grad": n_grad,
            }
        )

        if g_norm <= tol:
            converged = True
            break

        I_prev, I = I, I_new

    return {
        "I": I,
        "iterations": len(rows) - 1,
        "n_f": n_f,
        "n_grad": n_grad,
        "E": energy_tv(I, noisy, lam_tv, eps),
        "grad": rows[-1]["grad"],
        "converged": converged,
        "rows": rows,
    }
