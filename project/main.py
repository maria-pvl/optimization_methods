import sys
import numpy as np
import matplotlib.pyplot as plt

from src.variant import SEED, NOISE_SIGMA, X0, DELTA0, EPS, LAMBDA0, SIMPLEX_EDGE, SIZE
from src.image import clean_image, add_noise, save_png, show_ascii
from src.metrics import mse, psnr
from src.filters import gaussian_blur, bilateral_filter
from src.oracle import Oracle
from src.lab1_svenn import svenn
from src.lab2_search import dichotomy, golden_section
from src.lab3_nelder_mead import nelder_mead, LO as LO2, HI as HI2
from src.lab3_powell1 import powell
from src.operators import energy, energy_grad
from src.lab4_gradient import gradient_method, tikhonov_exact
from src.lab5_constrained import projected_gradient, penalty_method, violation, project
from src.lab4_tv import nesterov_tv, energy_tv

LO, HI = 0.05, 8.0


def prepare():
    clean = clean_image(SIZE)
    raw, noisy = add_noise(clean, NOISE_SIGMA, SEED)
    return clean, raw, noisy


def objective_1d(noisy, clean):
    def f(sigma):
        clamped = min(max(sigma, LO), HI)
        value = mse(gaussian_blur(noisy, clamped), clean)
        return value + 1000.0 * (sigma - clamped) ** 2

    return f


def objective_2d(noisy, clean):
    def f(theta):
        point = np.asarray(theta, dtype=float)
        clamped = np.clip(point, LO2, HI2)
        value = mse(bilateral_filter(noisy, clamped[0], clamped[1]), clean)
        gap = point - clamped
        return value + 1000.0 * float(gap @ gap)

    return f


def run_lab1():
    clean, raw, noisy = prepare()
    save_png(clean, "outputs/00_clean.png")
    save_png(noisy, "outputs/00_noisy.png")

    print("=== Лабораторна 1: метод Свенна ===")
    print(f"MSE шумного = {mse(noisy, clean):.8f}")
    print(f"PSNR шумного = {psnr(noisy, clean):.4f} dB")

    oracle = Oracle(objective_1d(noisy, clean))
    res = svenn(oracle, X0, DELTA0, LO, HI)

    print(f"\n{'k':>2} {'x_k':>9} {'f(x_k)':>12} {'Delta':>9} {'p':>2}  Коментар")
    for r in res["rows"]:
        print(
            f"{r['k']:>2} {r['x']:>9.4f} {r['f']:>12.8f} {r['delta']:>9.4f} {r['p']:>2}  {r['comment']}"
        )
    print(f"\nвідрізок = [{res['a']:.4f}, {res['b']:.4f}]")
    print(f"довжина  = {res['b'] - res['a']:.4f}")
    print(f"N_f      = {res['n_f']}")

    grid = np.linspace(LO, HI, 200)
    values = [oracle.peek(s) for s in grid]
    plt.figure(figsize=(9, 5))
    plt.plot(grid, values, label="f(sigma)")
    plt.scatter(
        [r["x"] for r in res["rows"]],
        [r["f"] for r in res["rows"]],
        color="red",
        zorder=5,
        label="пробні точки Свенна",
    )
    plt.axvspan(
        res["a"],
        res["b"],
        alpha=0.2,
        color="green",
        label=f"відрізок [{res['a']:.3f}, {res['b']:.3f}]",
    )
    plt.xscale("log")
    plt.xlabel("sigma – сила розмиття")
    plt.ylabel("f(sigma) = MSE")
    plt.title("Лабораторна 1: локалізація мінімуму методом Свенна")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.savefig("outputs/lab1_svenn.png", dpi=150, bbox_inches="tight")
    plt.close()
    return res


def run_lab2(bracket):
    clean, raw, noisy = prepare()
    a0, b0 = bracket["a"], bracket["b"]

    print("\n=== Лабораторна 2: дихотомія та золотий переріз ===")
    print(f"стартовий відрізок = [{a0:.4f}, {b0:.4f}]  довжина = {b0 - a0:.4f}")

    oracle = Oracle(objective_1d(noisy, clean))
    res_d = dichotomy(oracle, a0, b0, EPS)
    oracle.reset()
    res_g = golden_section(oracle, a0, b0, EPS)

    for name, r in (("Дихотомія", res_d), ("Золотий переріз", res_g)):
        print(
            f"{name:18s} sigma* = {r['x']:.6f}  ітерацій = {r['iterations']:2d}  N_f = {r['n_f']}"
        )

    # --- Вивід таблиць ітерацій ---
    print("\nТаблиця ітерацій дихотомії (перші 5 та останні 2):")
    print(
        f"{'k':>2} | {'a':>7} | {'b':>7} | {'x1':>7} | {'x2':>7} | {'f(x1)':>10} | {'L':>8}"
    )
    rows_to_show = res_d["rows"][:5] + res_d["rows"][-2:]
    for r in rows_to_show:
        print(
            f"{r['k']:>2} | {r['a']:.4f} | {r['b']:.4f} | {r['x1']:.4f} | {r['x2']:.4f} | {r['f1']:.6f} | {r['L']:.5f}"
        )

    print("\nТаблиця ітерацій золотого перерізу (перші 5 та останні 2):")
    print(
        f"{'k':>2} | {'a':>7} | {'b':>7} | {'x1':>7} | {'x2':>7} | {'f(x1)':>10} | {'L':>8}"
    )
    rows_to_show = res_g["rows"][:5] + res_g["rows"][-2:]
    for r in rows_to_show:
        print(
            f"{r['k']:>2} | {r['a']:.4f} | {r['b']:.4f} | {r['x1']:.4f} | {r['x2']:.4f} | {r['f1']:.6f} | {r['L']:.5f}"
        )

    sigma_star = res_g["x"]
    restored = gaussian_blur(noisy, sigma_star)
    save_png(restored, "outputs/lab2_restored.png")
    print(f"\nsigma* = {sigma_star:.6f}")
    print(f"було:  MSE = {mse(noisy, clean):.8f}  PSNR = {psnr(noisy, clean):.4f} dB")
    print(
        f"стало: MSE = {mse(restored, clean):.8f}  PSNR = {psnr(restored, clean):.4f} dB"
    )
    return res_g


def run_lab3(sigma_star):
    clean, raw, noisy = prepare()

    print("\n=== Лабораторна 3: Нелдер—Мід і Пауелл ===")

    sigma_s0 = min(max(2.0 * sigma_star, 0.5), 4.0)
    sigma_r0 = min(max(0.15 + 0.1 * NOISE_SIGMA, 0.02), 0.9)
    theta0 = np.array([sigma_s0, sigma_r0])
    print(f"theta0 = ({theta0[0]:.6f}, {theta0[1]:.6f})")

    oracle = Oracle(objective_2d(noisy, clean))
    f0 = oracle.value(theta0)
    oracle.reset()
    print(f"f(theta0) = {f0:.8f}")

    res_nm = nelder_mead(oracle, theta0, SIMPLEX_EDGE)
    print(f"\nНелдер—Мід: theta* = ({res_nm['x'][0]:.6f}, {res_nm['x'][1]:.6f})")
    print(f"            f*     = {res_nm['f']:.8f}")
    print(f"            ітерацій = {res_nm['iterations']}, N_f = {res_nm['n_f']}")

    oracle.reset()
    res_pw = powell(oracle, theta0)
    print(f"\nПауелл:     theta* = ({res_pw['x'][0]:.6f}, {res_pw['x'][1]:.6f})")
    print(f"            f*     = {res_pw['f']:.8f}")
    print(f"            циклів = {res_pw['cycles']}, N_f = {res_pw['n_f']}")

    print("\nТаблиця ітерацій Нелдера-Міда (перші 3 та останні 2):")
    print(f"{'k':>2} | {'Операція':<20} | {'x*':>15} | {'f*':>10} | {'Розмір':>8}")
    rows_to_show = res_nm["rows"][:3] + res_nm["rows"][-2:]
    for r in rows_to_show:
        x_str = f"({r['x'][0]:.4f}, {r['x'][1]:.4f})"
        print(
            f"{r['k']:>2} | {r['op']:<20} | {x_str:>15} | {r['f']:.6f} | {r['size']:.5f}"
        )

    print("\nТаблиця циклів Пауелла (усі):")
    print(f"{'Цикл':>4} | {'x':>15} | {'f':>10} | {'Зсув':>8} | {'N_f':>4}")
    for r in res_pw["rows"]:
        x_str = f"({r['x'][0]:.4f}, {r['x'][1]:.4f})"
        print(
            f"{r['cycle']:>4} | {x_str:>15} | {r['f']:.6f} | {r['shift']:.5f} | {r['n_f']:>4}"
        )

    theta_best = res_nm["x"] if res_nm["f"] <= res_pw["f"] else res_pw["x"]
    restored = bilateral_filter(noisy, theta_best[0], theta_best[1])
    save_png(restored, "outputs/lab3_restored.png")
    print(f"\nPSNR після лабораторної 3 = {psnr(restored, clean):.4f} dB")

    ss = np.linspace(LO2[0], HI2[0], 40)
    sr = np.linspace(LO2[1], HI2[1], 40)
    grid = np.array([[oracle.peek([a, b]) for a in ss] for b in sr])
    plt.figure(figsize=(9, 6))
    levels = np.quantile(grid, np.linspace(0.0, 0.6, 25))
    plt.contourf(ss, sr, grid, levels=levels, alpha=0.75)
    plt.colorbar(label="f(sigma_s, sigma_r) = MSE")
    nm_path = np.array([r["x"] for r in res_nm["rows"]])
    pw_path = np.array([r["x"] for r in res_pw["rows"]])
    plt.plot(nm_path[:, 0], nm_path[:, 1], "o-", ms=3, lw=1, label="Нелдер-Мід")
    plt.plot(pw_path[:, 0], pw_path[:, 1], "s-", ms=5, lw=1.5, label="Пауелл")
    plt.scatter(
        [theta_best[0]], [theta_best[1]], marker="*", s=220, zorder=5, label="оптимум"
    )
    plt.xlabel("sigma_s – просторовий масштаб")
    plt.ylabel("sigma_r – фотометричний поріг")
    plt.title("Лабораторна 3: лінії рівня і траєкторії методів")
    plt.legend()
    plt.savefig("outputs/lab3_contours.png", dpi=150, bbox_inches="tight")
    plt.close()
    return theta0, res_nm, res_pw


def run_lab4():
    clean, raw, noisy = prepare()

    print("\n=== Лабораторна 4: градієнтні методи ===")

    def g(lam):
        I = tikhonov_exact(noisy, lam)
        return mse(np.clip(I, 0, 1), clean)

    oracle_lam = Oracle(g)
    bracket_lam = svenn(oracle_lam, LAMBDA0, 0.2, 1e-4, 50.0)
    print(
        f"Свенн по lambda: [{bracket_lam['a']:.6f}, {bracket_lam['b']:.6f}]  N_f = {bracket_lam['n_f']}"
    )

    oracle_lam.reset()
    res_lam = golden_section(oracle_lam, bracket_lam["a"], bracket_lam["b"], 1e-3)
    lam = res_lam["x"]
    L = 1.0 + 8.0 * lam
    h = 1.0 / L
    print(
        f"lambda* = {lam:.6f}  (золотий: ітер. {res_lam['iterations']}, N_f = {res_lam['n_f']})"
    )
    print(f"L = {L:.6f}  h = 1/L = {h:.6f}")

    I_star = tikhonov_exact(noisy, lam)
    E_star = energy(I_star, noisy, lam)
    g_star = float(np.linalg.norm(energy_grad(I_star, noisy, lam)))
    print(f"E*      = {E_star:.8f}")
    print(f"||gradE*|| = {g_star:.2e}")

    mu = 1.0
    beta_opt = ((np.sqrt(L) - np.sqrt(mu)) / (np.sqrt(L) + np.sqrt(mu))) ** 2
    beta_nag = (np.sqrt(L) - np.sqrt(mu)) / (np.sqrt(L) + np.sqrt(mu))
    print(f"beta_opt (HB) = {beta_opt:.6f}")
    print(f"beta (NAG сильно опуклий) = {beta_nag:.6f}")

    results = {}
    runs = [
        ("Спуск h=1/L", dict(kind="gd")),
        ("Армійо", dict(kind="armijo")),
        ("HB beta=opt", dict(kind="hb", beta=beta_opt)),
        ("HB beta=0.9", dict(kind="hb", beta=0.9)),
        ("NAG опуклий", dict(kind="nag")),
        ("NAG сильн.опукл.", dict(kind="nag", beta=beta_nag)),
    ]
    print(
        f"\n{'Метод':<20} {'ітер':>4} {'N_f':>5} {'N_grad':>6} {'разом':>6} {'E(I_N)':>15} {'||grad||':>10} {'збігся':>7}"
    )
    for name, kwargs in runs:
        res = gradient_method(
            noisy, lam, L, x_ref=I_star, max_iter=200, tol=1e-6, **kwargs
        )
        results[name] = res
        total = res["n_f"] + res["n_grad"]
        print(
            f"{name:<20} {res['iterations']:>4} {res['n_f']:>5} {res['n_grad']:>6} {total:>6} {res['E']:>15.8f} {res['grad']:>10.2e} {str(res['converged']):>7}"
        )

    plt.figure(figsize=(9, 5))
    for name, res in results.items():
        ys = [max(r["E"] - E_star, 1e-16) for r in res["rows"]]
        plt.semilogy(range(len(ys)), ys, label=name)
    plt.xlabel("номер ітерації k")
    plt.ylabel("E(I_k) - E*")
    plt.title("Лабораторна 4: збіжність за значенням функції")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.savefig("outputs/lab4_convergence_f.png", dpi=150, bbox_inches="tight")
    plt.close()

    I_best = results["Спуск h=1/L"]["I"]
    save_png(I_best, "outputs/lab4_restored.png")
    print(
        f"\nPSNR попиксельного відновлення = {psnr(np.clip(I_best, 0, 1), clean):.4f} dB"
    )

    return lam, L, I_star, E_star


def run_lab5(lam=None, L=None):
    clean, raw, noisy = prepare()

    if lam is None:
        lam = 0.252562
    if L is None:
        L = 1.0 + 8.0 * lam

    print("\n=== Лабораторна 5: умовна оптимізація ===")
    print(f"lambda = {lam:.6f}  L = {L:.6f}")

    v_raw = violation(raw)
    print(f"сире спостереження: поза [0,1]: {v_raw['count']} пікселів")
    print(f"найменше значення: {raw.min():.4f}")
    print(f"найбільше: {raw.max():.4f}")

    I_uncon = tikhonov_exact(raw, lam)
    v_un = violation(I_uncon)
    print(f"\nбезумовний розв'язок: поза Omega: {v_un['count']} пікселів")
    print(f"максимальне порушення: {v_un['max']:.6f}")
    print(f"E = {energy(I_uncon, raw, lam):.8f}")

    plt.figure(figsize=(9, 4))
    plt.hist(raw.ravel(), bins=120, alpha=0.55, label="сире спостереження")
    plt.hist(I_uncon.ravel(), bins=120, alpha=0.55, label="безумовний розв'язок")
    plt.axvline(0.0, color="red", ls="--", label="межі допустимої області")
    plt.axvline(1.0, color="red", ls="--")
    plt.xlabel("яскравість пікселя")
    plt.ylabel("кількість пікселів")
    plt.legend()
    plt.savefig("outputs/lab5_histogram.png", dpi=150, bbox_inches="tight")
    plt.close()

    res_pg = projected_gradient(raw, lam, L)
    print(
        f"\nПроєкція: ітерацій = {res_pg['iterations']}, N_f = {res_pg['n_f']}, N_grad = {res_pg['n_grad']}, разом = {res_pg['n_f'] + res_pg['n_grad']}"
    )
    print(f"E = {res_pg['E']:.8f}")
    print(f"G = {res_pg['G']:.2e}  (градієнтне відображення)")
    v_final = violation(res_pg["I"])
    print(f"порушення = {v_final['max']:.2e}  (точно 0)")
    save_png(res_pg["I"], "outputs/lab5_restored.png")
    print(f"PSNR = {psnr(np.clip(res_pg['I'], 0, 1), clean):.4f} dB")

    res_fista = projected_gradient(raw, lam, L, accelerated=True)
    print(
        f"\nFISTA: ітерацій = {res_fista['iterations']}, разом = {res_fista['n_f'] + res_fista['n_grad']}"
    )
    print(f"E = {res_fista['E']:.8f}")

    res_pn = penalty_method(raw, lam, L)
    print(
        f"\nШтрафи: зовнішніх = {len(res_pn['rows'])}, N_f = {res_pn['n_f']}, N_grad = {res_pn['n_grad']}, разом = {res_pn['n_f'] + res_pn['n_grad']}"
    )

    print(
        f"{'s':>2} {'r':>8} {'E':>15} {'P':>12} {'r*P':>12} {'поруш.':>10} {'поза':>6}"
    )
    for r in res_pn["rows"]:
        print(
            f"{r['s']:>2} {r['r']:>8.0f} {r['E']:>15.8f} {r['P']:>12.4e} {r['rP']:>12.4e} {r['violation']:>10.2e} {r['outside']:>6}"
        )

    plt.figure(figsize=(9, 5))
    for name, res in (("Проєкція градієнта", res_pg), ("FISTA", res_fista)):
        ys = [max(r["E"] - res_pg["E"], 1e-16) for r in res["rows"]]
        plt.semilogy(range(len(ys)), ys, label=name)
    plt.xlabel("номер ітерації")
    plt.ylabel("E(I_k) - E*")
    plt.title("Лабораторна 5: збіжність проєкційних методів")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.savefig("outputs/lab5_convergence.png", dpi=150, bbox_inches="tight")
    plt.close()

    return res_pg, res_pn


def run_tv(lam=None):
    clean, raw, noisy = prepare()

    lam_tv = max(0.02, 0.15 * lam)
    eps = 5e-3
    L_tv = 1.0 + 8.0 * lam_tv / eps

    print("\n=== Додаткове завдання: модель повної варіації (TV) ===")
    print(f"базове lambda = {lam:.6f}")
    print(f"lambda_TV = {lam_tv:.6f}  eps = {eps}")
    print(f"L_TV = 1 + 8·lambda_TV/eps = {L_tv:.6f}")

    I_tik = tikhonov_exact(noisy, lam)
    p_tik = psnr(np.clip(I_tik, 0, 1), clean)
    print(f"\nТихонов (лаб. 4): PSNR = {p_tik:.4f} dB")

    res = nesterov_tv(noisy, lam_tv, eps=eps, max_iter=500, tol=1e-6)

    p_tv = psnr(np.clip(res["I"], 0, 1), clean)
    print(f"\nНестеров на TV:")
    print(
        f"  ітерацій = {res['iterations']}, N_f = {res['n_f']}, N_grad = {res['n_grad']}, разом = {res['n_f'] + res['n_grad']}"
    )
    print(f"  E_TV = {res['E']:.8f}")
    print(f"  ||grad|| = {res['grad']:.2e}")
    print(f"  збігся = {res['converged']}")
    print(f"\nTV: PSNR = {p_tv:.4f} dB")
    print(f"Приріст: {p_tv - p_tik:+.4f} dB")

    save_png(res["I"], "outputs/lab4_tv_restored.png")

    plt.figure(figsize=(9, 5))
    ys = [max(r["E"], 1e-16) for r in res["rows"]]
    plt.semilogy(range(len(ys)), ys, label="E_TV(I_k)")
    plt.xlabel("номер ітерації k")
    plt.ylabel("E_TV(I_k)")
    plt.title("TV-модель: збіжність методу Нестерова")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.savefig("outputs/lab4_tv_convergence.png", dpi=150, bbox_inches="tight")
    plt.close()

    return lam_tv, p_tik, p_tv


def main():
    which = sys.argv[1] if len(sys.argv) > 1 else "all"

    if which in ("1", "all"):
        bracket = run_lab1()
    else:
        clean, raw, noisy = prepare()
        oracle = Oracle(objective_1d(noisy, clean))
        bracket = svenn(oracle, X0, DELTA0, LO, HI)

    if which in ("2", "all"):
        sigma_star = run_lab2(bracket)["x"]
    else:
        clean, raw, noisy = prepare()
        oracle = Oracle(objective_1d(noisy, clean))
        bracket = svenn(oracle, X0, DELTA0, LO, HI)
        sigma_star = golden_section(oracle, bracket["a"], bracket["b"], EPS)["x"]

    if which in ("3", "all"):
        run_lab3(sigma_star)

    if which in ("4", "all"):
        lam, L, _, _ = run_lab4()
    elif which in ("5", "tv"):
        clean, raw, noisy = prepare()

        def g(lam_val):
            return mse(np.clip(tikhonov_exact(noisy, lam_val), 0, 1), clean)

        o_lam = Oracle(g)
        br = svenn(o_lam, LAMBDA0, 0.2, 1e-4, 50.0)
        o_lam.reset()
        lam = golden_section(o_lam, br["a"], br["b"], 1e-3)["x"]
        L = 1.0 + 8.0 * lam

    if which in ("5", "all"):
        run_lab5(lam, L)

    if which in ("tv", "all"):
        run_tv(lam)


if __name__ == "__main__":
    main()
