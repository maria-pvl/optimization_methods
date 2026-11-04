import numpy as np
from src.variant import SEED, NOISE_SIGMA, X0, DELTA0, EPS, LAMBDA0, SIMPLEX_EDGE, SIZE
from src.image import clean_image, add_noise
from src.metrics import mse, psnr
from src.filters import gaussian_blur, bilateral_filter
from src.oracle import Oracle
from src.lab1_svenn import svenn
from src.lab2_search import dichotomy, golden_section
from src.lab3_nelder_mead import nelder_mead, LO as LO2, HI as HI2
from src.lab3_powell1 import powell
from src.lab4_gradient import gradient_method, tikhonov_exact
from src.lab5_constrained import projected_gradient, penalty_method, violation
from src.lab4_tv import nesterov_tv
from src.operators import energy_grad

clean = clean_image(SIZE)
raw, noisy = add_noise(clean, NOISE_SIGMA, SEED)


def obj1(noisy, clean):
    def f(s):
        return (
            mse(gaussian_blur(noisy, min(max(s, 0.05), 8.0)), clean)
            + 1000 * (s - min(max(s, 0.05), 8.0)) ** 2
        )

    return f


def obj2(noisy, clean):
    def f(t):
        p = np.asarray(t, dtype=float)
        c = np.clip(p, LO2, HI2)
        return mse(bilateral_filter(noisy, c[0], c[1]), clean) + 1000 * float(
            (p - c) @ (p - c)
        )

    return f


print("\n--- Лаб 1:Замалий і завеликий крок ---")
o = Oracle(obj1(noisy, clean))
for d in [0.01962, DELTA0, 1.962]:
    o.reset()
    r = svenn(o, X0, d, 0.05, 8.0)
    print(
        f"Delta={d:>8.5f} | відрізок [{r['a']:>7.4f}, {r['b']:>7.4f}] | N_f = {r['n_f']:>2d}"
    )

print("\n--- Лаб 1:Інша початкова точка (x0 = 3.0) ---")
o.reset()
r3 = svenn(o, 3.0, DELTA0, 0.05, 8.0)
print(
    f"x0 = 3.0 | відрізок [{r3['a']:>7.4f}, {r3['b']:>7.4f}] | N_f = {r3['n_f']:>2d} | прапорець p = {r3['p']}"
)
print("Таблиця ітерацій для x0 = 3.0:")
for row in r3["rows"]:
    print(f"  k={row['k']}, x={row['x']:.4f}, f={row['f']:.8f}, p={row['p']}")

print("\n--- Лаб 2:Точність 1e-6 ---")
o = Oracle(obj1(noisy, clean))
r = svenn(o, X0, DELTA0, 0.05, 8.0)
o.reset()
rd = dichotomy(o, r["a"], r["b"], 1e-6)
o.reset()
rg = golden_section(o, r["a"], r["b"], 1e-6)
print(f"Дихотомія     | ітерацій = {rd['iterations']:>2d} | N_f = {rd['n_f']:>2d}")
print(f"Золотий переріз| ітерацій = {rg['iterations']:>2d} | N_f = {rg['n_f']:>2d}")

print("\n--- Лаб 2:Завелике delta (delta = eps) ---")
o.reset()
try:
    rd_bad = dichotomy(o, r["a"], r["b"], EPS, delta=EPS)
    print(
        f"Дихотомія з delta=eps: ітерацій = {rd_bad['iterations']}, N_f = {rd_bad['n_f']}"
    )
except ValueError as e:
    print(f"Помилка (очікувано): {e}")

print("\n--- Лаб 2:Ручний підбір sigma ---")
o.reset()
best_sigma = rg["x"]
best_psnr = psnr(gaussian_blur(noisy, best_sigma), clean)
print(f"Оптимум (зол. переріз): sigma = {best_sigma:.4f}, PSNR = {best_psnr:.4f} dB")
for s in [0.3, 0.5, 0.8, 1.5]:
    p = psnr(gaussian_blur(noisy, s), clean)
    diff = best_psnr - p
    print(
        f"Ручний sigma = {s:.1f} | PSNR = {p:.4f} dB | різниця з оптимумом: -{diff:.4f} dB"
    )

print("\n--- Лаб 3:Розмір трикутника (s=0.105, 0.6669, 0.945) ---")
o = Oracle(obj2(noisy, clean))
th0 = np.array(
    [min(max(2 * 0.561328, 0.5), 4.0), min(max(0.15 + 0.1 * NOISE_SIGMA, 0.02), 0.9)]
)
for step in [0.105, SIMPLEX_EDGE, 0.945]:
    o.reset()
    r = nelder_mead(o, th0, step)
    print(
        f"s = {step:>6.4f} | theta* = ({r['x'][0]:>6.4f}, {r['x'][1]:>6.4f}) | N_f = {r['n_f']:>3d}"
    )

print("\n--- Лаб 3:Завелика точність лінійного пошуку (tol=1e-7) ---")
o.reset()
r_pw_bad = powell(o, th0, tol=1e-7)
print(
    f"Пауелл (tol=1e-7) | циклів = {r_pw_bad['cycles']:>2d} | N_f = {r_pw_bad['n_f']:>4d} | theta* = ({r_pw_bad['x'][0]:.4f}, {r_pw_bad['x'][1]:.4f})"
)

print("\n--- Лаб 3:Одна ручка (фіксуємо sigma_r, шукаємо sigma_s) ---")
best_sr = 0.2019
o_1d = Oracle(lambda ss: obj2(noisy, clean)([ss, best_sr]))
r_1d = svenn(o_1d, 1.0, 0.5, 0.3, 5.0)
o_1d.reset()
best_ss = golden_section(o_1d, r_1d["a"], r_1d["b"], 1e-4)["x"]
psnr_2d = psnr(bilateral_filter(noisy, 2.1088, 0.2019), clean)
psnr_1d = psnr(bilateral_filter(noisy, best_ss, best_sr), clean)
print(
    f"1D пошук: sigma_s* = {best_ss:.4f}, sigma_r = {best_sr} | PSNR = {psnr_1d:.4f} dB"
)
print(f"2D оптимум: sigma_s = 2.1088, sigma_r = 0.2019 | PSNR = {psnr_2d:.4f} dB")
print(f"Різниця: {psnr_1d - psnr_2d:+.4f} dB")


print("\n--- Лаб 4:kappa=49 (lambda=6) ---")
lam = 6.0
L = 1 + 8 * lam
r_gd = gradient_method(noisy, lam, L, kind="gd", max_iter=3000, tol=1e-6)
b_opt = ((np.sqrt(L) - 1) / (np.sqrt(L) + 1)) ** 2
r_hb = gradient_method(noisy, lam, L, kind="hb", beta=b_opt, max_iter=3000, tol=1e-6)
b_nag = (np.sqrt(L) - 1) / (np.sqrt(L) + 1)
r_nag = gradient_method(noisy, lam, L, kind="nag", beta=b_nag, max_iter=3000, tol=1e-6)
print(f"Спуск (h=1/L)          | ітерацій = {r_gd['iterations']:>4d}")
print(
    f"Важка кулька (opt beta)| ітерацій = {r_hb['iterations']:>4d} (beta = {b_opt:.4f})"
)
print(f"Нестеров (сильно опук.)| ітерацій = {r_nag['iterations']:>4d}")

print("\n--- Лаб 4:Розбіжність при h=2.1/L ---")
L_base = 3.02
r_bad = gradient_method(noisy, 0.252, L_base, kind="gd", step=2.1 / L_base, max_iter=50)
print(f"{'Ітерація':>8} | {'E(I_k)':>12}")
for k_target in [0, 10, 20, 30, 40]:
    row = next((x for x in r_bad["rows"] if x["k"] == k_target), None)
    if row:
        print(f"{k_target:>8} | {row['E']:>12.4f}")

print("\n--- Лаб 4:Вплив lambda на PSNR ---")
print(f"{'lambda':>8} | {'PSNR (dB)':>10}")
for lam_val in [0.05, 0.24, 1.0, 5.0]:
    I_l = tikhonov_exact(noisy, lam_val)
    p_l = psnr(np.clip(I_l, 0, 1), clean)
    print(f"{lam_val:>8.2f} | {p_l:>10.4f}")


print("\n--- Лаб 5:Неправильний критерій зупинки ---")
lam = 0.252
L = 1 + 8 * lam

r_ok = projected_gradient(raw, lam, L, max_iter=200, tol=1e-6)


def pg_wrong_criterion(raw, lam, L, max_iter=200, tol=1e-6):
    h = 1.0 / L
    I = np.clip(raw.copy(), 0, 1)
    rows = []
    converged = False
    for k in range(1, max_iter + 1):
        g = energy_grad(I, raw, lam)
        g_norm = float(np.linalg.norm(g))
        I_new = np.clip(I - h * g, 0, 1)
        rows.append({"k": k - 1, "grad": g_norm})
        if g_norm <= tol:
            converged = True
            break
        I = I_new
    return {"iterations": len(rows) - 1, "converged": converged}


r_bad = pg_wrong_criterion(raw, lam, L, max_iter=200, tol=1e-6)
print(
    f"Правильний критерій (G_h) | ітерацій = {r_ok['iterations']:>3d} | збігся = {r_ok['converged']}"
)
print(
    f"Неправильний (norm(grad)) | ітерацій = {r_bad['iterations']:>3d} | збігся = {r_bad['converged']}"
)

print("\n--- Лаб 5:Вплив множника зростання r ---")
for g in [2.0, 10.0, 100.0]:
    r_pn = penalty_method(raw, lam, L, growth=g)
    v = r_pn["rows"][-1]["violation"]
    print(
        f"growth = {g:>5.1f} | зовн. = {len(r_pn['rows']):>2d} | N_f = {r_pn['n_f']+r_pn['n_grad']:>3d} | порушення = {v:.2e}"
    )

print("\n--- Лаб 5:Ціна обумовленості (L_r та крок) ---")
r = penalty_method(raw, lam, L)
print(f"{'s':>2} | {'r':>10} | {'L_r = L+2r':>12} | {'крок = 1/L_r':>14}")
for row in r["rows"]:
    r_val = row["r"]
    L_r = L + 2 * r_val
    step = 1.0 / L_r
    print(f"{row['s']:>2} | {r_val:>10.0f} | {L_r:>12.2f} | {step:>14.2e}")

print("\n--- Лаб 5:Карта активних обмежень ---")
r_pg = projected_gradient(raw, lam, L)
I_final = r_pg["I"]
active_0 = (I_final <= 1e-12).astype(float)
active_1 = (I_final >= 1.0 - 1e-12).astype(float)

map_img = np.full_like(I_final, 0.5)
map_img[I_final <= 1e-12] = 0.0
map_img[I_final >= 1.0 - 1e-12] = 1.0
from src.image import save_png

save_png(map_img, "outputs/lab5_constraint_map.png")
print(f"Активних на 0 (чорних): {int(active_0.sum())}")
print(f"Активних на 1 (білих): {int(active_1.sum())}")
print(f"Вільних (сірих): {int((1 - active_0 - active_1).sum())}")
print("Карту збережено як outputs/lab5_constraint_map.png")
