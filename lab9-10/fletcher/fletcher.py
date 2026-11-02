import sys
import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, r"E:\khpi\methods\lab7-8\gradient")
from main import F, grad

x0 = np.array([-6.0, -4.0])
eps = 0.01
n_dim = 2
H = np.array([[6, 2], [2, 10]])
x_exact = np.array([-1.5, 1.0])
f_exact = -8.75


def sven(phi, h0=0.01):
    f0 = phi(0.0)
    delta = h0
    for _ in range(100):
        fp = phi(delta)
        fm = phi(-delta)
        if fp < f0 and fp <= fm:
            direction = 1
            break
        elif fm < f0:
            direction = -1
            break
        else:
            delta /= 2
    else:
        raise RuntimeError("Свен: не вдалося знайти напрямок пошуку")

    x_prev = 0.0
    x_curr = direction * delta
    f_curr = phi(x_curr)

    for _ in range(100):
        x_next = x_curr + 2.0 * (x_curr - x_prev)
        f_next = phi(x_next)
        if not np.isfinite(f_next) or f_next >= f_curr:
            return min(x_prev, x_next), max(x_prev, x_next)
        x_prev, x_curr = x_curr, x_next
        f_curr = f_next

    raise RuntimeError("Свен: не вдалося локалізувати інтервал")


def golden(phi, a, b, eps=1e-6):
    q = (np.sqrt(5) - 1) / 2
    x1 = b - q * (b - a)
    x2 = a + q * (b - a)
    f1, f2 = phi(x1), phi(x2)
    while abs(b - a) > eps:
        if f1 > f2:
            a, x1, f1 = x1, x2, f2
            x2 = a + q * (b - a)
            f2 = phi(x2)
        else:
            b, x2, f2 = x2, x1, f1
            x1 = b - q * (b - a)
            f1 = phi(x1)
    return (a + b) / 2


def line_search(phi):
    a, b = sven(phi)
    return golden(phi, a, b, eps=1e-6)


def optimize(F, grad, x0, method, restart=False, n=2, h0=1.0, max_iter=10000):
    x = np.array(x0, dtype=float)
    g = grad(x)
    d = -g.copy()

    NF = 0
    Ngrad = 1
    k = 0
    h_curr = h0

    trajectory = [x.copy()]
    table = []

    def counted_F(xx):
        nonlocal NF
        NF += 1
        return F(xx)

    while np.linalg.norm(g) > eps and k < max_iter:
        if g @ d >= 0:
            d = -g.copy()

        fx = counted_F(x)

        if method == "sphere":
            h = h_curr
            while True:
                x_try = x + h * d
                f_try = counted_F(x_try)
                if f_try < fx:
                    break
                h /= 2.0
                if h < 1e-12:
                    break
            x_new = x + h * d
        else:
            h = line_search(lambda t: counted_F(x + t * d))
            x_new = x + h * d

        g_new = grad(x_new)
        Ngrad += 1
        beta = 0.0

        if method == "FR":
            beta = (g_new @ g_new) / (g @ g)
            if restart and (k + 1) % n == 0:
                beta = 0.0
            d_new = -g_new + beta * d
        elif method == "AG":
            d_new = -g_new
        else:
            d_new = -g_new / np.linalg.norm(g_new)

        table.append(
            [
                k,
                x.copy(),
                fx,
                g.copy(),
                np.linalg.norm(g),
                d.copy(),
                h,
                beta,
                d_new.copy(),
            ]
        )

        x, g, d = x_new, g_new, d_new
        trajectory.append(x.copy())
        k += 1

    return x, k, NF, Ngrad, np.array(trajectory), table


def fmt_vec(v, w=12, p=6):
    return f"({v[0]:>{w}.{p}f}, {v[1]:>{w}.{p}f})"


def fmt_num(v, prec=6):
    return f"{0:.{prec}f}" if v == 0 else f"{v:.{prec}f}"


def run(name, method, restart=False, h0=1.0):
    x, k, NF, Ngrad, traj, table = optimize(
        F, grad, x0, method, restart=restart, n=n_dim, h0=h0
    )
    print(f"\n{name}")
    print("-" * 70)
    print(f"  x*       = {np.round(x, 6)}")
    print(f"  F(x*)    = {F(x):.6f}   (точно: {f_exact})")
    print(f"  похибка  = {np.linalg.norm(x - x_exact):.6f}")
    print(f"  n = {k},  NF = {NF},  N∇F = {Ngrad}")
    return traj, (k, NF, Ngrad), table


traj_s1, st_s1, _ = run("СФЕРИЧНА МЕТРИКА (h0 = 1.0)", "sphere", h0=1.0)
traj_s07, st_s07, _ = run("СФЕРИЧНА МЕТРИКА (h0 = 0.7)", "sphere", h0=0.7)
traj_ag, st_ag, _ = run("АНТИГРАДІЄНТ + ТОЧНИЙ ПОШУК", "AG")
traj_fr, st_fr, tbl_fr = run("ФЛЕТЧЕР-РІВС (перезапуск кожні 2)", "FR", restart=True)

print("\n" + "=" * 148)
print("ТАБЛИЦЯ ІТЕРАЦІЙ ФЛЕТЧЕРА-РІВСА")
print("=" * 148)
print(
    f"{'k':<3} | {'x(k)':<28} | {'F(x)':<11} | {'∇F(x)':<28} | "
    f"{'‖∇F‖':<9} | {'d(k)':<28} | {'h_k':<12} | {'β':<12}"
)
print("-" * 148)
for k, x, fx, g, ng, d, h, b, _dnew in tbl_fr:
    print(
        f"{k:<3} | {fmt_vec(x):<28} | {fx:<11.6f} | {fmt_vec(g):<28} | "
        f"{ng:<9.4f} | {fmt_vec(d):<28} | {h:<12.8f} | {b:<12.8f}"
    )

g0 = grad(x0)
d0 = -g0
g1 = grad(traj_fr[1])
d1_fact = tbl_fr[0][8]

print("\n" + "=" * 70)
print("ТРИ ПЕРЕВІРКИ")
print("=" * 70)
print(f"1) <∇F(x1), d0> = {fmt_num(g1 @ d0, 6):>14}   (≈ 0 — точний пошук)")
print(f"2) d1ᵀ H d0 = {fmt_num(d1_fact @ H @ d0, 6):>14}   (≈ 0 — спряженість)")
print(f"3) <∇F(x1), d1> = {fmt_num(g1 @ d1_fact, 6):>14}   (< 0 — спуск)")


def rosenbrock(x):
    x1, x2 = x
    return 100.0 * (x2 - x1**2) ** 2 + (1.0 - x1) ** 2


def grad_rosenbrock(x):
    x1, x2 = x
    return np.array(
        [-400.0 * x1 * (x2 - x1**2) + 2.0 * (x1 - 1.0), 200.0 * (x2 - x1**2)]
    )


x_rosen = np.array([-1.2, 1.0])
r1 = optimize(rosenbrock, grad_rosenbrock, x_rosen, "FR", restart=False, n=n_dim)
r2 = optimize(rosenbrock, grad_rosenbrock, x_rosen, "FR", restart=True, n=n_dim)

print("\n" + "=" * 70)
print("РОЗЕНБРОК")
print("=" * 70)
print("\nБез перезапуску:")
print(f"  x*    = {np.round(r1[0], 6)}")
print(f"  F(x*) = {rosenbrock(r1[0]):.3e}")
print(f"  n = {r1[1]},  NF = {r1[2]},  N∇F = {r1[3]}")
print("\nЗ перезапуском (кожні 2):")
print(f"  x*    = {np.round(r2[0], 6)}")
print(f"  F(x*) = {rosenbrock(r2[0]):.3e}")
print(f"  n = {r2[1]},  NF = {r2[2]},  N∇F = {r2[3]}")

print("\n" + "=" * 100)
print("ЗВЕДЕНА ТАБЛИЦЯ")
print("=" * 100)
print(f"{'Метод':<38} {'n':>5} {'NF':>7} {'N∇F':>6} {'похибка':>12}")
print("-" * 100)
rows = [
    ("Сферична ЛР 8 (h0=1.0)", st_s1, np.linalg.norm(traj_s1[-1] - x_exact)),
    ("Сферична ЛР 8 (h0=0.7)", st_s07, np.linalg.norm(traj_s07[-1] - x_exact)),
    ("Антиградієнт + точний пошук", st_ag, np.linalg.norm(traj_ag[-1] - x_exact)),
    ("Флетчер-Рівс (перезапуск)", st_fr, np.linalg.norm(traj_fr[-1] - x_exact)),
    (
        "Розенброк FR без перезапуску",
        (r1[1], r1[2], r1[3]),
        np.linalg.norm(r1[0] - np.array([1.0, 1.0])),
    ),
    (
        "Розенброк FR з перезапуском",
        (r2[1], r2[2], r2[3]),
        np.linalg.norm(r2[0] - np.array([1.0, 1.0])),
    ),
]
for name, st, err in rows:
    print(f"{name:<38} {st[0]:>5} {st[1]:>7} {st[2]:>6} {err:>12.6f}")

x1v = np.linspace(-7.5, 1.5, 300)
x2v = np.linspace(-5.0, 2.5, 300)
X1, X2 = np.meshgrid(x1v, x2v)
Z = 3 * X1**2 + 5 * X2**2 + 2 * X1 * X2 + 7 * X1 - 7 * X2

plt.figure(figsize=(10, 8))
plt.contour(X1, X2, Z, levels=30, cmap="coolwarm", alpha=0.6)
plt.plot(
    traj_s1[:, 0],
    traj_s1[:, 1],
    "o-",
    color="gray",
    lw=1.2,
    ms=4,
    label=f"Сферична ЛР 8, h0=1 ({st_s1[0]} іт.)",
)
plt.plot(
    traj_ag[:, 0],
    traj_ag[:, 1],
    "s-",
    color="orange",
    lw=1.5,
    ms=5,
    label=f"Антиградієнт + точний пошук ({st_ag[0]} іт.)",
)
plt.plot(
    traj_fr[:, 0],
    traj_fr[:, 1],
    "D-",
    color="green",
    lw=2.2,
    ms=8,
    label=f"Флетчер-Рівс ({st_fr[0]} іт.)",
)
plt.plot(*x0, "ko", ms=9, label="Старт x⁰")
plt.plot(*x_exact, "r*", ms=15, label="Мінімум x*")
plt.xlabel("x₁")
plt.ylabel("x₂")
plt.title("Лінії рівня та траєкторії трьох методів")
plt.legend(loc="upper left")
plt.grid(True, ls="--", alpha=0.5)
plt.axis("equal")
plt.tight_layout()
plt.show()
