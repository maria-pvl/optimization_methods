import numpy as np
import matplotlib.pyplot as plt


def F(x):
    x1, x2 = x
    return 3 * x1**2 + 5 * x2**2 + 2 * x1 * x2 + 7 * x1 - 7 * x2


def grad_F(x):
    x1, x2 = x
    return np.array([6 * x1 + 2 * x2 + 7, 2 * x1 + 10 * x2 - 7])


def g(x):
    x1, x2 = x
    return x1 - 2 * x2 + 3


def grad_g(x):
    return np.array([1.0, -2.0])


x0 = np.array([-6.0, -4.0])

r0 = 1
c = 10
eps = 0.01

delta0 = 0.01
eps_line = 1e-6

MAX_ITER = 10000


def Phi(x, r):
    penalty = max(0, g(x))
    return F(x) + r * penalty**2


def grad_Phi(x, r):
    penalty = max(0, g(x))
    return grad_F(x) + 2 * r * penalty * grad_g(x)


def sven(func, delta=0.01):
    a0 = 0.0
    f0 = func(a0)

    a1 = delta
    f1 = func(a1)

    if f1 < f0:
        direction = 1
    else:

        a1 = -delta
        f1 = func(a1)

        if f1 < f0:
            direction = -1
        else:
            return -delta, delta

    a_prev = 0.0
    a_curr = a1
    step = delta

    for i in range(100):
        a_next = a_curr + direction * 2 * step
        f_next = func(a_next)
        f_curr = func(a_curr)

        if f_next >= f_curr:
            return min(a_prev, a_next), max(a_prev, a_next)

        a_prev = a_curr
        a_curr = a_next
        step *= 2

    return min(a_prev, a_curr), max(a_prev, a_curr)


def golden_section(func, a, b, tol=1e-6):
    tau = (np.sqrt(5) - 1) / 2

    x1 = b - tau * (b - a)
    x2 = a + tau * (b - a)

    f1 = func(x1)
    f2 = func(x2)

    while abs(b - a) > tol:
        if f1 <= f2:
            b = x2
            x2 = x1
            f2 = f1

            x1 = b - tau * (b - a)
            f1 = func(x1)
        else:
            a = x1
            x1 = x2
            f1 = f2

            x2 = a + tau * (b - a)
            f2 = func(x2)

    return (a + b) / 2


def line_search(func, x, d, delta0=0.01, eps_line=1e-6):
    f_line = lambda h: func(x + h * d)

    a, b = sven(f_line, delta0)

    return golden_section(f_line, a, b, eps_line)


def optimize_function(
    func, grad_func, x_start, eps=0.01, delta0=0.01, eps_line=1e-6, max_iter=10000
):

    x = x_start.copy()

    grad = grad_func(x)
    d = -grad

    nF = 0
    nGrad = 1

    history = []

    for k in range(max_iter):

        if np.linalg.norm(grad) <= eps:
            break

        def counted_func(point):
            nonlocal nF
            nF += 1
            return func(point)

        h = line_search(counted_func, x, d, delta0, eps_line)

        x_new = x + h * d

        grad_new = grad_func(x_new)
        nGrad += 1

        if np.dot(grad, grad) == 0:
            beta = 0
        else:
            beta = np.dot(grad_new, grad_new) / np.dot(grad, grad)

        if (k + 1) % 2 == 0:
            beta = 0

        d_new = -grad_new + beta * d

        history.append(x_new.copy())

        x = x_new
        grad = grad_new
        d = d_new

    return x, len(history), nF, nGrad, history


def optimize(x_start, r, show_table=False):
    x = x_start.copy()

    grad = grad_Phi(x, r)
    d = -grad

    nF = 0
    nGrad = 1

    history = []
    rows = []

    for k in range(MAX_ITER):

        grad_norm = np.linalg.norm(grad)

        if grad_norm <= eps:
            break

        f_line = lambda h: counted_Phi(x + h * d, r)

        a, b = sven(f_line, delta0)
        h = golden_section(f_line, a, b, eps_line)

        x_new = x + h * d

        grad_new = grad_Phi(x_new, r)
        nGrad += 1

        if np.dot(grad, grad) == 0:
            beta = 0
        else:
            beta = np.dot(grad_new, grad_new) / np.dot(grad, grad)

        if (k + 1) % 2 == 0:
            beta = 0

        d_new = -grad_new + beta * d

        rows.append(
            [
                k + 1,
                x_new.copy(),
                Phi(x_new, r),
                np.linalg.norm(grad_new),
                d.copy(),
                h,
                beta,
            ]
        )

        history.append(x_new.copy())

        x = x_new
        grad = grad_new
        d = d_new

    if show_table:
        print(f"\nВнутрішній процес для r = {r}")
        print("-" * 105)
        print(
            f"{'k':>3} {'x1':>10} {'x2':>10} {'Phi':>12} "
            f"{'||grad||':>12} {'h':>12} {'beta':>12}"
        )
        print("-" * 105)

        for row in rows:
            k, point, value, norm, direction, h, beta = row

            print(
                f"{k:3d} {point[0]:10.6f} {point[1]:10.6f} "
                f"{value:12.6f} {norm:12.6f} "
                f"{h:12.6f} {beta:12.6f}"
            )

    return x, len(rows), nF, nGrad, history


current_nF = 0


def counted_Phi(x, r):
    global current_nF
    current_nF += 1
    return Phi(x, r)


def penalty_method(x_start):
    global current_nF

    x = x_start.copy()
    r = r0

    results = []
    all_history = []

    eps_outer = 0.001

    while True:
        current_nF = 0

        x, n, nF, nGrad, history = optimize(x, r, show_table=(len(results) == 0))

        nF = current_nF
        violation = max(0, g(x))
        multiplier = 2 * r * violation

        results.append(
            {
                "r": r,
                "x": x.copy(),
                "F": F(x),
                "Phi": Phi(x, r),
                "g": g(x),
                "lambda": multiplier,
                "n": n,
                "nF": nF,
                "nGrad": nGrad,
            }
        )

        all_history.extend(history)

        if violation <= eps_outer:
            break

        r *= c

    return results, all_history


if __name__ == "__main__":

    print("ПОЧАТКОВІ ДАНІ")
    print("x0 =", x0)
    print("F(x0) =", F(x0))
    print("g(x0) =", g(x0))

    results, history = penalty_method(x0)

    print("\nЗОВНІШНІЙ ПРОЦЕС")
    print("-" * 125)
    print(
        f"{'r':>12} {'x1':>11} {'x2':>11} {'F(x)':>12} "
        f"{'g(x)':>12} {'2r*g+':>12} {'n':>6} {'N_Phi':>9}"
    )
    print("-" * 125)

    for res in results:
        print(
            f"{res['r']:12.0f} "
            f"{res['x'][0]:11.6f} "
            f"{res['x'][1]:11.6f} "
            f"{res['F']:12.6f} "
            f"{res['g']:12.6f} "
            f"{res['lambda']:12.6f} "
            f"{res['n']:6d} "
            f"{res['nF']:9d}"
        )

    print("\nАНАЛІТИЧНИЙ РОЗВ'ЯЗОК")

    x_unconstrained = np.array([-1.5, 1.0])
    x_exact = np.array([-1.5, 1.0])

    print("Безумовний мінімум:", x_unconstrained)
    print("F безумовного мінімуму:", F(x_unconstrained))
    print("g безумовного мінімуму:", g(x_unconstrained))

    print("Умовний мінімум:", x_exact)
    print("F(x*) =", F(x_exact))
    print("g(x*) =", g(x_exact))
    print("lambda* = 0")

    x_last = results[-1]["x"]

    print("\nПЕРЕВІРКА ДОПУСТИМОСТІ")
    print("Точка до перевірки:", x_last)
    print("g(x) =", g(x_last))

    if g(x_last) > 0:
        x_projected = x_last - (
            g(x_last) / np.dot(grad_g(x_last), grad_g(x_last))
        ) * grad_g(x_last)

        print("Точка після проєкції:", x_projected)
        print("F після проєкції:", F(x_projected))
    else:
        x_projected = x_last.copy()
        print("Точка вже належить допустимій області.")
        print("Проєкція не потрібна.")

    current_nF = 0

    x_large, n_large, _, ng_large, _ = optimize(x0, 1e6, show_table=False)

    nf_large = current_nF

    print("\nПОРІВНЯННЯ З r = 10^6 ВІД ПОЧАТКУ")
    print("x =", x_large)
    print("F(x) =", F(x_large))
    print("g(x) =", g(x_large))
    print("Кількість ітерацій:", n_large)
    print("Кількість обчислень Phi:", nf_large)
    print("Кількість обчислень градієнта:", ng_large)

    def F_graph(x1, x2):
        return 3 * x1**2 + 5 * x2**2 + 2 * x1 * x2 + 7 * x1 - 7 * x2

    def g_graph(x1, x2):
        return x1 - 2 * x2 + 3

    outer_points = np.array([res["x"] for res in results])
    r_values = np.array([res["r"] for res in results])

    x_unconstrained = np.array([-1.5, 1.0])
    x_optimal = np.array([-1.5, 1.0])

    x1_values = np.linspace(-1, 6, 400)
    x2_values = np.linspace(-4, 5, 400)

    X1, X2 = np.meshgrid(x1_values, x2_values)

    Z = F_graph(X1, X2)
    G = g_graph(X1, X2)

    plt.figure(figsize=(10, 8))

    plt.contourf(X1, X2, G, levels=[-100, 0], colors=["lightgreen"], alpha=0.3)

    plt.contour(X1, X2, G, levels=[0], colors=["darkgreen"], linewidths=2)

    levels = np.linspace(0, 100, 25)
    plt.contour(X1, X2, Z, levels=levels, cmap="coolwarm", alpha=0.75)

    plt.plot(
        outer_points[:, 0],
        outer_points[:, 1],
        "mo-",
        linewidth=2,
        markersize=6,
        label="Зовнішні наближення x(r)",
    )

    for i, point in enumerate(outer_points):
        plt.annotate(
            f"r={r_values[i]:.0f}",
            (point[0], point[1]),
            xytext=(7, 7),
            textcoords="offset points",
            fontsize=8,
        )

    plt.scatter(-6, -4, color="black", marker="o", s=80, label="Початкова точка")

    plt.scatter(
        x_unconstrained[0],
        x_unconstrained[1],
        color="orange",
        marker="D",
        s=90,
        label="Безумовний мінімум",
    )

    plt.scatter(
        x_optimal[0],
        x_optimal[1],
        color="red",
        marker="*",
        s=180,
        label="Умовний мінімум",
    )

    plt.xlabel("x₁")
    plt.ylabel("x₂")
    plt.title("Лінії рівня функції та зовнішні наближення")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.axis("equal")
    plt.tight_layout()
    plt.show()

    plt.figure(figsize=(9, 6))

    r_values = np.array([res["r"] for res in results])
    g_values = np.array([res["g"] for res in results])

    plt.plot(r_values, g_values, "o-", linewidth=2, markersize=8, label="g(x(r))")

    plt.axhline(0, color="red", linestyle="--", label="Межа обмеження g(x) = 0")

    plt.xlabel("Параметр штрафу r")
    plt.ylabel("Значення g(x(r))")
    plt.title("Залежність значення обмеження від параметра штрафу")

    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.show()
