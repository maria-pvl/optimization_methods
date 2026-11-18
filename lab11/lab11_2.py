import numpy as np

from lab11_1 import F, grad_F, g, grad_g
from lab11_1 import sven, golden_section, optimize_function

x0 = np.array([-6.0, -4.0])

EPS = 0.01
DELTA = 0.01
TOL = 1e-6


def g2(x):
    return x[1]


def grad_g2(x):
    return np.array([0.0, 1.0])


def gc(x):
    return 9 - x[0] ** 2 - x[1] ** 2


def grad_gc(x):
    return np.array([-2 * x[0], -2 * x[1]])


def fr(func, grad, x_start, eps):
    x, n, nf, ng, history = optimize_function(
        func, grad, x_start, eps, DELTA, TOL, 10000
    )

    return x, n, nf, ng, history


def penalty(x, r, constraints):
    value = F(x)

    for gi, grad_gi in constraints:
        value += r * max(0, gi(x)) ** 2

    return value


def grad_penalty(x, r, constraints):
    result = grad_F(x).copy()

    for gi, grad_gi in constraints:
        if gi(x) > 0:
            result += 2 * r * gi(x) * grad_gi(x)

    return result


def violation(x, constraints):
    result = 0

    for gi, grad_gi in constraints:
        result = max(result, max(0, gi(x)))

    return result


def external_penalty(x_start, constraints, c=2, eps=EPS):
    r = 1.0
    x = x_start.copy()

    for k in range(30):
        func = lambda x: penalty(x, r, constraints)
        grad = lambda x: grad_penalty(x, r, constraints)

        x, n, nf, ng, history = fr(func, grad, x, eps)

        v = violation(x, constraints)

        print(
            f"r = {r:<12.6g} "
            f"x = ({x[0]:.6f}; {x[1]:.6f}) "
            f"F = {F(x):.6f} "
            f"порушення = {v:.6g}"
        )

        if v <= 0.001:
            return x, n, nf, ng

        r *= c

    print("Увага: досягнуто максимальної кількості зовнішніх ітерацій.")
    return x, n, nf, ng


def h(x):
    return x[0] - 2 * x[1] + 3


def grad_h(x):
    return np.array([1.0, -2.0])


def equality_penalty(x, r):
    return F(x) + r * h(x) ** 2


def grad_equality_penalty(x, r):
    return grad_F(x) + 2 * r * h(x) * grad_h(x)


def task3():
    print("\n3. ШТРАФНИЙ МЕТОД ДЛЯ РІВНОСТІ")

    x = x0.copy()
    r = 1.0

    for k in range(7):
        func = lambda x: equality_penalty(x, r)
        grad = lambda x: grad_equality_penalty(x, r)

        x, n, nf, ng, history = fr(func, grad, x, EPS)

        print(
            f"r = {r:<10.2f} "
            f"x = ({x[0]:.6f}; {x[1]:.6f}) "
            f"F = {F(x):.6f} "
            f"h(x) = {h(x):.6f}"
        )

        r *= 10


def barrier_function(x, mu, constraints):
    value = F(x)

    for gi, grad_gi in constraints:
        if gi(x) >= 0:
            return float("inf")

        value -= mu * np.log(-gi(x))

    return value


def grad_barrier(x, mu, constraints):
    result = grad_F(x).copy()

    for gi, grad_gi in constraints:
        result -= mu * grad_gi(x) / gi(x)

    return result


def barrier_search(func, x, d, constraints, delta=DELTA, tol=TOL):

    h_max = float("inf")

    for gi, grad_gi in constraints:
        value = gi(x)
        derivative = np.dot(grad_gi(x), d)

        if derivative > 0:
            h_max = min(h_max, -value / derivative)

    if not np.isfinite(h_max):
        h_max = 1.0

    if h_max <= 0:
        return 0.0

    b = h_max * 0.99

    phi = lambda step: func(x + step * d)

    return golden_section(phi, 0.0, b, tol)


def barrier_minimize(x_start, constraints):
    x = x_start.copy()
    mu = 1.0

    for k in range(5):
        func = lambda x: barrier_function(x, mu, constraints)
        grad = lambda x: grad_barrier(x, mu, constraints)

        for j in range(1000):
            gr = grad(x)
            norm = np.linalg.norm(gr)

            if norm <= EPS:
                break

            d = -gr

            step = barrier_search(func, x, d, constraints)

            if step <= 0:
                break

            x_new = x + step * d

            if np.linalg.norm(x_new - x) < TOL:
                x = x_new
                break

            x = x_new

        print(f"mu = {mu:<10.6f} " f"x = ({x[0]:.6f}; {x[1]:.6f}) " f"F = {F(x):.6f}")

        mu *= 0.1

    return x


def task5():
    print("\n5. ПЕРЕВІРКА УМОВ ККТ")

    constraints = [(g, grad_g), (g2, grad_g2)]

    x, n, nf, ng = external_penalty(x0, constraints, c=10)

    lam = np.array([11.0, 35.0])

    grad_l = grad_F(x) + lam[0] * grad_g(x) + lam[1] * grad_g2(x)

    print("\nРезультат:")
    print("x =", x)
    print("F(x) =", F(x))
    print("g1(x) =", g(x))
    print("g2(x) =", g2(x))
    print("Множники Лагранжа:", lam)
    print("Норма нев'язки ККТ:", np.linalg.norm(grad_l))


def task6():
    print("\n6. ОБМЕЖЕННЯ У ВИГЛЯДІ КОЛА")

    constraints = [(gc, grad_gc)]

    starts = [np.array([-6.0, -4.0]), np.array([4.0, 4.0])]

    results = []

    for i, start in enumerate(starts):
        print(f"\nПочаткова точка {i + 1}: {start}")

        x, n, nf, ng = external_penalty(start, constraints, c=10)

        print("Знайдена точка:", x)
        print("F(x) =", F(x))
        print("gc(x) =", gc(x))

        results.append(x.copy())

    return results[0]


def sphere_method(func, grad, x_start, eps=EPS):
    x = x_start.copy()
    n = 0

    for k in range(1000):
        gr = grad(x)
        norm = np.linalg.norm(gr)

        if norm <= eps:
            break

        d = -gr / norm

        phi = lambda step: func(x + step * d)

        a, b = sven(phi, DELTA)
        step = golden_section(phi, a, b, TOL)

        x_new = x + step * d

        if np.linalg.norm(x_new - x) < TOL:
            x = x_new
            break

        x = x_new
        n += 1

    return x, n


def task7():
    print("\n7. ПОРІВНЯННЯ СФЕРИЧНОГО МЕТОДУ ТА ФЛЕТЧЕРА-РІВСА")

    r = 100.0

    func = lambda x: penalty(x, r, [(g, grad_g)])

    grad = lambda x: grad_penalty(x, r, [(g, grad_g)])

    x_sphere, n_sphere = sphere_method(func, grad, x0)

    x_fr, n_fr, nf, ng, history = fr(func, grad, x0, EPS)

    print("\nСферичний метод:")
    print("x =", x_sphere)
    print("F(x) =", F(x_sphere))
    print("Кількість ітерацій =", n_sphere)

    print("\nМетод Флетчера-Рівса:")
    print("x =", x_fr)
    print("F(x) =", F(x_fr))
    print("Кількість ітерацій =", n_fr)
    print("Кількість обчислень функції =", nf)
    print("Кількість обчислень градієнта =", ng)


def task8(circle_point):
    print("\n8. ПІДСУМКОВА ПЕРЕВІРКА")

    points = [
        ("Перше обмеження", np.array([-1.5, 1.0])),
        ("Рівність h(x)=0", np.array([-4 / 3, 5 / 6])),
        ("Два обмеження", np.array([-3.0, 0.0])),
        ("Коло", circle_point),
    ]

    print(
        f"{'Задача':<22} {'x1':>10} {'x2':>10} "
        f"{'F(x)':>12} {'g1(x)':>12} "
        f"{'g2(x)':>12} {'gc(x)':>12}"
    )

    for name, p in points:
        print(
            f"{name:<22} "
            f"{p[0]:10.6f} "
            f"{p[1]:10.6f} "
            f"{F(p):12.6f} "
            f"{g(p):12.6f} "
            f"{g2(p):12.6f} "
            f"{gc(p):12.6f}"
        )


if __name__ == "__main__":

    print("Частина 2")
    print("Варіант 10")
    print("\n1. ВПЛИВ КОЕФІЦІЄНТА c")

    for c in [2, 4, 10, 100]:
        print(f"\nКоефіцієнт c = {c}")

        external_penalty(x0, [(g, grad_g)], c=c)

    print("\n2. ВПЛИВ ТОЧНОСТІ eps")

    for eps in [0.1, 0.01, 0.001]:
        print(f"\neps = {eps}")

        external_penalty(x0, [(g, grad_g)], c=10, eps=eps)

    task3()
    print("\n4. ЛОГАРИФМІЧНИЙ БАР'ЄР")
    barrier_minimize(np.array([-2.0, 1.0]), [(g, grad_g)])
    task5()
    circle_point = task6()
    task7()
    task8(circle_point)
