import numpy as np
import matplotlib.pyplot as plt

NF = 0
SHOW_FIRST = 12
VERBOSE = True


def F(x):
    global NF
    NF += 1
    x1, x2 = x
    return 3 * x1**2 + 5 * x2**2 + 2 * x1 * x2 + 7 * x1 - 7 * x2


def G(x):
    global NF
    NF += 1
    x1, x2 = x
    return 2 * abs(x1 - 1) + 3 * abs(x2 + 2) + 0.5 * (x1 - 1) ** 2


def Rosenbrock(x):
    global NF
    NF += 1
    x1, x2 = x
    return 100 * (x2 - x1**2) ** 2 + (1 - x1) ** 2


def evaluate(func, x, action):
    value = func(x)
    if VERBOSE and NF <= SHOW_FIRST:
        print(f"{NF}. {action:<30} x = {np.round(x, 6)}, f = {value:.6f}")
    return value


def exploratory_search(base, base_value, delta, func):
    x = base.copy()
    value = base_value

    for i in range(len(x)):
        trial = x.copy()
        trial[i] += delta
        trial_value = evaluate(func, trial, "Дослідницький пошук (+)")

        if trial_value < value:
            x = trial
            value = trial_value
        else:
            trial = x.copy()
            trial[i] -= delta
            trial_value = evaluate(func, trial, "Дослідницький пошук (-)")

            if trial_value < value:
                x = trial
                value = trial_value

    return x, value


def pattern_search(base, explored):
    return explored + (explored - base)


def hooke_jeeves(func, x0, delta0, eps, name):
    global NF
    NF = 0

    base = np.array(x0, dtype=float)
    delta = delta0

    print("\n" + "=" * 65)
    print(name)
    print("Початкова точка:", base)
    print("Початковий крок:", delta0)
    print("Точність:", eps)
    print("=" * 65)

    Fb = evaluate(func, base, "Початкова точка")

    y = base.copy()
    Fy = Fb
    from_pattern = False

    trajectory = [base.copy()]
    bases = 1

    while delta >= eps:
        z, Fz = exploratory_search(y, Fy, delta, func)

        if Fz < Fb:
            y = pattern_search(base, z)
            Fy = evaluate(func, y, "Точка за зразком")
            base, Fb = z, Fz
            from_pattern = True
            bases += 1
            trajectory.append(base.copy())
        elif from_pattern:
            y, Fy = base.copy(), Fb
            from_pattern = False
        else:
            delta /= 2

    print("\nРЕЗУЛЬТАТ:")
    print("Точка мінімуму:", np.round(base, 6))
    print("Значення функції:", round(Fb, 8))
    print("Кількість базових точок:", bases)
    print("Кількість обчислень функції NF:", NF)

    return base, Fb, NF, bases, np.array(trajectory)


x0 = np.array([-6.0, -4.0])
x_exact = np.array([-1.5, 1.0])
f_exact = -8.75


result1 = hooke_jeeves(F, x0, 1.0, 0.01, "F, Δ₀ = 1")

VERBOSE = False
result2 = hooke_jeeves(F, x0, 0.7, 0.01, "F, Δ₀ = 0.7")

result_G = hooke_jeeves(G, np.array([5.0, -3.0]), 1.0, 0.01, "G")

result_R1 = hooke_jeeves(Rosenbrock, np.array([-1.2, 1.0]), 1.0, 0.01, "Розенброк")

result_R2 = hooke_jeeves(Rosenbrock, np.array([-1.2, 1.0]), 1.0, 0.0001, "Розенброк")


print("\n" + "=" * 75)
print("ЗВЕДЕНА ТАБЛИЦЯ")
print("=" * 75)
print(f"{'Задача':<26} {'Δ₀ / ε':<10} {'n':>4} {'NF':>6} {'x*':<22} {'похибка':>10}")
print("-" * 75)

rows = [
    ("F", 1.0, result1, x_exact),
    ("F", 0.7, result2, x_exact),
    ("G", 1.0, result_G, np.array([1.0, -2.0])),
    ("Розенброк", 0.01, result_R1, np.array([1.0, 1.0])),
    ("Розенброк", 0.0001, result_R2, np.array([1.0, 1.0])),
]

for name, param, res, x_star in rows:
    x_found = res[0]
    err = np.linalg.norm(x_found - x_star)
    x_str = f"({x_found[0]:.4f}; {x_found[1]:.4f})"
    print(f"{name:<26} {param:<10} {res[3]:>4} {res[2]:>6} {x_str:<22} {err:>10.6f}")

print("=" * 75)


x1 = np.linspace(-8, 2, 200)
x2 = np.linspace(-6, 3, 200)
X1, X2 = np.meshgrid(x1, x2)
Z = 3 * X1**2 + 5 * X2**2 + 2 * X1 * X2 + 7 * X1 - 7 * X2

x1g = np.linspace(-2, 6, 400)
x2g = np.linspace(-5, 2, 400)
X1g, X2g = np.meshgrid(x1g, x2g)
Zg = 2 * np.abs(X1g - 1) + 3 * np.abs(X2g + 2) + 0.5 * (X1g - 1) ** 2

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))


ax1.contour(X1, X2, Z, levels=25)
ax1.plot(
    result1[4][:, 0],
    result1[4][:, 1],
    "o-",
    label=f"Δ₀ = 1 (n={result1[3]}, NF={result1[2]})",
)
ax1.plot(
    result2[4][:, 0],
    result2[4][:, 1],
    "s-",
    label=f"Δ₀ = 0.7 (n={result2[3]}, NF={result2[2]})",
)
ax1.scatter(0, 0, color="red", marker="*", s=150, label="Мінімум (0; 0)")
ax1.set_title("F: дві траєкторії")
ax1.set_xlabel("x1")
ax1.set_ylabel("x2")
ax1.grid(True, ls="--", alpha=0.5)
ax1.legend()


ax2.contour(X1g, X2g, Zg, levels=25)
ax2.plot(
    result_G[4][:, 0],
    result_G[4][:, 1],
    "o-",
    color="darkred",
    label=f"n={result_G[3]}, NF={result_G[2]}",
)
ax2.scatter(1, -2, color="red", marker="*", s=150, label="Мінімум (1; -2)")
ax2.set_title("G: негладка функція (злами x1=1, x2=-2)")
ax2.set_xlabel("x1")
ax2.set_ylabel("x2")
ax2.grid(True, ls="--", alpha=0.5)
ax2.legend()

plt.tight_layout()
plt.show()


x1r = np.linspace(-2, 2, 400)
x2r = np.linspace(-1, 3, 400)
X1r, X2r = np.meshgrid(x1r, x2r)
Zr = 100 * (X2r - X1r**2) ** 2 + (1 - X1r) ** 2

plt.figure(figsize=(9, 7))
plt.contour(X1r, X2r, Zr, levels=np.logspace(-2, 3, 25))
plt.plot(
    result_R1[4][:, 0],
    result_R1[4][:, 1],
    "s--",
    color="orange",
    label=f"ε=1e-2 → пастка (n={result_R1[3]}, NF={result_R1[2]})",
)
plt.plot(
    result_R2[4][:, 0],
    result_R2[4][:, 1],
    "o-",
    color="green",
    label=f"ε=1e-4 → дійшов (n={result_R2[3]}, NF={result_R2[2]})",
)
plt.scatter(1, 1, color="red", marker="*", s=150, label="Мінімум (1; 1)")
plt.xlabel("x1")
plt.ylabel("x2")
plt.title("Розенброк: пастка критерію Δ < ε")
plt.grid(True, ls="--", alpha=0.5)
plt.legend()
plt.show()
