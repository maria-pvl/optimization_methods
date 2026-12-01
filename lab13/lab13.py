from fractions import Fraction as Fr
from itertools import combinations
import matplotlib.pyplot as plt


def to_frac(x):
    if isinstance(x, Fr):
        return x
    return Fr(str(x))


def frac_str(x):
    x = to_frac(x)

    if x.denominator == 1:
        return str(x.numerator)

    return f"{x.numerator}/{x.denominator}"


def print_table(T, basis, names, iteration, title):

    print(f"\n{title} — ітерація {iteration}")

    headers = ["Базис"] + names + ["b"]
    rows = []

    for i, row in enumerate(T[:-1]):
        rows.append([names[basis[i]]] + [frac_str(v) for v in row])

    rows.append(["F"] + [frac_str(v) for v in T[-1]])

    widths = [
        max(len(headers[j]), max(len(row[j]) for row in rows))
        for j in range(len(headers))
    ]

    line = "-+-".join("-" * w for w in widths)

    print(" | ".join(headers[j].rjust(widths[j]) for j in range(len(headers))))
    print(line)

    for row in rows:
        print(" | ".join(row[j].rjust(widths[j]) for j in range(len(row))))

    print(f"Базисна точка: ", end="")

    values = {names[basis[i]]: T[i][-1] for i in range(len(basis))}
    x1 = values.get("x1", Fr(0))
    x2 = values.get("x2", Fr(0))

    print(f"({frac_str(x1)}; {frac_str(x2)})")
    print(f"Значення цільової функції: {frac_str(T[-1][-1])}")


def get_solution(T, basis, n):

    x = [Fr(0) for _ in range(n)]

    for i, bi in enumerate(basis):
        x[bi] = T[i][-1]

    return x


def simplex_method(T, basis, c, names, rule="dantzig", title="Симплекс-метод"):

    T = [row[:] for row in T]
    basis = basis[:]

    m = len(basis)
    n = len(c)

    T.append([-to_frac(v) for v in c] + [Fr(0)])

    for i, bi in enumerate(basis):
        cb = to_frac(c[bi])

        if cb != 0:
            T[-1] = [T[-1][j] + cb * T[i][j] for j in range(n + 1)]

    path = []
    iteration = 0

    while True:
        x = get_solution(T, basis, n)
        path.append((x[:], T[-1][-1]))

        print_table(T, basis, names, iteration, title)

        candidates = [j for j in range(n) if T[-1][j] < 0]

        if not candidates:
            break

        if rule == "bland":
            entering = min(candidates)
        else:
            entering = min(candidates, key=lambda j: T[-1][j])

        ratios = []

        for i in range(m):
            if T[i][entering] > 0:
                ratio = T[i][-1] / T[i][entering]
                ratios.append((ratio, i))

        if not ratios:
            raise ValueError("Цільова функція необмежена — " "немає ведучого рядка.")

        min_ratio = min(r[0] for r in ratios)

        tied_rows = [i for ratio, i in ratios if ratio == min_ratio]

        if rule == "bland":
            leaving = min(tied_rows, key=lambda i: basis[i])
        else:
            leaving = min(tied_rows)

        pivot = T[leaving][entering]

        T[leaving] = [value / pivot for value in T[leaving]]

        for i in range(m + 1):
            if i != leaving:
                factor = T[i][entering]

                if factor != 0:
                    T[i] = [T[i][j] - factor * T[leaving][j] for j in range(n + 1)]

        basis[leaving] = entering
        iteration += 1

        if iteration > 100:
            raise RuntimeError("Перевищено кількість ітерацій.")

    x = get_solution(T, basis, n)

    return T, basis, x, T[-1][-1], path


def simplex_part1(rule="dantzig"):

    print("\n" + "=" * 75)
    print("ЧАСТИНА 1. СИМПЛЕКС-МЕТОД")
    print("=" * 75)

    names = ["x1", "x2", "s1", "s2", "s3"]

    A = [[1, 0, 1, 0, 0], [0, 1, 0, 1, 0], [4, 4, 0, 0, 1]]

    b = [6, 8, 40]
    c = [5, 4, 0, 0, 0]

    basis = [2, 3, 4]

    T = [[to_frac(v) for v in row] + [to_frac(rhs)] for row, rhs in zip(A, b)]

    T, basis, x, z, path = simplex_method(
        T, basis, c, names, rule, title=f"Частина 1 ({rule})"
    )

    print("\nРезультат:")
    print(f"x1 = {frac_str(x[0])}")
    print(f"x2 = {frac_str(x[1])}")
    print(f"Z max = {frac_str(z)}")

    shadow_prices = T[-1][2:5]

    print("\nТіньові ціни:")
    for i, value in enumerate(shadow_prices, 1):
        print(f"y{i} = {frac_str(value)}")

    return x, z, path, shadow_prices


def simplex_part2():

    print("\n" + "=" * 75)
    print("ЧАСТИНА 2. ДВОФАЗНИЙ СИМПЛЕКС-МЕТОД")
    print("=" * 75)

    names = ["x1", "x2", "s1", "s2", "s3", "a1"]

    A = [[3, 1, -1, 0, 0, 1], [1, 0, 0, 1, 0, 0], [0, 1, 0, 0, 1, 0]]

    b = [14, 6, 8]

    basis = [5, 3, 4]

    T = [[to_frac(v) for v in row] + [to_frac(rhs)] for row, rhs in zip(A, b)]

    print("\nФАЗА 1. Пошук допустимого базису")

    c1 = [0, 0, 0, 0, 0, -1]

    T, basis, x, value, path1 = simplex_method(T, basis, c1, names, title="Фаза 1")

    if value != 0:
        raise ValueError("Задача не має допустимого розв'язку.")

    print("\nДопустимий базис знайдено.")

    artificial_index = 5
    i = 0

    while i < len(basis):

        if basis[i] == artificial_index:

            entering = None

            for j in range(5):
                if j not in basis and T[i][j] != 0:
                    entering = j
                    break

            if entering is not None:
                pivot = T[i][entering]

                T[i] = [value / pivot for value in T[i]]

                for k in range(len(T)):
                    if k != i:
                        factor = T[k][entering]

                        if factor != 0:
                            T[k] = [
                                T[k][j] - factor * T[i][j] for j in range(len(T[k]))
                            ]

                basis[i] = entering
                i += 1

            else:

                T.pop(i)
                basis.pop(i)

        else:
            i += 1

    for row in T:
        del row[artificial_index]

    T = T[:-1]

    names2 = ["x1", "x2", "s1", "s2", "s3"]

    print("\nФАЗА 2. Оптимізація початкової цільової функції")

    c2 = [-7, -1, 0, 0, 0]

    T, basis, x, value, path2 = simplex_method(T, basis, c2, names2, title="Фаза 2")

    w_min = -value

    print("\nРезультат:")
    print(f"x1 = {frac_str(x[0])}")
    print(f"x2 = {frac_str(x[1])}")
    print(f"W min = {frac_str(w_min)}")

    return x, w_min, path1, path2


def find_vertices(constraints):

    lines = [(1, 0, 0), (0, 1, 0)]

    for a, b, sign, rhs in constraints:
        lines.append((a, b, rhs))

    vertices = []

    for first, second in combinations(lines, 2):

        a1, b1, c1 = first
        a2, b2, c2 = second

        determinant = a1 * b2 - a2 * b1

        if determinant == 0:
            continue

        x1 = Fr(c1 * b2 - c2 * b1, determinant)
        x2 = Fr(a1 * c2 - a2 * c1, determinant)

        if x1 < 0 or x2 < 0:
            continue

        valid = True

        for a, b, sign, rhs in constraints:
            left = a * x1 + b * x2

            if sign == "<=" and left > rhs:
                valid = False
                break

            if sign == ">=" and left < rhs:
                valid = False
                break

        if valid and (x1, x2) not in vertices:
            vertices.append((x1, x2))

    if vertices:
        center_x = sum(p[0] for p in vertices) / len(vertices)
        center_y = sum(p[1] for p in vertices) / len(vertices)

        vertices.sort(
            key=lambda p: __import__("math").atan2(
                float(p[1] - center_y), float(p[0] - center_x)
            )
        )

    return vertices


def print_vertices(vertices, objective, name):
    print("\n" + name)
    print("-" * 45)
    print(f"{'Вершина':<15}{'x1':<12}{'x2':<12}{'Цільова функція'}")

    for i, (x1, x2) in enumerate(vertices, 1):
        value = objective[0] * x1 + objective[1] * x2

        print(
            f"{i:<15}" f"{frac_str(x1):<12}" f"{frac_str(x2):<12}" f"{frac_str(value)}"
        )


def plot_problem(
    constraints, objective, vertices, optimum, title, maximize=True, paths=None
):

    fig, ax = plt.subplots(figsize=(9, 7))

    max_x = max(float(p[0]) for p in vertices) + 2
    max_y = max(float(p[1]) for p in vertices) + 2

    xs = [float(p[0]) for p in vertices]
    ys = [float(p[1]) for p in vertices]

    ax.fill(xs, ys, alpha=0.25, label="Допустима область")

    ax.plot(xs + [xs[0]], ys + [ys[0]], linewidth=2, label="Межа допустимої області")

    x_values = [i / 100 for i in range(int(max_x * 100) + 1)]

    for a, b, sign, rhs in constraints:

        if b != 0:
            y_values = [(rhs - a * x) / b for x in x_values]

            ax.plot(
                x_values, y_values, linestyle="--", label=f"{a}x1 + {b}x2 {sign} {rhs}"
            )

        elif a != 0:
            ax.axvline(rhs / a, linestyle="--", label=f"{a}x1 {sign} {rhs}")

    c1, c2 = objective
    opt_value = c1 * optimum[0] + c2 * optimum[1]

    if c2 != 0:
        level_y = [(float(opt_value) - c1 * x) / c2 for x in x_values]

        ax.plot(
            x_values,
            level_y,
            color="black",
            linewidth=1.5,
            label=f"Лінія рівня: {c1}x1 + {c2}x2 = {frac_str(opt_value)}",
        )

    ax.scatter(xs, ys, color="blue", zorder=3)

    for i, (x, y) in enumerate(vertices, 1):
        ax.annotate(
            f"{i} ({frac_str(x)}; {frac_str(y)})",
            (float(x), float(y)),
            xytext=(5, 7),
            textcoords="offset points",
        )

    ax.scatter(
        float(optimum[0]),
        float(optimum[1]),
        color="red",
        s=90,
        marker="*",
        label="Оптимум",
        zorder=5,
    )

    if paths:
        for label, path in paths.items():
            px = [float(item[0][0]) for item in path]
            py = [float(item[0][1]) for item in path]

            ax.plot(px, py, marker="o", linewidth=1.5, label=f"Шлях ({label})")

    ax.set_xlim(0, max_x)
    ax.set_ylim(0, max_y)

    ax.set_xlabel("x1")
    ax.set_ylabel("x2")
    ax.set_title(title)

    ax.grid(True)
    ax.legend()
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":

    constraints1 = [(1, 0, "<=", 6), (0, 1, "<=", 8), (4, 4, "<=", 40)]

    objective1 = (5, 4)

    vertices1 = find_vertices(constraints1)

    print_vertices(vertices1, objective1, "ВЕРШИНИ ДОПУСТИМОЇ ОБЛАСТІ — ЧАСТИНА 1")

    x_d, z_d, path_d, shadows = simplex_part1("dantzig")

    x_b, z_b, path_b, _ = simplex_part1("bland")

    print("\nПорівняння методів:")
    print(
        f"Данциг: Z = {frac_str(z_d)}, точка = "
        f"({frac_str(x_d[0])}; {frac_str(x_d[1])})"
    )
    print(
        f"Бленд:  Z = {frac_str(z_b)}, точка = "
        f"({frac_str(x_b[0])}; {frac_str(x_b[1])})"
    )

    plot_problem(
        constraints1,
        objective1,
        vertices1,
        (x_d[0], x_d[1]),
        "Частина 1. Графічний метод і шляхи симплекс-методів",
        maximize=True,
        paths={"Данциг": path_d, "Бленд": path_b},
    )

    print("\n" + "=" * 75)
    print("ПЕРЕВІРКА ДВОЇСТОСТІ")
    print("=" * 75)

    print("Тіньові ціни:")
    for i, value in enumerate(shadows, 1):
        print(f"y{i} = {frac_str(value)}")

    dual_value = 6 * shadows[0] + 8 * shadows[1] + 40 * shadows[2]

    print(f"\nЗначення двоїстої цільової функції: " f"{frac_str(dual_value)}")

    print("Перевірка сильної двоїстості:")
    print(f"Z* = {frac_str(z_d)}")
    print(f"D* = {frac_str(dual_value)}")

    if z_d == dual_value:
        print("Умова сильної двоїстості виконується.")

    constraints2 = [(3, 1, ">=", 14), (1, 0, "<=", 6), (0, 1, "<=", 8)]

    objective2 = (7, 1)

    vertices2 = find_vertices(constraints2)

    print_vertices(vertices2, objective2, "ВЕРШИНИ ДОПУСТИМОЇ ОБЛАСТІ — ЧАСТИНА 2")

    x2, w_min, path1, path2 = simplex_part2()

    plot_problem(
        constraints2,
        objective2,
        vertices2,
        (x2[0], x2[1]),
        "Частина 2. Двофазний симплекс-метод",
        maximize=False,
    )
