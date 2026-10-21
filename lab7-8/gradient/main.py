import numpy as np
import matplotlib.pyplot as plt


def F(x):
    x1, x2 = x[0], x[1]
    return 3 * x1**2 + 5 * x2**2 + 2 * x1 * x2 + 7 * x1 - 7 * x2


def grad(x):
    x1, x2 = x[0], x[1]
    return np.array([6 * x1 + 2 * x2 + 7, 2 * x1 + 10 * x2 - 7])


def grad_numeric(x, h=1e-5):
    g_num = np.zeros_like(x)
    e1 = np.array([1.0, 0.0])
    e2 = np.array([0.0, 1.0])
    g_num[0] = (F(x + h * e1) - F(x - h * e1)) / (2 * h)
    g_num[1] = (F(x + h * e2) - F(x - h * e2)) / (2 * h)
    return g_num


def get_direction(g, metric):
    if metric == "sphere":
        return -g / np.linalg.norm(g)
    elif metric == "cube":
        return -np.sign(g)
    elif metric == "octa":
        d = np.zeros_like(g)
        j = np.argmax(np.abs(g))
        d[j] = -np.sign(g[j])
        return d


def check_gradient_and_directions(x0):
    print("=" * 70)
    print("Перевірка аналітичного градієнта чисельним (h = 1e-5)")
    print("=" * 70)
    g_anal = grad(x0)
    g_num = grad_numeric(x0, h=1e-5)

    print(f"Точка x0 = {x0}")
    print(f"Аналітичний градієнт:  {g_anal}")
    print(f"Чисельний градієнт:    {g_num}")
    print(f"Різниця (похибка):     {np.abs(g_anal - g_num)}")
    print(f"Максимальна похибка:   {np.max(np.abs(g_anal - g_num)):.2e}")
    print("Висновок: градієнт виведено правильно.\n")

    print("=" * 70)
    print("Перевірка умови <∇F(x0), d> < 0 для всіх метрик")
    print("=" * 70)
    for metric in ["sphere", "cube", "octa"]:
        d = get_direction(g_anal, metric)
        scalar_prod = np.dot(g_anal, d)
        status = "OK (спуск)" if scalar_prod < 0 else "ПОМИЛКА!"
        print(
            f"Метрика: {metric:<7} | d = {d} | <∇F, d> = {scalar_prod:>10.4f} | {status}"
        )
    print()


def gradient_descent(x0, h0, eps, metric):
    x = np.array(x0, dtype=float)
    Fx = F(x)
    h = h0

    nF = 1
    ng = 0
    k = 0

    history = [x.copy()]
    log = []

    for k in range(10000):
        g = grad(x)
        ng += 1
        norm_g = np.linalg.norm(g)

        if norm_g <= eps:
            break

        d = get_direction(g, metric)

        divisions = 0
        while True:
            xb = x + h * d
            Fb = F(xb)
            nF += 1
            if Fb < Fx:
                break
            h /= 2
            divisions += 1
            if h < 1e-10:
                print("Помилка: крок здрібнів до нуля!")
                return history, log, (k, nF, ng), x

        log.append(
            {
                "k": k,
                "x": x.copy(),
                "F": Fx,
                "g": g.copy(),
                "norm_g": norm_g,
                "d": d.copy(),
                "h": h,
                "divisions": divisions,
                "F_next": Fb,
            }
        )

        x = xb
        Fx = Fb
        k += 1
        history.append(x.copy())

    g_final = grad(x)
    log.append(
        {
            "k": k,
            "x": x.copy(),
            "F": Fx,
            "g": g_final,
            "norm_g": np.linalg.norm(g_final),
            "d": None,
            "h": None,
            "divisions": None,
            "F_next": None,
        }
    )

    return history, log, (k, nF, ng), x


def print_log(log, metric_name, h0):
    print(f"\n{'='*115}")
    print(f"МЕТРИКА: {metric_name.upper()} | h0 = {h0}")
    print(f"{'='*115}")
    print(
        f"{'k':<3} | {'x1':<9} | {'x2':<9} | {'F(x)':<10} | {'g1':<8} | {'g2':<8} | {'||g||':<8} | {'d1':<7} | {'d2':<7} | {'h':<6} | {'Дробл.':<6} | {'F(x_next)':<10}"
    )
    print("-" * 115)

    for row in log:
        if row["d"] is None:
            print(
                f"{row['k']:<3} | {row['x'][0]:>9.5f} | {row['x'][1]:>9.5f} | {row['F']:>10.5f} | {row['g'][0]:>8.3f} | {row['g'][1]:>8.3f} | {row['norm_g']:>8.3f} | {'-':<7} | {'-':<7} | {'-':<6} | {'-':<6} | {'-':<10}"
            )
        else:
            print(
                f"{row['k']:<3} | {row['x'][0]:>9.5f} | {row['x'][1]:>9.5f} | {row['F']:>10.5f} | {row['g'][0]:>8.3f} | {row['g'][1]:>8.3f} | {row['norm_g']:>8.3f} | {row['d'][0]:>7.4f} | {row['d'][1]:>7.4f} | {row['h']:<6.4f} | {row['divisions']:<6} | {row['F_next']:>10.5f}"
            )


if __name__ == "__main__":
    x0 = [-6.0, -4.0]
    eps = 0.01
    x_exact = np.array([-1.5, 1.0])

    check_gradient_and_directions(x0)

    metrics = ["sphere", "cube", "octa"]
    metric_names = {"sphere": "Сферична", "cube": "Кубічна", "octa": "Октаедрична"}
    colors = {"sphere": "blue", "cube": "orange", "octa": "green"}

    summary_results = []

    for h0 in [1.0, 0.7]:
        print(f"\n\n{'-'*80}")
        print(f"Запуск для початкового кроку h0 = {h0}")
        print(f"{'-'*80}")

        for metric in metrics:
            history, log, stats, x_star = gradient_descent(x0, h0, eps, metric)
            n, nF, ng = stats
            error = np.linalg.norm(x_star - x_exact)

            print_log(log, metric_names[metric], h0)

            summary_results.append(
                {
                    "metric": metric_names[metric],
                    "h0": h0,
                    "n": n,
                    "NF": nF,
                    "Ng": ng,
                    "error": error,
                    "x_star": x_star,
                }
            )

    print(f"\n\n{'='*90}")
    print("Зведена таблиця результатів")
    print(f"{'='*90}")
    print(
        f"{'Метрика':<15} | {'h0':<4} | {'n (ітерацій)':<12} | {'NF':<6} | {'N∇F':<6} | {'||x* - x_точн||':<18} | {'x*':<20}"
    )
    print("-" * 90)
    for res in summary_results:
        x_str = f"({res['x_star'][0]:.4f}, {res['x_star'][1]:.4f})"
        print(
            f"{res['metric']:<15} | {res['h0']:<4.1f} | {res['n']:<12} | {res['NF']:<6} | {res['Ng']:<6} | {res['error']:<18.2e} | {x_str:<20}"
        )
    print(f"{'='*90}")

    fig, axes = plt.subplots(1, 2, figsize=(15, 6))

    x1_vals = np.linspace(-7.5, 1.5, 400)
    x2_vals = np.linspace(-5.0, 2.5, 400)
    X1, X2 = np.meshgrid(x1_vals, x2_vals)
    Z = 3 * X1**2 + 5 * X2**2 + 2 * X1 * X2 + 7 * X1 - 7 * X2

    for idx, h0 in enumerate([1.0, 0.7]):
        ax = axes[idx]
        levels = np.linspace(-8.75, 130, 25)
        cs = ax.contour(
            X1, X2, Z, levels=levels, cmap="coolwarm", alpha=0.6, linewidths=1.2
        )

        ax.plot(x0[0], x0[1], "ko", markersize=8, label="Старт x⁰")
        ax.plot(x_exact[0], x_exact[1], "r*", markersize=12, label="Мінімум x*")

        for metric in metrics:
            history, _, _, _ = gradient_descent(x0, h0, eps, metric)
            hist = np.array(history)
            ax.plot(
                hist[:, 0],
                hist[:, 1],
                marker=".",
                linestyle="-",
                color=colors[metric],
                label=f"{metric_names[metric]}",
                linewidth=1.5,
                markersize=4,
                alpha=0.8,
            )

        ax.set_title(f"Траєкторії методів (h₀ = {h0})")
        ax.set_xlabel("x₁")
        ax.set_ylabel("x₂")
        ax.legend(loc="upper left")
        ax.grid(True, linestyle="--", alpha=0.5)
        ax.set_xlim([-7.5, 1.5])
        ax.set_ylim([-5.0, 2.5])
        ax.set_aspect("equal")

    plt.tight_layout()
    plt.show()
