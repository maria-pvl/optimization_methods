import numpy as np
import matplotlib.pyplot as plt

EPS = 0.01
DELTA0 = 0.01
GOLD_EPS = 1e-6
MAX_ITER = 500


def F(x):
    x1, x2 = x
    return 3 * x1**2 + 5 * x2**2 + 2 * x1 * x2 + 7 * x1 - 7 * x2


def grad_F(x):
    x1, x2 = x
    return np.array([6 * x1 + 2 * x2 + 7, 10 * x2 + 2 * x1 - 7], dtype=float)


def sven(phi, delta0=DELTA0):
    f0 = phi(0.0)
    f1 = phi(delta0)
    if f1 >= f0:
        return 0.0, delta0

    h_prev = 0.0
    h = delta0
    step = delta0

    for _ in range(60):
        step *= 2.0
        h_next = h + step
        if phi(h_next) >= phi(h):
            return h_prev, h_next
        h_prev, h = h, h_next
    return 0.0, h


def golden_section(phi, a, b, eps=GOLD_EPS):
    tau = (np.sqrt(5.0) - 1.0) / 2.0
    x1 = b - tau * (b - a)
    x2 = a + tau * (b - a)
    f1 = phi(x1)
    f2 = phi(x2)

    while abs(b - a) > eps:
        if f1 <= f2:
            b, x2, f2 = x2, x1, f1
            x1 = b - tau * (b - a)
            f1 = phi(x1)
        else:
            a, x1, f1 = x1, x2, f2
            x2 = a + tau * (b - a)
            f2 = phi(x2)
    return (a + b) / 2.0


def line_search(phi, h_max=np.inf):
    a, b = sven(phi)
    if np.isfinite(h_max):
        b = min(b, h_max)
        a = min(a, b)
        if b <= a + 1e-14:
            return max(0.0, h_max)
    else:
        a = max(0.0, a)

    if b - a <= 1e-14:
        return max(0.0, b)

    h = golden_section(phi, a, b)

    if np.isfinite(h_max) and h_max > 0:
        if phi(h_max) <= phi(max(0.0, h_max - 1e-7)):
            h = h_max
    return h


def project_start(x, A, b):
    x = np.array(x, dtype=float).copy()
    for _ in range(100):
        violation = A @ x - b
        j = int(np.argmax(violation))
        if violation[j] <= 1e-10:
            return x
        aj = A[j]
        x = x - (violation[j] / np.dot(aj, aj)) * aj
    raise RuntimeError("Не вдалося спроєктувати початкову точку.")


def projector(A_active):
    if len(A_active) == 0:
        return np.eye(2)
    return np.eye(2) - A_active.T @ np.linalg.pinv(A_active @ A_active.T) @ A_active


def multipliers(grad, A_active):
    if len(A_active) == 0:
        return np.array([], dtype=float)
    return np.linalg.lstsq(A_active.T, -grad, rcond=None)[0]


def rosen(x_start, A, b, name="Прогін"):
    A = np.array(A, dtype=float)
    b = np.array(b, dtype=float)
    x_original = np.array(x_start, dtype=float)
    x = project_start(x_original, A, b)

    print("\n" + "=" * 95)
    print(name)
    print("=" * 95)

    if np.linalg.norm(x - x_original) > 1e-10:
        print(f"Крок 0: старт {x_original} недопустимий.")
        print(f"Проєкція на допустиму область: x(0) = ({x[0]:.6f}; {x[1]:.6f})")
        print(f"F(x(0)) = {F(x):.6f}")
    else:
        print(f"Початкова точка допустима: x(0) = ({x[0]:.6f}; {x[1]:.6f})")

    active = [i for i in range(len(b)) if abs(A[i] @ x - b[i]) <= 1e-8]
    history = [x.copy()]
    total_nf = 0
    n_grad = 0

    print(
        f"{'k':>3} {'x1':>10} {'x2':>10} {'I':>10} {'d1':>10} {'d2':>10} "
        f"{'h_max':>11} {'h':>10} {'F(x)':>12} {'NF':>5}"
    )

    for k in range(MAX_ITER):
        g = grad_F(x)
        n_grad += 1
        A_active = A[active] if active else np.empty((0, 2))
        P = projector(A_active)
        d = -P @ g

        if np.linalg.norm(d) <= EPS:
            u = multipliers(g, A_active)
            if len(u) == 0 or np.all(u >= -1e-8):
                print(f"\nУмова зупинки: ||d|| = {np.linalg.norm(d):.6g} <= {EPS}")
                break
            pos = int(np.argmin(u))
            released = active[pos]
            print(f"\nВідпускання стіни {released + 1}: множник u = {u[pos]:.6f} < 0")
            active.pop(pos)
            continue

        h_max = np.inf
        fence = None
        for j in range(len(b)):
            if j in active:
                continue
            ad = A[j] @ d
            if ad > 1e-12:
                hj = (b[j] - A[j] @ x) / ad
                if hj >= -1e-10 and hj < h_max:
                    h_max = max(0.0, hj)
                    fence = j

        nf_step = 0

        def phi(h):
            nonlocal nf_step, total_nf
            nf_step += 1
            total_nf += 1
            return F(x + h * d)

        h = line_search(phi, h_max)
        x_new = x + h * d

        hit_fence = (
            fence is not None
            and np.isfinite(h_max)
            and abs(h - h_max) <= 1e-4 * max(1.0, abs(h_max))
        )

        print(
            f"{k:3d} {x[0]:10.5f} {x[1]:10.5f} {str([i + 1 for i in active]):>10} "
            f"{d[0]:10.5f} {d[1]:10.5f} {h_max:11.6f} {h:10.6f} "
            f"{F(x_new):12.6f} {nf_step:5d}"
        )

        x = x_new
        history.append(x.copy())

        if hit_fence and fence not in active:
            active.append(fence)
            active.sort()
            print(f"  Паркан спрацював: активовано стіну {fence + 1}.")

        for j in range(len(b)):
            if abs(A[j] @ x - b[j]) <= 1e-7 and j not in active:
                active.append(j)
                active.sort()

        if np.linalg.norm(h * d) <= 1e-12:
            break

    A_active = A[active] if active else np.empty((0, 2))
    g_final = grad_F(x)
    n_grad += 1
    u = multipliers(g_final, A_active)
    residual = g_final + A_active.T @ u if len(active) else g_final
    violations = np.maximum(A @ x - b, 0.0)

    print("\nРезультат:")
    print(f"x* = ({x[0]:.8f}; {x[1]:.8f})")
    print(f"F(x*) = {F(x):.8f}")
    print(f"Активні стіни = {[i + 1 for i in active]}")
    print(f"Множники u = {u}")
    print(f"Перевірка ||grad F + A_I^T u|| = {np.linalg.norm(residual):.8g}")
    print(f"Кількість обчислень F: NF = {total_nf}")
    print(f"Кількість обчислень grad F: Ngrad = {n_grad}")
    print(f"Максимальне порушення = {np.max(violations):.8g}")

    return {
        "x": x,
        "F": F(x),
        "history": np.array(history),
        "iterations": len(history) - 1,
        "NF": total_nf,
        "Ngrad": n_grad,
        "active": active,
        "u": u,
        "violation": float(np.max(violations)),
    }


def penalty_value(x, r, A, b):
    v = np.maximum(A @ x - b, 0.0)
    return F(x) + r * np.dot(v, v)


def penalty_grad(x, r, A, b):
    v = np.maximum(A @ x - b, 0.0)
    return grad_F(x) + 2 * r * (A.T @ v)


def penalty_fr(x0, A, b, eps=0.01, max_iter=1000):
    x = np.array(x0, dtype=float)
    r = 1.0
    c = 10.0
    total_nf = 0
    total_ng = 0
    iterations = 0
    history = [x.copy()]

    for _ in range(12):

        def fun(z):
            nonlocal total_nf
            total_nf += 1
            return penalty_value(z, r, A, b)

        def gr(z):
            nonlocal total_ng
            total_ng += 1
            return penalty_grad(z, r, A, b)

        g = gr(x)
        d = -g

        for k in range(max_iter):
            if np.linalg.norm(g) <= eps:
                break
            phi = lambda h: fun(x + h * d)
            a, bb = sven(phi)
            h = golden_section(phi, a, bb)
            x_new = x + h * d
            g_new = gr(x_new)
            beta = np.dot(g_new, g_new) / max(np.dot(g, g), 1e-30)
            d = -g_new + beta * d
            x, g = x_new, g_new
            iterations += 1

        history.append(x.copy())
        violation = np.max(np.maximum(A @ x - b, 0.0))
        if violation <= 0.001:
            break
        r *= c

    return x, iterations, total_nf, total_ng, float(violation), np.array(history)


def draw_graph(results, A, b, title, penalty_history=None):
    all_points = [res["history"] for res in results.values()]
    if penalty_history is not None:
        all_points.append(penalty_history)
    all_points = np.vstack(all_points)

    xmin, xmax = all_points[:, 0].min() - 2, all_points[:, 0].max() + 2
    ymin, ymax = all_points[:, 1].min() - 2, all_points[:, 1].max() + 2

    xx, yy = np.meshgrid(np.linspace(xmin, xmax, 400), np.linspace(ymin, ymax, 400))
    zz = F([xx, yy])

    plt.figure(figsize=(10, 8))
    levels = np.linspace(np.min(zz), np.percentile(zz, 35), 18)
    plt.contour(xx, yy, zz, levels=levels, cmap="Blues")

    for j, (a, bj) in enumerate(zip(A, b)):
        if abs(a[1]) > 1e-12:
            xline = np.linspace(xmin, xmax, 300)
            yline = (bj - a[0] * xline) / a[1]
            plt.plot(xline, yline, linewidth=2, label=f"Стіна {j + 1}")
        elif abs(a[0]) > 1e-12:
            plt.axvline(bj / a[0], linewidth=2, label=f"Стіна {j + 1}")

    colors = ["tab:red", "tab:green", "tab:purple", "tab:orange"]
    for idx, (name, res) in enumerate(results.items()):
        path = res["history"]
        color = colors[idx % len(colors)]
        plt.plot(path[:, 0], path[:, 1], "o-", color=color, label=name, markersize=4)
        plt.scatter(path[0, 0], path[0, 1], marker="s", s=60, color=color)
        plt.scatter(path[-1, 0], path[-1, 1], marker="*", s=140, color=color)

    if penalty_history is not None:
        plt.plot(
            penalty_history[:, 0],
            penalty_history[:, 1],
            "s--",
            color="tab:brown",
            label="Штрафний метод (ЛР 11)",
            markersize=5,
        )

    plt.xlim(xmin, xmax)
    plt.ylim(ymin, ymax)
    plt.xlabel("x1")
    plt.ylabel("x2")
    plt.title(title)
    plt.grid(True)
    plt.legend()
    plt.axis("equal")
    plt.tight_layout()
    plt.show()


def project_outside_circle(x, R):
    x = np.array(x, dtype=float)
    norm = np.linalg.norm(x)
    if norm < R:
        if norm < 1e-12:
            return np.array([R, 0.0])
        return R * x / norm
    return x


def circle_projected_gradient(x0, R=3.0, h=0.1, eps=0.01, max_iter=10000):
    x = project_outside_circle(x0, R)
    path = [x.copy()]
    for _ in range(max_iter):
        x_new = project_outside_circle(x - h * grad_F(x), R)
        path.append(x_new.copy())
        if np.linalg.norm(x_new - x) <= eps:
            x = x_new
            break
        x = x_new
    return x, np.array(path)


if __name__ == "__main__":
    A1 = np.array([[1.0, -2.0]])
    b1 = np.array([-3.0])
    A2 = np.array([[0.0, 1.0]])
    b2 = np.array([0.0])

    x0_run1 = np.array([-6.0, -4.0])
    x0_run2 = np.array([-11.0, -2.0])

    run1 = rosen(x0_run1, A1, b1, "Прогін 1: x1 - 2x2 <= -3")

    A12 = np.vstack([A1, A2])
    b12 = np.concatenate([b1, b2])
    run2 = rosen(x0_run2, A12, b12, "Прогін 2: x1 - 2x2 <= -3, x2 <= 0")

    x0_inside = np.array([-4.0, 0.0])
    run2_inside = rosen(x0_inside, A12, b12, "Прогін 2 (зсередини): старт (-4, 0)")

    print("\n" + "=" * 80)
    print("ПОРІВНЯННЯ З ЛР 11")
    print("=" * 80)
    xp, itp, nfp, ngp, vp, hist_penalty = penalty_fr(x0_run2, A12, b12)

    print(
        f"{'Метод':<25}{'Ітерації':>10}{'NF':>10}{'Ngrad':>10}{'F(x)':>12}{'Порушення':>13}"
    )
    u_rosen = run2["u"] if len(run2["u"]) > 0 else []
    lam_str = (
        str([round(float(val), 2) for val in u_rosen]) if len(u_rosen) > 0 else "[]"
    )

    print(
        f"{'Розен (1+2)':<25}{run2['iterations']:>10}{run2['NF']:>10}{run2['Ngrad']:>10}"
        f"{run2['F']:>12.6f}{run2['violation']:>13.6g}  (λ = {lam_str})"
    )
    print(
        f"{'Штрафний метод (ЛР11)':<25}{itp:>10}{nfp:>10}{ngp:>10}"
        f"{F(xp):>12.6f}{vp:>13.6g}"
    )

    draw_graph(
        {
            "Розен: Обм. 1, старт (-6;-4)": run1,
            "Розен: Обм. 1+2, старт (-11;-2)": run2,
            "Розен: Обм. 1+2, старт (-4;0)": run2_inside,
        },
        np.vstack([A1, A2]),
        np.concatenate([b1, b2]),
        "Варіант 10: Метод Розена та порівняння з ЛР 11",
        penalty_history=hist_penalty,
    )

    print("\n" + "=" * 80)
    print("ПРОЄКЦІЯ ПОЗА КОЛОМ R=3")
    print("=" * 80)
    circle_starts = [x0_run1, x0_run2]
    circle_paths = {}

    for i, start in enumerate(circle_starts, start=1):
        xc, path = circle_projected_gradient(start, R=3.0, h=0.1)
        circle_paths[f"Старт {i} ({start[0]:.1f}; {start[1]:.1f})"] = {
            "history": path,
            "x": xc,
            "F": F(xc),
        }
        print(
            f"Старт {i} ({start[0]:.1f}; {start[1]:.1f}): "
            f"x = ({xc[0]:.6f}; {xc[1]:.6f}), "
            f"F = {F(xc):.6f}, ||x|| = {np.linalg.norm(xc):.6f}, "
            f"ітерацій = {len(path) - 1}"
        )

    plt.figure(figsize=(9, 7))
    xx, yy = np.meshgrid(np.linspace(-13, 4, 400), np.linspace(-6, 4, 400))
    zz = F([xx, yy])
    plt.contour(xx, yy, zz, levels=20, cmap="Blues")

    circle = plt.Circle(
        (0, 0), 3, fill=False, linestyle="--", linewidth=2, label="Коло R=3"
    )
    plt.gca().add_patch(circle)

    for name, res in circle_paths.items():
        path = res["history"]
        plt.plot(path[:, 0], path[:, 1], "o-", label=name, markersize=3)
        plt.scatter(path[0, 0], path[0, 1], marker="s", s=60)
        plt.scatter(path[-1, 0], path[-1, 1], marker="*", s=140)

    plt.xlabel("x1")
    plt.ylabel("x2")
    plt.title("Проєкційний метод для області поза колом R=3")
    plt.axis("equal")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show()
