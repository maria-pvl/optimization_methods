import math
import matplotlib.pyplot as plt


def f(x):
    return (
        x * math.atan(x) - 0.5 * math.log(1 + x**2) + (2 - x) * math.log(2 - x) + x - 2
    )


def df(x):
    return math.atan(x) - math.log(2 - x)


x_prev = 0.35
x_curr = 0.55
eps = 0.001

df_prev = df(x_prev)
df_curr = df(x_curr)

Ndf = 2

print("Метод січних")
print("Початковий інтервал:", x_prev, ";", x_curr)
print("Точність:", eps)

if df_prev * df_curr >= 0:
    print("Помилка: похідні на кінцях інтервалу повинні мати різні знаки.")
    raise SystemExit

if abs(df_prev) < abs(df_curr):
    x_min = x_prev
    df_min = df_prev
else:
    x_min = x_curr
    df_min = df_curr

print("\nТаблиця ітерацій:")
print("-" * 125)

print(
    f"{'k':<5}"
    f"{'x(k-1)':<14}"
    f"{'f\'(x(k-1))':<17}"
    f"{'x(k)':<14}"
    f"{'f\'(x(k))':<17}"
    f"{'x(k+1)':<14}"
    f"{'f\'(x(k+1))':<17}"
    f"{'f(x(k+1))':<14}"
    f"{'Замінено':<12}"
)

print("-" * 125)

k = 1

first_secant = None
second_secant = None

while True:

    denominator = df_curr - df_prev

    if denominator == 0:
        print("Пошук зупинено: знаменник дорівнює нулю.")
        break

    x_new = x_curr - (df_curr * (x_curr - x_prev) / denominator)

    if x_new >= 2:
        print("Пошук зупинено: точка поза областю визначення.")
        break

    df_new = df(x_new)
    Ndf += 1

    f_new = f(x_new)

    if abs(df_new) < abs(df_min):
        x_min = x_new
        df_min = df_new

    if k == 1:
        first_secant = (x_prev, df_prev, x_curr, df_curr)

    if x_new == x_prev or x_new == x_curr:
        print("Нова точка збігається з наявною. Пошук зупинено.")
        break

    if abs(df_new) <= eps:
        replaced = "Не потрібно"
    elif df_prev * df_new > 0:
        replaced = "x(k-1)"
    else:
        replaced = "x(k)"

    print(
        f"{k:<5}"
        f"{x_prev:<14.4f}"
        f"{df_prev:<17.4f}"
        f"{x_curr:<14.4f}"
        f"{df_curr:<17.4f}"
        f"{x_new:<14.4f}"
        f"{df_new:<17.4f}"
        f"{f_new:<14.4f}"
        f"{replaced:<12}"
    )

    if abs(df_new) <= eps:
        x_min = x_new
        df_min = df_new
        break

    if k == 1:
        if replaced == "x(k-1)":
            second_secant = (x_new, df_new, x_curr, df_curr)
        else:
            second_secant = (x_prev, df_prev, x_new, df_new)

    if df_prev * df_new > 0:
        x_prev = x_new
        df_prev = df_new
    else:
        x_curr = x_new
        df_curr = df_new

    k += 1


print("-" * 125)
print("Кількість обчислень f'(x):", Ndf)

print("\nРезультат:")
print("x_min =", round(x_min, 2))
print("f(x_min) =", round(f(x_min), 4))
print("|f'(x_min)| =", round(abs(df_min), 4))


x_values = []

start = 0.35
end = 0.55
step = (end - start) / 200

x = start

while x <= end:
    x_values.append(x)
    x += step

phi_values = []

for x in x_values:
    phi_values.append(df(x))

plt.plot(x_values, phi_values, label="φ(x) = f'(x)")

if first_secant is not None:
    xa, ya, xb, yb = first_secant
    plt.plot([xa, xb], [ya, yb], label="Перша січна")

if second_secant is not None:
    xa, ya, xb, yb = second_secant
    plt.plot([xa, xb], [ya, yb], label="Друга січна")

plt.scatter([0.35, 0.55], [df(0.35), df(0.55)], label="Початкові точки")

plt.scatter([x_min], [df_min], label="Знайдений мінімум")

plt.axhline(0)
plt.xlabel("x")
plt.ylabel("φ(x)")
plt.title("Метод січних")
plt.grid()
plt.legend()
plt.show()
