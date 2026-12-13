"""Synthetic grade-5 problems with exact answers, written from scratch for this homework (own generators;
not the dataset's). Each generator returns (statement, answer_value). Used only to make teacher-solved SFT data.

    python src/synth.py <n_per_skill> <out.csv> [seed]
"""
import random
import sys
from fractions import Fraction
from math import gcd

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from common import fmt_value  # noqa: E402


def dec(r, lo, hi, places):
    """A random decimal with exactly `places` digits after the point, as (Fraction, '12,5')."""
    q = 10 ** places
    n = r.randint(lo * q, hi * q)
    while places and n % 10 == 0:
        n = r.randint(lo * q, hi * q)
    v = Fraction(n, q)
    s = f"{n // q},{str(n % q).rjust(places, '0')}" if places else str(n)
    return v, s


def g_avg(r):
    k = r.randint(3, 5)
    while True:
        xs = [r.randint(5, 60) for _ in range(k)]
        if sum(xs) % k == 0:
            break
    items = ", ".join(map(str, xs[:-1])) + f" і {xs[-1]}"
    if r.random() < 0.6:
        return f"Знайди середнє арифметичне чисел {items}.", sum(xs) // k
    what, unit = r.choice([("температуру повітря", "°C"), ("масу кавуна", "кг"), ("довжину кроку", "см"),
                           ("кількість учнів у класі", "")])
    vals = ", ".join(f"{x} {unit}".strip() for x in xs)
    return f"Протягом кількох днів вимірювали {what}: {vals}. Знайди середнє значення.", sum(xs) // k


def g_dadd(r):
    a, sa = dec(r, 1, 60, r.choice([1, 2]))
    b, sb = dec(r, 1, 60, r.choice([1, 2]))
    return f"Обчисли: {sa} + {sb}", a + b


def g_dsub(r):
    a, sa = dec(r, 5, 90, r.choice([1, 2]))
    b, sb = dec(r, 1, 40, r.choice([1, 2]))
    if b >= a:
        a, sa, b, sb = b, sb, a, sa
    if a == b:
        return g_dsub(r)
    return f"Обчисли: {sa} - {sb}", a - b


def g_dmul10(r):
    a, sa = dec(r, 0, 999, r.choice([1, 2, 3])) if r.random() < 0.8 else dec(r, 10, 999, 0)
    k = r.choice([10, 100, 1000])
    if r.random() < 0.5:
        return f"Обчисли: {sa} × {k}", a * k
    return f"Обчисли: {sa} : {k}", a / k


def g_eq_addsub(r):
    x, b = r.randint(5, 500), r.randint(3, 500)
    t = r.randint(0, 3)
    if t == 0:
        return f"Розв'яжи рівняння: x + {b} = {x + b}", x
    if t == 1:
        return f"Розв'яжи рівняння: {b} + x = {x + b}", x
    if t == 2:
        return f"Розв'яжи рівняння: x - {b} = {x}", x + b
    return f"Розв'яжи рівняння: {x + b} - x = {b}", x


def g_eq_mul(r):
    x, b = r.randint(2, 60), r.randint(2, 12)
    t = r.randint(0, 2)
    if t == 0:
        return f"Розв'яжи рівняння: {b} × x = {x * b}", x
    if t == 1:
        return f"Розв'яжи рівняння: x : {b} = {x}", x * b
    return f"Розв'яжи рівняння: {x * b} : x = {b}", x


def g_fmixed(r):
    b = r.randint(2, 12)
    a = r.randint(b + 1, 12 * b)
    while a % b == 0:
        a = r.randint(b + 1, 12 * b)
    if r.random() < 0.5:
        return f"Виділи цілу частину неправильного дробу {a}/{b}.", a // b
    return f"Запиши неправильний дріб {a}/{b} мішаним числом. Яка в нього дробова частина?", Fraction(a % b, b)


def g_freduce(r):
    p, q = r.randint(1, 15), r.randint(2, 20)
    while p >= q or gcd(p, q) != 1:
        p, q = r.randint(1, 15), r.randint(2, 20)
    k = r.randint(2, 12)
    if r.random() < 0.5:
        return f"Скороти дріб {p * k}/{q * k} повністю. Який чисельник має скорочений дріб?", p
    return f"Скороти дріб {p * k}/{q * k} повністю. Який знаменник має скорочений дріб?", q


UNITS2 = ["мм", "см", "дм", "м", "км"]


def g_area(r):
    u = r.choice(UNITS2)
    a, b = r.randint(2, 25), r.randint(2, 25)
    t = r.randint(0, 2)
    if t == 0:
        return f"Площа квадрата дорівнює {a * a} {u}². Знайди довжину сторони.", a
    if t == 1:
        return f"Довжина прямокутника {a} {u}, ширина {b} {u}. Знайди його площу.", a * b
    return f"Площа прямокутника дорівнює {a * b} {u}², а його довжина {a} {u}. Знайди ширину.", b


def g_perim(r):
    u = r.choice(UNITS2)
    a, b = r.randint(2, 60), r.randint(2, 60)
    t = r.randint(0, 2)
    if t == 0:
        return f"Периметр квадрата дорівнює {4 * a} {u}. Знайди довжину сторони.", a
    if t == 1:
        return f"Довжина прямокутника {a} {u}, ширина {b} {u}. Знайди його периметр.", 2 * (a + b)
    return f"Периметр прямокутника {2 * (a + b)} {u}, а довжина {a} {u}. Знайди ширину.", b


def g_vol(r):
    u = r.choice(["см", "дм", "м"])
    a, b, c = r.randint(2, 15), r.randint(2, 15), r.randint(2, 15)
    if r.random() < 0.5:
        return (f"Об'єм прямокутного паралелепіпеда дорівнює {a * b * c} {u}³, площа його основи {a * b} {u}². "
                f"Знайди висоту.", c)
    return (f"Ящик має форму прямокутного паралелепіпеда з довжиною {a} {u}, шириною {b} {u} і висотою {c} {u}. "
            f"Знайди його об'єм.", a * b * c)


def g_motion(r):
    who = r.choice(["Катер", "Велосипедист", "Поїзд", "Автомобіль", "Турист"])
    v, t = r.randint(4, 90), r.randint(2, 9)
    k = r.randint(0, 3)
    if k == 0:
        return f"{who} рухається зі сталою швидкістю {v} км/год. Яку відстань подолано за {t} год? Відповідь дай у км.", v * t
    if k == 1:
        return f"{who} рухається зі сталою швидкістю {v} км/год. Весь шлях становить {v * t} км. Скільки годин триває рух?", t
    if k == 2:
        return f"{who} рухається рівномірно й долає {v * t} км за {t} год. Знайди швидкість руху в км/год.", v
    v2 = r.randint(4, 90)
    return (f"Назустріч одне одному одночасно виїхали два автомобілі. Швидкість першого {v} км/год, швидкість "
            f"другого {v2} км/год. Вони зустрілися через {t} год. Яка була початкова відстань між ними, у км?",
            (v + v2) * t)


def g_add(r):
    d = r.choice([3, 3, 4, 5])
    a, b = r.randint(10 ** (d - 1), 10 ** d - 1), r.randint(10 ** (d - 1), 10 ** d - 1)
    return f"Обчисли: {a} + {b}", a + b


def g_sub(r):
    d = r.choice([3, 3, 4, 5])
    a, b = sorted([r.randint(10 ** (d - 1), 10 ** d - 1) for _ in range(2)], reverse=True)
    return f"Обчисли: {a} - {b}", a - b


def g_mul(r):
    a = r.randint(12, 999)
    b = r.randint(2, 9) if r.random() < 0.5 else r.randint(11, 99)
    return f"Обчисли: {a} × {b}", a * b


def g_div(r):
    b = r.randint(2, 9)
    q = r.randint(100, 9999)
    return f"Обчисли: {q * b} : {b}", q


def g_divrem(r):
    b = r.randint(3, 15)
    a = r.randint(b + 1, 400)
    if r.random() < 0.5:
        return f"Знайди остачу від ділення {a} на {b}.", a % b
    return f"Знайди неповну частку від ділення {a} на {b}.", a // b


def g_divtest(r):
    k = r.choice([2, 3, 5, 9, 10])
    xs = [r.randint(100, 999) for _ in range(8)]
    return f"Скільки з чисел {', '.join(map(str, xs))} діляться на {k}?", sum(x % k == 0 for x in xs)


def g_gcd(r):
    g = r.randint(2, 20)
    a, b = r.randint(1, 10), r.randint(1, 10)
    while a == b:
        b = r.randint(1, 10)
    return f"Знайди найбільший спільний дільник чисел {a * g} і {b * g}.", gcd(a * g, b * g)


def g_lcm(r):
    a, b = r.randint(2, 70), r.randint(2, 70)
    return f"Знайди найменше спільне кратне чисел {a} і {b}.", a * b // gcd(a, b)


def g_order(r):
    a, b, c = r.randint(10, 200), r.randint(2, 20), r.randint(2, 12)
    if r.random() < 0.5 or a < b * c:
        return f"Обчисли: {a} + {b} × {c}", a + b * c
    return f"Обчисли: {a} - {b} × {c}", a - b * c


def g_power(r):
    b = r.randint(2, 12)
    e = 3 if b <= 9 and r.random() < 0.4 else 2
    sup = {2: "²", 3: "³"}[e]
    c = r.randint(1, 40)
    t = r.randint(0, 2)
    if t == 0:
        return f"Обчисли: {b}{sup}", b ** e
    if t == 1:
        return f"Обчисли: {b}{sup} + {c}", b ** e + c
    return (f"Обчисли: {b}{sup} - {c}", b ** e - c) if b ** e > c else (f"Обчисли: {b}{sup} + {c}", b ** e + c)


def g_round(r):
    place, name = r.choice([(10, "десятків"), (100, "сотень"), (1000, "тисяч")])
    x = r.randint(place, 999999)
    return f"Округли число {x} до {name}.", (x + place // 2) // place * place


def g_pct(r):
    p = r.choice([10, 20, 25, 30, 40, 50, 60, 75, 80])
    n = r.randint(2, 100) * (100 // gcd(100, p))
    part = n * p // 100
    t = r.randint(0, 1)
    if t == 0:
        return f"Знайди число, якщо його {p}% становлять {part}.", n
    return f"Знайди {p}% від числа {n}.", part


LEN = {"мм": 1, "см": 10, "дм": 100, "м": 1000, "км": 1000000}
LEN_TO = {"мм": "міліметри", "см": "сантиметри", "дм": "дециметри", "м": "метри", "км": "кілометри"}
MASS = {"г": 1, "кг": 1000, "ц": 100000, "т": 1000000}
MASS_TO = {"г": "грами", "кг": "кілограми", "ц": "центнери", "т": "тонни"}
TIME = {"с": 1, "хв": 60, "год": 3600, "діб": 86400}
TIME_TO = {"с": "секунди", "хв": "хвилини", "год": "години", "діб": "доби"}


def _conv(r, table, names):
    u1, u2 = r.sample(list(table), 2)
    big, small = (u1, u2) if table[u1] > table[u2] else (u2, u1)
    ratio = table[big] // table[small]
    if ratio > 100000:
        return _conv(r, table, names)
    x = r.randint(2, 99)
    if r.random() < 0.5:
        return f"Переведи {x} {big} у {names[small]}.", x * ratio
    return f"Переведи {x * ratio} {small} у {names[big]}.", x


def g_len(r):
    return _conv(r, LEN, LEN_TO)


def g_mass(r):
    if r.random() < 0.3:
        a, b = r.randint(2, 40), r.randint(1, 99)
        return f"Запиши в кілограмах: {a} ц {b} кг.", a * 100 + b
    return _conv(r, MASS, MASS_TO)


def g_time(r):
    if r.random() < 0.4:
        a, b = r.randint(1, 23), r.randint(1, 59)
        return f"Запиши в хвилинах: {a} год {b} хв.", a * 60 + b
    return _conv(r, TIME, TIME_TO)


def g_word1(r):
    t = r.randint(0, 2)
    a, b = r.randint(3, 60), r.randint(2, 12)
    if t == 0:
        return f"Одна коробка містить {a} олівців. Купили {b} коробок. Скільки олівців купили?", a * b
    if t == 1:
        x, y = sorted([r.randint(50, 900) for _ in range(2)], reverse=True)
        return f"У бібліотеці було {x} книжок. Видали читачам {y} книжок. Скільки книжок залишилося?", x - y
    return f"{a * b} цукерок порівну розклали в {b} коробок. Скільки цукерок у кожній коробці?", a


def g_word2(r):
    t = r.randint(0, 1)
    if t == 0:
        x = r.randint(300, 999)
        a, b = r.randint(20, x // 2), r.randint(10, x // 3)
        return (f"У баку було {x} л води. Уранці використали {a} л, а ввечері ще {b} л. Скільки літрів води лишилося?",
                x - a - b)
    n, p1, p2 = r.randint(2, 20), r.randint(5, 60), r.randint(2, 20)
    return (f"Купили {n} зошитів по {p1} грн кожен і {n} ручок по {p2} грн кожна. Скільки гривень заплатили за всю "
            f"покупку?", n * (p1 + p2))


GENERATORS = {
    "AVG": g_avg, "D-ADD": g_dadd, "D-SUB": g_dsub, "D-MUL10": g_dmul10, "EQ-ADD-SUB": g_eq_addsub,
    "EQ-MUL": g_eq_mul, "F-MIXED": g_fmixed, "F-REDUCE": g_freduce, "G-AREA": g_area, "G-PERIM": g_perim,
    "G-VOL": g_vol, "MOTION": g_motion, "N-ADD-MULTI": g_add, "N-SUB-MULTI": g_sub, "N-MUL-MULTI": g_mul,
    "N-DIV-MULTI": g_div, "N-DIVREM": g_divrem, "N-DIVTEST": g_divtest, "N-GCD": g_gcd, "N-LCM": g_lcm,
    "N-ORDER": g_order, "N-POWER": g_power, "N-ROUND": g_round, "P-PCT": g_pct, "U-LEN": g_len,
    "U-MASS": g_mass, "U-TIME": g_time, "WORD-1": g_word1, "WORD-2": g_word2,
}


def generate(n_per_skill, seed=0, exclude=()):
    import pandas as pd
    r = random.Random(seed)
    rows, seen = [], set(exclude)
    for skill, g in GENERATORS.items():
        k = 0
        while k < n_per_skill:
            s, v = g(r)
            if s in seen:
                continue
            seen.add(s)
            rows.append({"id": f"syn{len(rows):05d}", "skill": skill, "statement": s, "answer": fmt_value(v, s),
                         "steps": ""})
            k += 1
    return pd.DataFrame(rows)


if __name__ == "__main__":
    from common import load_data
    tr, te = load_data()
    df = generate(int(sys.argv[1]), int(sys.argv[3]) if len(sys.argv) > 3 else 0,
                  exclude=set(tr["statement"]) | set(te["statement"]))
    df.to_csv(sys.argv[2], index=False)
    print(len(df), "rows ->", sys.argv[2])
    print(df.groupby("skill").head(1).to_string())
