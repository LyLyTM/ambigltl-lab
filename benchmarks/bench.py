"""Eight exact tables for ambigltl-lab.  Run: python3 -m benchmarks.bench"""
from fractions import Fraction as F

from ambigltl.core import (
    READING_SETS, class_census, clear_weights, cover_probability,
    expected_distinct, flag_precision, flag_probability, intended_hit,
    majority_error, optimal_questions, random_questions,
    recognition_probability, separation, verdict_shares,
)

SKEW = [F(4, 5), F(1, 10), F(1, 10)]       # ambiguous, silent dominant reading
UNIFORM3 = [F(1, 3)] * 3                    # ambiguous, readings sampled evenly
HARD = clear_weights(F(3, 5))               # clear but hard to translate
EASY = clear_weights(F(9, 10))              # clear and easy


def pct(x):
    return f"{float(x) * 100:6.2f}%"


def table1():
    print("== 1. Formula census: syntactic variety vs semantic classes (L=4) ==")
    for size in range(1, 6):
        n, classes, largest, share = class_census(size, 4)
        print(f"  size<={size}: {n:5d} formulas, {classes:4d} classes, "
              f"largest class {largest}, equivalent-pair share {pct(share)}")


def table2():
    print("== 2. Discriminating runs: how rare is a run the readings split on? ==")
    for name, fs in READING_SETS.items():
        row = "  ".join(
            f"L={L}:{pct(verdict_shares(fs, L)[0])}" for L in (3, 4, 5))
        print(f"  {name:28s} {row}")
    d = verdict_shares(READING_SETS["until vs weak-until"], 4)[0]
    print("  recognition by random runs (until, L=4):",
          "  ".join(f"m={m}:{pct(recognition_probability(d, m))}"
                    for m in (1, 10, 100, 256, 1000)))


def table3():
    print("== 3. Self-consistency flag rate: ambiguity is not difficulty ==")
    for name, w in [("clear-easy p=9/10", EASY), ("clear-hard p=3/5", HARD),
                    ("clear p=4/5", clear_weights(F(4, 5))),
                    ("ambiguous uniform k=3", UNIFORM3),
                    ("ambiguous skewed 4/5,1/10,1/10", SKEW),
                    ("ambiguous skewed 9/10,1/20,1/20",
                     [F(9, 10), F(1, 20), F(1, 20)])]:
        print(f"  {name:34s}",
              "  ".join(f"n={n}:{pct(flag_probability(w, n))}"
                        for n in (2, 3, 5, 10)))


def table4():
    print("== 4. Error spread and dominant mass: what the flag actually sees ==")
    for m in (1, 2, 4, 8, 32):
        w = clear_weights(F(3, 5), m)
        print(f"  clear-hard error split over m={m:2d} classes: "
              f"flag n=5 {pct(flag_probability(w, 5))}  "
              f"n=10 {pct(flag_probability(w, 10))}")
    print("  no-flag probability sum w_i^n (dominant mass sets the decay):")
    for name, w in [("clear-hard", HARD), ("ambiguous skewed", SKEW)]:
        print(f"    {name:18s}",
              "  ".join(f"n={n}:{pct(1 - flag_probability(w, n))}"
                        for n in (5, 10, 20, 40)))


def table5():
    print("== 5. Can any threshold separate clear-hard from ambiguous-skewed? ==")
    for n in (3, 5, 10, 20):
        tv, err = separation(HARD, SKEW, n)
        print(f"  n={n:2d}: total variation {pct(tv)}, "
              f"Bayes error (equal priors) {pct(err)}")
    fa, fc = flag_probability(SKEW, 5), flag_probability(HARD, 5)
    print("  P(ambiguous | flagged) at n=5 by prevalence:",
          "  ".join(f"pi={pi}:{pct(flag_precision(pi, fa, fc))}"
                    for pi in (F(1, 10), F(1, 4), F(1, 2), F(3, 4))))


def table6():
    print("== 6. Listing every reading by sampling (coupon problem) ==")
    for name, w in [("uniform k=3", UNIFORM3),
                    ("3/5,1/5,1/5", [F(3, 5), F(1, 5), F(1, 5)]),
                    ("skewed 4/5,1/10,1/10", SKEW),
                    ("skewed 9/10,1/20,1/20", [F(9, 10), F(1, 20), F(1, 20)])]:
        print(f"  {name:24s}",
              "  ".join(f"n={n}:{pct(cover_probability(w, n))}"
                        for n in (5, 10, 20, 40)),
              f" E[distinct|n=10]={float(expected_distinct(w, 10)):.3f}")


def table7():
    print("== 7. Clarification: targeted runs vs random runs vs formula asks ==")
    for name, fs in READING_SETS.items():
        w = [F(1, len(fs))] * len(fs)
        opt = optimal_questions(fs, w, 4)
        rnd = random_questions(fs, w, 4)
        fmt = lambda x: "impossible" if x is None else f"{float(x):.3f}"
        print(f"  {name:28s} optimal {fmt(opt):>10s}  random {fmt(rnd):>10s}")
    for e in (F(1, 10), F(1, 4), F(2, 5)):
        print(f"  formula-identity majority error e={e}:",
              "  ".join(f"r={r}:{pct(majority_error(e, r))}"
                        for r in (1, 3, 5, 9, 15)))


def table8():
    print("== 8. Hitting the intended reading: silent pick vs rewrite ==")
    for name, intended in [("intended ~ sampling weights", SKEW),
                           ("intended uniform", UNIFORM3)]:
        print(f"  {name:30s} sample {pct(intended_hit(SKEW, intended, 'sample'))}"
              f"  dominant {pct(intended_hit(SKEW, intended, 'dominant'))}"
              f"  list-all {pct(intended_hit(SKEW, intended, 'list'))}")
    print("  unambiguous rewrite, translate at p:",
          "  ".join(f"p={p}:{pct(p)}" for p in (F(3, 5), F(4, 5), F(9, 10))),
          " (ambiguity gone, difficulty remains)")


if __name__ == "__main__":
    for table in (table1, table2, table3, table4,
                  table5, table6, table7, table8):
        table()
        print()
