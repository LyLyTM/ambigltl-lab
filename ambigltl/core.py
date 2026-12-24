"""Exact toy model of ambiguity vs difficulty in NL-to-LTL translation.

Inspired by the abstract of arXiv:2612.36541 (Ambiguity Is Not Difficulty).
Only the abstract was read; nothing here reproduces the authors' benchmark,
models, or numbers.  The lab defines its own small finite-trace LTL world
where every quantity is a fractions.Fraction computed exactly:

* formulas over propositions {a, b}, finite traces of length L (LTLf
  semantics, strong next), equivalence = identical verdict on every trace;
* a translator channel: a requirement has readings with sampling weights
  (one reading = clear, several = ambiguous; a clear-but-hard requirement
  is one correct class plus error mass), self-consistency flags when n
  sampled translations are not all equivalent;
* clarification by concrete runs: a run query asks the user to accept or
  reject one trace, splitting the candidate readings; optimal expected
  number of questions by DP over subsets, vs random runs, vs noisy
  formula-identity questions answered by majority vote.
"""
from collections import Counter, defaultdict
from fractions import Fraction as F
from functools import lru_cache
from itertools import product
from math import comb

A, B = ("a",), ("b",)


# ---------------------------------------------------------------- LTLf world
def traces(length):
    """All traces: tuples of ints 0..3, bit0 = a, bit1 = b."""
    return list(product(range(4), repeat=length))


def evaluate(formula, trace, i=0):
    op = formula[0]
    if op == "a":
        return bool(trace[i] & 1)
    if op == "b":
        return bool(trace[i] & 2)
    if op == "not":
        return not evaluate(formula[1], trace, i)
    if op == "and":
        return evaluate(formula[1], trace, i) and evaluate(formula[2], trace, i)
    if op == "or":
        return evaluate(formula[1], trace, i) or evaluate(formula[2], trace, i)
    if op == "X":  # strong next: false at the last position
        return i + 1 < len(trace) and evaluate(formula[1], trace, i + 1)
    if op == "F":
        return any(evaluate(formula[1], trace, j) for j in range(i, len(trace)))
    if op == "G":
        return all(evaluate(formula[1], trace, j) for j in range(i, len(trace)))
    if op == "U":
        return any(
            evaluate(formula[2], trace, j)
            and all(evaluate(formula[1], trace, k) for k in range(i, j))
            for j in range(i, len(trace))
        )
    if op == "W":  # weak until
        return evaluate(("U", formula[1], formula[2]), trace, i) or evaluate(
            ("G", formula[1]), trace, i
        )
    raise ValueError(op)


def signature(formula, length=4):
    """Bitmask of verdicts over all traces of the given length."""
    sig = 0
    for idx, tr in enumerate(traces(length)):
        if evaluate(formula, tr):
            sig |= 1 << idx
    return sig


@lru_cache(maxsize=None)
def _formulas_of_size(size):
    if size == 1:
        return (A, B)
    out = []
    for sub in _formulas_of_size(size - 1):
        for op in ("not", "X", "F", "G"):
            out.append((op, sub))
    for s1 in range(1, size - 1):
        s2 = size - 1 - s1
        if s2 < 1:
            continue
        for f in _formulas_of_size(s1):
            for g in _formulas_of_size(s2):
                for op in ("and", "or", "U"):
                    out.append((op, f, g))
    return tuple(out)


def formulas_up_to(size):
    return [f for s in range(1, size + 1) for f in _formulas_of_size(s)]


def class_census(size=5, length=4):
    """(n_formulas, n_equivalence_classes, largest_class, equivalent_pair_share)."""
    forms = formulas_up_to(size)
    counts = Counter(signature(f, length) for f in forms)
    equiv_pairs = sum(v * (v - 1) // 2 for v in counts.values())
    total_pairs = len(forms) * (len(forms) - 1) // 2
    return len(forms), len(counts), max(counts.values()), F(equiv_pairs, total_pairs)


def verdict_shares(formulas, length=4):
    """(discriminating, unanimous-accept, unanimous-reject) shares of traces."""
    trs = traces(length)
    disc = acc = rej = 0
    for tr in trs:
        vs = [evaluate(f, tr) for f in formulas]
        if all(vs):
            acc += 1
        elif not any(vs):
            rej += 1
        else:
            disc += 1
    n = len(trs)
    return F(disc, n), F(acc, n), F(rej, n)


def recognition_probability(discriminating_share, runs):
    """P(at least one of `runs` uniformly random runs discriminates)."""
    return 1 - (1 - discriminating_share) ** runs


# ------------------------------------------------------- translator channel
def flag_probability(weights, n):
    """P(n sampled translations are not all equivalent) = 1 - sum w_i^n."""
    return 1 - sum(w ** n for w in weights)


def clear_weights(p_correct, error_classes=1):
    """Clear requirement: correct class plus error mass split over classes."""
    return [p_correct] + [(1 - p_correct) / error_classes] * error_classes


def cover_probability(weights, n):
    """P(all readings appear at least once in n samples), inclusion-exclusion."""
    k = len(weights)
    total = F(0)
    for mask in range(1 << k):
        s = sum(weights[i] for i in range(k) if mask >> i & 1)
        total += ((-1) ** bin(mask).count("1")) * (1 - s) ** n
    return total


def expected_distinct(weights, n):
    return sum(1 - (1 - w) ** n for w in weights)


def max_count_distribution(weights, n):
    """Distribution of the largest class count among n samples."""
    dist = defaultdict(F)

    def rec(i, remaining, counts):
        if i == len(weights) - 1:
            counts = counts + [remaining]
            prob, left = F(1), n
            for c, w in zip(counts, weights):
                prob *= comb(left, c) * w ** c
                left -= c
            dist[max(counts)] += prob
            return
        for c in range(remaining + 1):
            rec(i + 1, remaining - c, counts + [c])

    rec(0, n, [])
    return dict(dist)


def separation(weights1, weights2, n):
    """(total variation, Bayes error at equal priors) of the max-count statistic."""
    d1 = max_count_distribution(weights1, n)
    d2 = max_count_distribution(weights2, n)
    keys = set(d1) | set(d2)
    tv = sum(abs(d1.get(k, F(0)) - d2.get(k, F(0))) for k in keys) / 2
    err = sum(min(d1.get(k, F(0)), d2.get(k, F(0))) for k in keys) / 2
    return tv, err


def flag_precision(prevalence, flag_ambiguous, flag_clear):
    """P(requirement is ambiguous | self-consistency flagged it)."""
    num = prevalence * flag_ambiguous
    return num / (num + (1 - prevalence) * flag_clear)


def intended_hit(weights, intended, strategy):
    """P(final formula = intended reading).

    intended: distribution over readings the author meant.
    strategy: 'sample' (one sampled translation), 'dominant' (always the
    most-weighted reading), 'list' (present all readings, user picks: 1).
    """
    if strategy == "sample":
        return sum(w * q for w, q in zip(weights, intended))
    if strategy == "dominant":
        return intended[max(range(len(weights)), key=lambda i: weights[i])]
    if strategy == "list":
        return F(1)
    raise ValueError(strategy)


# ------------------------------------------------------------- clarification
def _splits(formulas, length):
    verdicts = [[evaluate(f, tr) for tr in traces(length)] for f in formulas]
    k = len(formulas)
    splits = set()
    for t in range(4 ** length):
        acc = frozenset(i for i in range(k) if verdicts[i][t])
        if acc and len(acc) < k:
            splits.add(acc)
    return verdicts, splits


def optimal_questions(formulas, weights, length=4):
    """Min expected run-queries to identify the intended reading (DP).

    Returns None when two readings agree on every trace of this length:
    no run query can ever separate them.
    """
    _, splits = _splits(formulas, length)
    k = len(formulas)

    @lru_cache(maxsize=None)
    def expected(sub):
        if len(sub) <= 1:
            return F(0)
        total = sum(weights[i] for i in sub)
        best = None
        for acc in splits:
            yes, no = sub & acc, sub - acc
            if not yes or not no:
                continue
            ey, en = expected(yes), expected(no)
            if ey is None or en is None:
                continue
            val = 1 + (
                sum(weights[i] for i in yes) * ey
                + sum(weights[i] for i in no) * en
            ) / total
            if best is None or val < best:
                best = val
        return best

    return expected(frozenset(range(k)))


def random_questions(formulas, weights, length=4):
    """Expected run-queries when each query is a uniformly random trace
    (non-discriminating traces are wasted questions).  None if impossible."""
    verdicts, _ = _splits(formulas, length)
    k, total_traces = len(formulas), 4 ** length

    @lru_cache(maxsize=None)
    def expected(sub):
        if len(sub) <= 1:
            return F(0)
        total = sum(weights[i] for i in sub)
        self_p, acc = F(0), F(0)
        for t in range(total_traces):
            yes = frozenset(i for i in sub if verdicts[i][t])
            no = sub - yes
            if not yes or not no:
                self_p += F(1, total_traces)
                continue
            ey, en = expected(yes), expected(no)
            if ey is None or en is None:
                return None
            acc += (
                sum(weights[i] for i in yes) * ey
                + sum(weights[i] for i in no) * en
            ) / (total_traces * total)
        if self_p == 1:
            return None
        return (1 + acc) / (1 - self_p)

    return expected(frozenset(range(k)))


def majority_error(error_rate, repetitions):
    """P(majority of `repetitions` noisy yes/no answers is wrong)."""
    return sum(
        F(comb(repetitions, j)) * error_rate ** j * (1 - error_rate) ** (repetitions - j)
        for j in range(repetitions // 2 + 1, repetitions + 1)
    )


# Named reading sets used by the benchmark and tests.
READING_SETS = {
    "until vs weak-until": [("U", A, B), ("W", A, B)],
    "until vs until+eventually": [("U", A, B), ("and", ("U", A, B), ("F", B))],
    "eventually-both order": [
        ("and", ("F", A), ("F", B)),
        ("F", ("and", A, ("F", B))),
        ("F", ("and", B, ("F", A))),
    ],
    "next scope": [
        ("X", ("and", A, B)),
        ("and", ("X", A), B),
        ("and", A, ("X", B)),
    ],
    "always-eventually scope": [("G", ("F", A)), ("F", ("G", A)), ("G", A)],
}
