import argparse
import csv
from math import erfc, sqrt
from statistics import NormalDist

import numpy as np


VERSIONS = ("gate_30", "gate_40")
Z95 = NormalDist().inv_cdf(0.975)
RESAMPLES = 10_000


def load(path):
    groups = {version: [] for version in VERSIONS}
    seen = set()
    with open(path, encoding="utf-8-sig", newline="") as file:
        rows = csv.DictReader(file)
        expected = {"userid", "version", "sum_gamerounds", "retention_1", "retention_7"}
        if set(rows.fieldnames or []) != expected:
            raise ValueError(f"Expected CSV columns {sorted(expected)}")
        for row in rows:
            user = int(row["userid"])
            rounds = int(row["sum_gamerounds"])
            flags = row["retention_1"], row["retention_7"]
            if user in seen or rounds < 0 or row["version"] not in groups:
                raise ValueError(f"Invalid or duplicate player on line {rows.line_num}")
            if any(flag not in ("True", "False") for flag in flags):
                raise ValueError(f"Invalid retention flag on line {rows.line_num}")
            seen.add(user)
            groups[row["version"]].append((rounds, flags[0] == "True", flags[1] == "True"))
    if not all(groups.values()):
        raise ValueError("Both experiment groups must be present")
    return tuple(np.asarray(groups[version]) for version in VERSIONS)


def retention(control, variant, rng):
    n, m = len(control), len(variant)
    a, b = control.mean(), variant.mean()
    delta = b - a
    pooled = (control.sum() + variant.sum()) / (n + m)
    se_null = sqrt(pooled * (1 - pooled) * (1 / n + 1 / m))
    p = erfc(abs(delta) / (sqrt(2) * se_null)) if se_null else 1.0
    width = Z95 * sqrt(a * (1 - a) / n + b * (1 - b) / m)
    # For binary data the count in each ordinary bootstrap sample is binomial.
    bootstrap = rng.binomial(m, b, RESAMPLES) / m - rng.binomial(n, a, RESAMPLES) / n
    lo, hi = np.quantile(bootstrap, [0.025, 0.975])
    return (
        f"{control.sum()}/{n} ({a:.4%}) vs {variant.sum()}/{m} ({b:.4%}); "
        f"delta={delta * 100:+.4f} pp; p={p:.6g}; "
        f"95% CI [{(delta - width) * 100:.4f}, {(delta + width) * 100:.4f}]; "
        f"bootstrap [{lo * 100:.4f}, {hi * 100:.4f}] pp"
    )


def mann_whitney(control, variant):
    n, m = len(control), len(variant)
    values, ties = np.unique(np.concatenate((control, variant)), return_counts=True)
    average_ranks = np.cumsum(ties) - (ties - 1) / 2
    u = average_ranks[np.searchsorted(values, variant)].sum() - m * (m + 1) / 2
    total = n + m
    variance = n * m / 12 * (total + 1 - np.sum(ties**3 - ties) / (total * (total - 1)))
    distance = max(abs(u - n * m / 2) - 0.5, 0)
    return u, erfc(distance / sqrt(2 * variance)) if variance else 1.0


def bootstrap_rounds(group, rng):
    values, counts = np.unique(group, return_counts=True)
    samples = rng.multinomial(len(group), counts / len(group), size=RESAMPLES)
    means = samples @ values / len(group)
    cumulative = samples.cumsum(axis=1)
    lower = (cumulative > ((len(group) - 1) // 2)).argmax(axis=1)
    upper = (cumulative > (len(group) // 2)).argmax(axis=1)
    return means, (values[lower] + values[upper]) / 2


def report_rounds(label, control, variant, rng):
    u, p = mann_whitney(control, variant)
    control_boot = bootstrap_rounds(control, rng)
    variant_boot = bootstrap_rounds(variant, rng)
    print(f"{label}: U={u:.1f}, p={p:.6g}")
    for metric, a, b, boot_a, boot_b in zip(
        ("mean", "median"), (control.mean(), np.median(control)),
        (variant.mean(), np.median(variant)), control_boot, variant_boot,
    ):
        lo, hi = np.quantile(boot_b - boot_a, [0.025, 0.975])
        print(f"  {metric}: {a:.4f} vs {b:.4f}; delta={b-a:+.4f}; bootstrap 95% CI [{lo:.4f}, {hi:.4f}]")


def main():
    parser = argparse.ArgumentParser(description="Reproduce the Cookie Cats A/B analysis")
    parser.add_argument("csv", help="Path to cookie_cats.csv")
    control, variant = load(parser.parse_args().csv)
    rng = np.random.default_rng(42)
    n, m = len(control), len(variant)
    chi2 = (n - m) ** 2 / (n + m)
    print(f"SRM (50/50): n={n:,} vs {m:,}; chi2={chi2:.4f}; p={erfc(sqrt(chi2 / 2)):.6g}")

    for label, a, b in (
        ("All assigned players", control, variant),
        ("Positive rounds only (sensitivity)", control[control[:, 0] > 0], variant[variant[:, 0] > 0]),
    ):
        print(label)
        for column, day in ((2, 7), (1, 1)):
            print(f"  D{day}: {retention(a[:, column], b[:, column], rng)}")

    a, b = control[:, 0], variant[:, 0]
    pooled = np.concatenate((a, b))
    cutoff = np.quantile(pooled, 0.999)
    zero = np.concatenate((control[control[:, 0] == 0], variant[variant[:, 0] == 0]))
    print(f"Zero rounds: {len(zero)}; retained D1={zero[:, 1].sum()}, D7={zero[:, 2].sum()}")
    print(f"Round counts: p99={np.quantile(pooled, 0.99):.2f}; p99.9={cutoff:.2f}; top two={np.sort(pooled)[-2:]}")
    report_rounds("Primary rounds comparison (excluding 49854)", a[a != 49854], b[b != 49854], rng)
    report_rounds("All round counts", a, b, rng)
    report_rounds(f"Round counts capped at pooled p99.9 ({cutoff:.2f})", np.minimum(a, cutoff), np.minimum(b, cutoff), rng)


if __name__ == "__main__":
    main()
