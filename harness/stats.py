"""Exact statistical summaries, Student-t 95% CI, and non-rounding formatting."""

from __future__ import annotations

from decimal import Decimal, ROUND_DOWN
from functools import lru_cache
import math
import statistics
from typing import Any, Sequence


def _betacf(a: float, b: float, x: float) -> float:
    """Evaluate continued fraction for regularized incomplete beta via modified Lentz."""
    max_iter = 500
    eps = 1e-15
    fpmin = 1e-300

    qab = a + b
    qap = a + 1.0
    qam = a - 1.0

    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d

    for m in range(1, max_iter + 1):
        m2 = 2 * m
        # Even step
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c

        # Odd step
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            return h

    raise RuntimeError(f"Incomplete beta continued fraction did not converge (a={a}, b={b}, x={x})")


def _betainc_with_complement(a: float, b: float, x: float, one_minus_x: float) -> float:
    """Regularized incomplete beta I_x(a, b) with explicit (1 - x) to prevent cancellation."""
    if x <= 0.0:
        return 0.0
    if one_minus_x <= 0.0:
        return 1.0

    log_beta = math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)
    front = math.exp(a * math.log(x) + b * math.log(one_minus_x) - log_beta)

    if x < (a + 1.0) / (a + b + 2.0):
        return front * _betacf(a, b, x) / a
    return 1.0 - front * _betacf(b, a, one_minus_x) / b


def _student_t_two_sided_tail(t: float, df: int) -> float:
    """Compute P(|T_df| >= t) for t >= 0 using exact regularized incomplete beta."""
    if t <= 0.0:
        return 1.0
    nu = float(df)
    denom = nu + t * t
    x = nu / denom
    one_minus_x = (t * t) / denom
    return _betainc_with_complement(0.5 * nu, 0.5, x, one_minus_x)


def _student_t_two_sided_tail_deriv(t: float, df: int) -> float:
    """Derivative d/dt P(|T_df| >= t) = -2 * pdf_t(t, df)."""
    nu = float(df)
    log_coeff = (
        math.log(2.0)
        + math.lgamma(0.5 * (nu + 1.0))
        - 0.5 * math.log(nu * math.pi)
        - math.lgamma(0.5 * nu)
    )
    log_pow = -0.5 * (nu + 1.0) * math.log1p((t * t) / nu)
    return -math.exp(log_coeff + log_pow)


@lru_cache(maxsize=512)
def student_t_crit_95(df: int) -> float:
    """Exact two-sided 95% Student's t critical value t_{df, 0.975} (<1e-12 accuracy)."""
    if not isinstance(df, int) or isinstance(df, bool) or df < 1:
        raise ValueError(f"df must be an integer >= 1, got {df!r}")

    # Closed-form exact values for df=1 (Cauchy) and df=2
    if df == 1:
        return 1.0 / math.tan(math.pi * 0.025)
    if df == 2:
        # 2 * (19/20)^2 / (1 - (19/20)^2) = 722 / 39
        return math.sqrt(722.0 / 39.0)

    target = 0.05
    # Normal z_0.975 = 1.959963984540054 is strict lower bound; t_{2, 0.975} ~ 4.3027 is strict upper
    lo = 1.959963984540054
    hi = 4.31
    # Cornish-Fisher / asymptotic initial guess for rapid Newton convergence
    z = 1.959963984540054
    nu = float(df)
    t = z + (z**3 + z) / (4.0 * nu) + (5.0 * z**5 + 16.0 * z**3 + 3.0 * z) / (96.0 * nu * nu)
    if not (lo < t < hi):
        t = 0.5 * (lo + hi)

    for _ in range(100):
        f_val = _student_t_two_sided_tail(t, df) - target
        if abs(f_val) < 1e-15:
            return t
        if f_val > 0.0:
            # Tail too large -> t too small
            lo = t
        else:
            hi = t

        deriv = _student_t_two_sided_tail_deriv(t, df)
        if deriv != 0.0:
            t_next = t - f_val / deriv
        else:
            t_next = 0.5 * (lo + hi)

        if not (lo < t_next < hi):
            t_next = 0.5 * (lo + hi)

        if abs(t_next - t) <= 1e-14 * max(1.0, abs(t_next)):
            return t_next
        t = t_next

    return t


def _validate_samples(samples: Sequence[float]) -> list[float]:
    cleaned: list[float] = []
    for idx, item in enumerate(samples):
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise ValueError(f"Sample at index {idx} is not a real number: {item!r}")
        val = float(item)
        if not math.isfinite(val):
            raise ValueError(f"Sample at index {idx} is not finite: {item!r}")
        cleaned.append(val)
    return cleaned


def summarize_series(
    samples: Sequence[float],
    *,
    pct_base: float | None = None,
) -> dict[str, Any]:
    """Compute median, mean, sample stddev (ddof=1), and exact Student-t 95% CI."""
    if pct_base is not None:
        if isinstance(pct_base, bool) or not isinstance(pct_base, (int, float)):
            raise ValueError(f"pct_base must be a finite real number or None, got {pct_base!r}")
        if not math.isfinite(float(pct_base)):
            raise ValueError(f"pct_base must be finite, got {pct_base!r}")

    vals = _validate_samples(samples)
    n = len(vals)

    if n == 0:
        return {
            "median": 0.0,
            "mean": 0.0,
            "stddev": 0.0,
            "ci_95_low": 0.0,
            "ci_95_high": 0.0,
            "pct_diff": 0.0,
            "ci_method": "student_t_95_mean",
            "n": 0,
            "t_crit_95": 0.0,
            "ci_95_half_width": 0.0,
            "note": "insufficient_samples",
        }

    if n == 1:
        x = vals[0]
        pct_diff = 0.0
        if pct_base is not None and float(pct_base) != 0.0:
            pct_diff = ((x - float(pct_base)) / float(pct_base)) * 100.0
        return {
            "median": x,
            "mean": x,
            "stddev": 0.0,
            "ci_95_low": x,
            "ci_95_high": x,
            "pct_diff": pct_diff,
            "ci_method": "student_t_95_mean",
            "n": 1,
            "t_crit_95": 0.0,
            "ci_95_half_width": 0.0,
        }

    median = float(statistics.median(vals))
    mean = math.fsum(vals) / n
    sq_devs = math.fsum((v - mean) ** 2 for v in vals)
    stddev = math.sqrt(max(0.0, sq_devs / (n - 1)))
    t_crit = student_t_crit_95(n - 1)
    half_width = t_crit * (stddev / math.sqrt(n))
    ci_low = mean - half_width
    ci_high = mean + half_width

    pct_diff = 0.0
    if pct_base is not None and float(pct_base) != 0.0:
        pct_diff = ((median - float(pct_base)) / float(pct_base)) * 100.0

    return {
        "median": median,
        "mean": mean,
        "stddev": stddev,
        "ci_95_low": ci_low,
        "ci_95_high": ci_high,
        "pct_diff": pct_diff,
        "ci_method": "student_t_95_mean",
        "n": n,
        "t_crit_95": t_crit,
        "ci_95_half_width": half_width,
    }


def compute_paired_stats(
    arm_a_ms: Sequence[float],
    arm_b_ms: Sequence[float],
) -> dict[str, dict[str, Any]]:
    """Compute Arm A, Arm B, and paired difference (B - A) statistics."""
    a_vals = _validate_samples(arm_a_ms)
    b_vals = _validate_samples(arm_b_ms)
    if len(a_vals) != len(b_vals):
        raise ValueError(
            f"arm_a_ms and arm_b_ms must have identical lengths, got {len(a_vals)} vs {len(b_vals)}"
        )

    arm_a = summarize_series(a_vals)
    arm_a_median = arm_a["median"]
    base = arm_a_median if (arm_a["n"] > 0 and arm_a_median != 0.0) else None
    arm_b = summarize_series(b_vals, pct_base=base)

    diffs = [b - a for a, b in zip(a_vals, b_vals)]
    paired_diff = summarize_series(diffs)

    if base is not None:
        scale = 100.0 / base
        paired_diff["pct_diff"] = paired_diff["mean"] * scale
        paired_diff["pct_diff_median"] = paired_diff["median"] * scale
        paired_diff["ci_95_pct_low"] = paired_diff["ci_95_low"] * scale
        paired_diff["ci_95_pct_high"] = paired_diff["ci_95_high"] * scale
        paired_diff["ci_95_half_width_pct"] = paired_diff["ci_95_half_width"] * abs(scale)
    else:
        paired_diff["pct_diff"] = 0.0
        paired_diff["pct_diff_median"] = 0.0
        paired_diff["ci_95_pct_low"] = 0.0
        paired_diff["ci_95_pct_high"] = 0.0
        paired_diff["ci_95_half_width_pct"] = 0.0

    return {
        "arm_a": arm_a,
        "arm_b": arm_b,
        "paired_diff": paired_diff,
    }


def fmt_trunc(value: float, decimals: int = 4) -> str:
    """Format a finite number by exact truncation toward zero (ROUND_DOWN), never rounding up."""
    if not isinstance(decimals, int) or isinstance(decimals, bool) or decimals < 0:
        raise ValueError(f"decimals must be an integer >= 0, got {decimals!r}")
    if isinstance(value, bool) or not isinstance(value, (int, float, Decimal)):
        raise ValueError(f"value must be a real number, got {value!r}")

    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"value must be finite, got {value!r}")

    dec = value if isinstance(value, Decimal) else Decimal(str(value))
    quant = Decimal("1") if decimals == 0 else Decimal(f"1e-{decimals}")
    truncated = dec.quantize(quant, rounding=ROUND_DOWN)
    if truncated == 0:
        truncated = Decimal("0").quantize(quant)
    return format(truncated, "f")
