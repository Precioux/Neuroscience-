"""Statistics helpers mirroring the MATLAB Statistics Toolbox calls used in
the original scripts (``corrcoef``, ``kruskalwallis`` + ``multcompare``,
``signrank``, ``fit(x, y, 'poly1')``).
"""

from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import kruskal, pearsonr, wilcoxon


def corrcoef_with_pvalues(data: np.ndarray):
    """Equivalent of MATLAB's ``[R, P] = corrcoef(data)`` for a 2D array
    (rows = observations, columns = variables). Rows containing NaN should
    be removed by the caller first (as the MATLAB scripts do with
    ``rmmissing``).
    """
    data = np.asarray(data, dtype=float)
    n_vars = data.shape[1]
    r = np.eye(n_vars)
    p = np.zeros((n_vars, n_vars))
    for i in range(n_vars):
        for j in range(i + 1, n_vars):
            r_ij, p_ij = pearsonr(data[:, i], data[:, j])
            r[i, j] = r[j, i] = r_ij
            p[i, j] = p[j, i] = p_ij
    return r, p


def linear_fit(x: np.ndarray, y: np.ndarray):
    """Equivalent of MATLAB's ``fit(x, y, 'poly1')``: a simple least-squares line.

    Returns (slope, intercept, predict) where ``predict(x_new)`` evaluates
    the fitted line.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    slope, intercept = np.polyfit(x, y, 1)

    def predict(x_new):
        return slope * np.asarray(x_new, dtype=float) + intercept

    return slope, intercept, predict


def signed_rank_test(x: np.ndarray):
    """Wilcoxon signed-rank test against 0, equivalent to MATLAB's ``signrank(x)``.

    NaNs are dropped first (matching how the MATLAB scripts report N after
    excluding NaNs). Returns the two-sided p-value.
    """
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    if x.size == 0 or np.all(x == 0):
        return np.nan
    _, p = wilcoxon(x)
    return p


def kruskal_wallis_posthoc(values_by_group: dict[str, np.ndarray]):
    """Kruskal-Wallis test + Dunn's post-hoc pairwise comparisons.

    This is the Python analogue of MATLAB's
    ``[p, tbl, stats] = kruskalwallis(...); multcompare(stats)``: both
    approaches rank-transform the pooled data and perform multiple pairwise
    comparisons, but the exact test statistic and p-value adjustment differ
    (Dunn's test with Holm correction here vs. MATLAB's Tukey-Kramer
    critical-range method) -- treat the pairwise p-values as approximately,
    not numerically, equivalent to the MATLAB output.

    Returns (kw_pvalue, pairwise_pvalues) where ``pairwise_pvalues`` is a
    dict keyed by ``(group_a, group_b)`` tuples.
    """
    import scikit_posthocs as sp

    labels = list(values_by_group.keys())
    samples = []
    for lab in labels:
        arr = np.asarray(values_by_group[lab], dtype=float)
        samples.append(arr[~np.isnan(arr)])

    kw_stat, kw_p = kruskal(*samples)

    flat_vals = np.concatenate(samples)
    flat_groups = np.concatenate([[lab] * len(s) for lab, s in zip(labels, samples)])
    long_df = pd.DataFrame({"value": flat_vals, "group": flat_groups})
    posthoc = sp.posthoc_dunn(long_df, val_col="value", group_col="group", p_adjust="holm")

    pairwise = {}
    for a, b in combinations(labels, 2):
        pairwise[(a, b)] = posthoc.loc[a, b]

    return kw_p, pairwise


def print_pairwise(title: str, pairwise: dict, label_order: list[str]):
    """Console report matching the MATLAB scripts' ``disp`` output style."""
    print(title)
    for a, b in combinations(label_order, 2):
        p = pairwise.get((a, b), pairwise.get((b, a)))
        print(f"P value {a} vs {b} = {p}")
