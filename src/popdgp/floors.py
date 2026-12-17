"""Sampling-noise floors: a survey's own complementary split, scored as a candidate.

Every axis of the scorecard needs an anchor. A candidate's energy distance to a
holdout is not zero even when the candidate *is* an independent sample from the
same population -- two finite weighted samples differ by sampling noise alone.
The floor measures that noise directly: split a survey into two complementary
parts (80/20 by default), treat the first as the candidate population and the
second as the holdout, and score it through the survey's own view.

The floor is not a bound. It is one noisy reading of how a fresh sample of the
same population, drawn like the survey and of the first part's size, would
score, and an independent sample can score better. Read a candidate against
the floor's spread across seeds, not against one value. How much sampling
noise a candidate carries depends on its rows, its weights and the metric, so
the floor's spread is a guide to it, not a match. On the energy and PRDC
blocks, a first part above ``max_points`` is resampled with replacement and
keeps fewer distinct rows, so a candidate at or just under the cap can beat
the floor with fewer rows.

This is the ``scf_sample_reference`` pattern from the paper's harness, made
generator-agnostic: it is a property of the surveys and their views, computed
without reference to any candidate under test. :func:`split_frame` is the
single-split primitive (a pure function of its seed, so a floor is reproducible
and paired across runs); :func:`sample_reference_scorecard` applies it to a set
of views and scores each survey's train part against its own test part.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from popdgp.views import SurveyView, harness_scorecard

__all__ = ["Split", "split_frame", "sample_reference_scorecard"]


@dataclass(frozen=True)
class Split:
    """One complementary split of a survey table.

    Attributes:
        seed: The seed that produced this split.
        train: The rows scored *as the candidate* (the reference population).
        test: The complementary rows scored *as the holdout*.
    """

    seed: int
    train: pd.DataFrame
    test: pd.DataFrame


def split_frame(
    frame: pd.DataFrame, *, holdout_frac: float = 0.2, seed: int = 0
) -> Split:
    """Split ``frame`` into two complementary parts, deterministically.

    Args:
        frame: The full survey table.
        holdout_frac: Fraction of rows placed in the holdout (test) part.
        seed: Seed for the permutation.

    Returns:
        A :class:`Split`; ``train`` and ``test`` partition ``frame`` and each is
        row-index-reset. A pure function of ``(frame, holdout_frac, seed)``.

    Raises:
        ValueError: If ``holdout_frac`` is not strictly inside ``(0, 1)``.
    """
    if not 0.0 < holdout_frac < 1.0:
        raise ValueError(f"holdout_frac must be in (0, 1), got {holdout_frac}.")
    rng = np.random.default_rng(seed)
    n = len(frame)
    order = rng.permutation(n)
    n_holdout = int(round(n * holdout_frac))
    test_idx = np.sort(order[:n_holdout])
    train_idx = np.sort(order[n_holdout:])
    return Split(
        seed=seed,
        train=frame.iloc[train_idx].reset_index(drop=True),
        test=frame.iloc[test_idx].reset_index(drop=True),
    )


def sample_reference_scorecard(
    surveys: Mapping[str, pd.DataFrame],
    views: Iterable[SurveyView],
    *,
    holdout_frac: float = 0.2,
    k: int = 5,
    max_points: int = 2048,
    seed: int = 0,
) -> list[dict[str, Any]]:
    """Score each survey's own train part against its test part (the floor).

    For each view, its survey table is split into complementary parts by
    :func:`split_frame`; the train part becomes the candidate and the test part
    the holdout, and the pair is scored through that view alone. The result is
    the sampling-noise floor for every axis: one reading of the score that a
    perfect generator (an independent draw from the same population, of the
    train part's size) still incurs. Another seed gives another reading.

    Args:
        surveys: View name -> the full survey table for that view (carrying the
            view's columns and its ``weight_column``). Each is split into a
            candidate part and a holdout part.
        views: The survey views to compute floors for.
        holdout_frac: Fraction of each survey placed in the holdout part.
        k: PRDC neighbour rank.
        max_points: Pairwise-metric size cap.
        seed: Seed for the split and for resampling/C2ST folds; the split is
            threaded with the same seed so the floor is reproducible.

    Returns:
        Long-format rows ``{"view", "metric", "value"}``, one per view and
        metric -- the same schema :func:`popdgp.views.harness_scorecard`
        returns, so floor rows and candidate rows concatenate directly.

    Raises:
        KeyError: If a view has no survey table in ``surveys``.
        ValueError: If a projection fails (missing/non-numeric columns).
    """
    rows: list[dict[str, Any]] = []
    for view in views:
        if view.name not in surveys:
            raise KeyError(
                f"No survey table for view {view.name!r}; have {sorted(surveys)}."
            )
        split = split_frame(surveys[view.name], holdout_frac=holdout_frac, seed=seed)
        rows.extend(
            harness_scorecard(
                split.train,
                view.weight_column,
                [view],
                {view.name: split.test},
                k=k,
                max_points=max_points,
                seed=seed,
            )
        )
    return rows
