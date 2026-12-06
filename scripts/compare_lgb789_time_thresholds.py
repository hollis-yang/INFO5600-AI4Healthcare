"""Compare fixed and time-dependent alert thresholds on frozen LightGBM scores."""

from itertools import combinations_with_replacement
import json

import numpy as np
import pandas as pd

from replay_lgb789_alert_budget import OUTPUT, load_split, read_json, results_for_threshold, sha256


EARLY_END = 12
BUDGETS = (1.0, 1.5, 2.0)


def validation_counts(rows, scores, pairs, suppression):
    """Replay all candidates together, carrying cooldown across hour 12."""
    patient_codes, patients = pd.factorize(rows.patient_id, sort=False)
    hours = rows.hour.to_numpy()
    positive = rows.label.to_numpy(dtype=bool)
    cutoffs = np.asarray(pairs)
    next_hour = np.zeros((len(patients), len(pairs)), dtype=np.int16)
    counts = np.zeros((3, len(pairs)), dtype=np.int64)
    for hour in range(int(hours.min()), int(hours.max()) + 1):
        idx = np.flatnonzero(hours == hour)
        patients_at_hour = patient_codes[idx]
        early = hour <= EARLY_END
        active = (scores[idx, None] >= cutoffs[:, 0 if early else 1]) & (hour >= next_hour[patients_at_hour])
        found = active[positive[idx]].sum(axis=0)
        counts[0] += found
        counts[1] += found if early else 0
        counts[2] += active[~positive[idx]].sum(axis=0)
        patient_idx, policy_idx = np.nonzero(active)
        next_hour[patients_at_hour[patient_idx], policy_idx] = hour + suppression
    return counts.T


def validate_choices(val, existing, grid, suppression):
    rows, scores = val[1], val[3]
    # A common, reduced grid from the prior validation search. Include the
    # fixed comparators explicitly and avoid a separate fit to sparse late stays.
    candidates = grid.loc[grid.false_alerts_per_100_patient_hours.between(.25, 5), "threshold"]
    comparator = {o["validation_budget"]: o["threshold"] for o in existing["options"]}
    candidates = sorted(set(candidates.tolist() + [comparator[b] for b in BUDGETS]))
    pairs = list(combinations_with_replacement(candidates, 2))
    counts = validation_counts(rows, scores, pairs, suppression)
    table = pd.DataFrame(pairs, columns=["early_threshold", "later_threshold"])
    table[["validation_hits", "validation_early_hits", "validation_false_alerts"]] = counts
    table["validation_false_alerts_per_100_hours"] = 100 * table.validation_false_alerts / len(rows)
    table.to_csv(OUTPUT / "time_threshold_validation_grid.csv", index=False)

    options = []
    for budget in BUDGETS:
        cutoff = comparator[budget]
        single = table.loc[table.early_threshold.eq(cutoff) & table.later_threshold.eq(cutoff)].iloc[0]
        assert single.validation_false_alerts_per_100_hours <= budget
        feasible = table.loc[
            table.validation_false_alerts.le(single.validation_false_alerts)
            & table.validation_hits.ge(single.validation_hits)
        ]
        phased = feasible.sort_values(
            ["validation_early_hits", "validation_hits", "validation_false_alerts", "early_threshold", "later_threshold"],
            ascending=[False, False, True, False, False],
        ).iloc[0]
        choices = [("single", single), ("phased", phased)]
        if budget == 1.5 and phased.early_threshold == phased.later_threshold:
            distinct = table.loc[
                table.early_threshold.lt(table.later_threshold)
                & table.validation_false_alerts.le(single.validation_false_alerts)
            ]
            # The main rule stayed fixed. Show the highest-detection distinct
            # alternative under the same cap, with the floor relaxed.
            best_distinct = distinct.sort_values(
                ["validation_hits", "validation_early_hits", "validation_false_alerts",
                 "early_threshold", "later_threshold"], ascending=[False, False, True, False, False],
            ).iloc[0]
            choices.append(("phased_relaxed", best_distinct))
        for name, choice in choices:
            options.append({"budget": budget, "rule": name, "early_threshold": float(choice.early_threshold),
                            "later_threshold": float(choice.later_threshold),
                            "validation_hits": int(choice.validation_hits),
                            "validation_early_hits": int(choice.validation_early_hits),
                            "validation_false_alerts": int(choice.validation_false_alerts)})
    return table, options


def replay(split, data, options, suppression):
    rows, scores = data[1], data[3]
    summaries, strata = [], []
    for option in options:
        early, later = option["early_threshold"], option["later_threshold"]
        thresholds = np.where(rows.hour.le(EARLY_END), early, later)
        # Gate the original scores, then reuse the repository's event replay.
        eligible_scores = np.where(scores >= thresholds, scores, -np.inf)
        result, bands = results_for_threshold(split, rows, eligible_scores, option["rule"], 0., suppression)
        del result["threshold"]
        if split == "validation":
            assert result["detected_event_patients"] == option["validation_hits"]
            assert bands[0]["patients_detected"] == option["validation_early_hits"]
            assert result["false_alert_episodes"] == option["validation_false_alerts"]
        summaries.append({**result, **option})
        strata.extend({**band, **option} for band in bands)
    return summaries, strata


def main():
    protocol = read_json(OUTPUT / "validation_selection.json")
    existing = read_json(OUTPUT / "tradeoff_thresholds.json")
    grid_path = OUTPUT / "validation_threshold_grid.csv"
    assert existing["validation_grid_sha256"] == sha256(grid_path)
    grid = pd.read_csv(grid_path, float_precision="round_trip")
    suppression = protocol["suppression_hours"]
    assert suppression == protocol["horizon_hours"] == existing["suppression_hours"] == 6
    val = load_split("validation", protocol["horizon_hours"], protocol["validation_input_sha256"])
    assert val[4] == protocol["validation_input_sha256"]
    table, options = validate_choices(val, existing, grid, suppression)
    frozen = {"model": protocol["model"], "early_end_hour": EARLY_END,
              "suppression_hours": suppression, "validation_budget_grid_sha256": sha256(grid_path),
              "candidate_pairs": len(table), "validation_input_sha256": val[4],
              "criterion": "Maximize early hits within the single threshold's actual validation false-alert count "
                           "and with at least its overall validation hits. Break ties by overall hits, then fewer false alarms.",
              "phased_relaxed_criterion": "At budget 1.5, use distinct thresholds at or below the same validation "
                                          "false-alert count. Maximize total hits, then early hits, then minimize false alerts.",
              "options": options}
    (OUTPUT / "time_threshold_selection.json").write_text(json.dumps(frozen, indent=2) + "\n")

    test_hashes = read_json(OUTPUT / "test_input_sha256.json")
    test = load_split("test", protocol["horizon_hours"], test_hashes)
    assert test[4] == test_hashes
    assert set(val[0].patient_id).isdisjoint(test[0].patient_id)
    summaries, strata = [], []
    for split, data in (("validation", val), ("test", test)):
        overall, bands = replay(split, data, options, suppression)
        summaries.extend(overall)
        strata.extend(bands)
    pd.DataFrame(summaries).to_csv(OUTPUT / "time_threshold_summary.csv", index=False)
    pd.DataFrame(strata).to_csv(OUTPUT / "time_threshold_by_icu_hour.csv", index=False)


if __name__ == "__main__":
    main()
