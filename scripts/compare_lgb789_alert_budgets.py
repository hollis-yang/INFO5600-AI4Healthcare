"""Evaluate intermediate alarm budgets on the existing LightGBM scores."""

import json

import pandas as pd

from replay_lgb789_alert_budget import (
    OUTPUT, ROOT, load_split, original_counts, read_json, results_for_threshold,
    sha256,
)


def main():
    protocol = read_json(OUTPUT / "validation_selection.json")
    grid_path = OUTPUT / "validation_threshold_grid.csv"
    grid = pd.read_csv(grid_path, float_precision="round_trip")
    validation = load_split("validation", protocol["horizon_hours"], protocol["validation_input_sha256"])
    assert validation[4] == protocol["validation_input_sha256"]
    strict_budget = protocol["validation_false_alert_budget_per_100_eligible_hours"]
    assert strict_budget == 1.0

    # Use the same validation candidates and tie-breaks as the strict replay.
    ranking = grid.sort_values(
        ["event_sensitivity", "alert_ppv", "false_alerts_per_100_patient_hours", "threshold"],
        ascending=[False, False, True, False],
    )
    options = [{"policy": "midpoint", "validation_budget": None,
                "threshold": protocol["reference_threshold"]}]
    for budget in (2.0, 1.5, strict_budget):
        chosen = ranking.loc[ranking.false_alerts_per_100_patient_hours.le(budget)].iloc[0]
        options.append({"policy": f"budget_{budget:g}", "validation_budget": budget,
                        "threshold": float(chosen.threshold)})
    assert options[-1]["threshold"] == protocol["selected_threshold"]
    (OUTPUT / "tradeoff_thresholds.json").write_text(json.dumps({
        "validation_grid_sha256": sha256(grid_path), "options": options,
        "suppression_hours": protocol["suppression_hours"],
    }, indent=2) + "\n")

    test_hashes = read_json(OUTPUT / "test_input_sha256.json")
    test = load_split("test", protocol["horizon_hours"], test_hashes)
    assert test[4] == test_hashes
    assert set(validation[0].patient_id).isdisjoint(test[0].patient_id)

    summaries, by_hour = [], []
    for split, (raw, eligible, raw_scores, eligible_scores, _) in (("validation", validation), ("test", test)):
        for option in options:
            threshold = option["threshold"]
            overall, bands = results_for_threshold(split, eligible, eligible_scores, option["policy"],
                                                    threshold, protocol["suppression_hours"])
            ppt_detected, ppt_nonseptic_alerts = original_counts(raw, raw_scores, threshold)
            ppt_events = raw.loc[raw.onset_hour.notna(), "patient_id"].nunique()
            ppt_nonseptic = raw.loc[raw.onset_hour.isna(), "patient_id"].nunique()
            assert ppt_events == overall["event_patients"]
            if split == "validation" and option["validation_budget"] is not None:
                assert overall["false_alerts_per_100_patient_hours"] <= option["validation_budget"]
            overall.update(option, ppt_detected=ppt_detected, ppt_events=ppt_events,
                           ppt_nonseptic_alerts=ppt_nonseptic_alerts, ppt_nonseptic=ppt_nonseptic,
                           ppt_detection_rate=ppt_detected / ppt_events,
                           ppt_nonseptic_alarm_rate=ppt_nonseptic_alerts / ppt_nonseptic)
            summaries.append(overall)
            by_hour.extend(bands)
    pd.DataFrame(summaries).to_csv(OUTPUT / "tradeoff_summary.csv", index=False)
    pd.DataFrame(by_hour).to_csv(OUTPUT / "tradeoff_by_icu_hour.csv", index=False)


if __name__ == "__main__":
    main()
