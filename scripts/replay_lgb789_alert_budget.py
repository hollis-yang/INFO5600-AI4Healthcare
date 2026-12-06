"""Compare two thresholds on the saved 789-feature LightGBM scores."""

import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sepsis_warning.data import config
from sepsis_warning.evaluation import alert_replay, select_alert_threshold


PATIENT_DATA = ROOT / "processed_data/friend_563_comparison"
EVALUATION = ROOT / "outputs/clock_models/evaluation"
OUTPUT = ROOT / "outputs/alert_budget_replay"
BANDS = [("1-12", 1, 12), ("13-120", 13, 120), (">120", 121, np.inf)]


def read_json(path):
    return json.loads(path.read_text())


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_split(split, horizon, expected_hashes):
    patient_path = PATIENT_DATA / f"{split}_patients.csv"
    label_path = PATIENT_DATA / f"{split}_labels.npy"
    score_path = EVALUATION / split / "lgb_789/score.npy"
    hashes = {str(path.relative_to(ROOT)): sha256(path)
              for path in (patient_path, label_path, score_path)}
    for path in (patient_path, label_path):
        relative = str(path.relative_to(ROOT))
        assert hashes[relative] == expected_hashes[relative], relative

    people = pd.read_csv(patient_path)
    label = np.load(label_path)
    scores = np.load(score_path)
    assert people.patient_id.is_unique and people.hours.gt(0).all()
    np.testing.assert_array_equal(people.stop, people.hours.cumsum())
    np.testing.assert_array_equal(people.start, people.stop - people.hours)
    assert label.shape == scores.shape == (int(people.stop.iloc[-1]),)
    assert np.isin(label, [0, 1]).all() and np.isfinite(scores).all()
    assert ((0 <= scores) & (scores <= 1)).all()

    eligible = np.zeros(len(label), dtype=bool)
    hours = np.empty(len(label), dtype=int)
    onset = np.full(len(label), np.nan)
    for patient in people.itertuples(index=False):
        span = slice(patient.start, patient.stop)
        hours[span] = np.arange(patient.first_hour, patient.first_hour + patient.hours)
        observed = label[span]
        hits = np.flatnonzero(observed)
        assert bool(len(hits)) == bool(patient.has_event), patient.patient_id
        if patient.has_event:
            cutoff = int(hits[0]) + horizon
            assert 0 < hits[0] < cutoff < patient.hours and observed[hits[0]:].all()
            eligible[patient.start:patient.start + cutoff] = True
            onset[span] = patient.first_hour + cutoff
        else:
            # Require six more recorded hours for a negative prediction window.
            eligible[patient.start:max(patient.start, patient.stop - horizon)] = True

    raw = pd.DataFrame({"patient_id": people.patient_id.repeat(people.hours).to_numpy(),
                        "hour": hours, "label": label, "onset_hour": onset})
    rows = raw.loc[eligible].reset_index(drop=True)
    assert rows.label.sum() == horizon * people.has_event.sum()
    assert (rows.loc[rows.onset_hour.notna(), "hour"] < rows.onset_hour.dropna()).all()
    return raw, rows, scores, scores[eligible], hashes


def original_counts(raw, scores, reference):
    alarmed = raw.loc[scores >= reference]
    target = alarmed.label.eq(1) & alarmed.hour.lt(alarmed.onset_hour)
    return (alarmed.loc[target, "patient_id"].nunique(),
            alarmed.loc[alarmed.onset_hour.isna(), "patient_id"].nunique())


def results_for_threshold(split, rows, scores, policy, threshold, suppression):
    overall, episodes, patients = alert_replay(rows, scores, threshold, suppression)
    first_hits = episodes.loc[episodes.true_alert].drop_duplicates("patient_id")
    alarm_gaps = episodes.groupby("patient_id", sort=False).hour.diff().dropna()
    assert alarm_gaps.ge(suppression).all()
    assert len(first_hits) == overall["detected_event_patients"]
    assert first_hits.lead_hours.between(1, 6).all()
    event_ids = set(patients.loc[patients.is_event, "patient_id"])
    episodes["nonseptic"] = ~episodes.patient_id.isin(event_ids)
    overall.update(split=split, policy=policy,
                   median_first_hit_lead_hours=first_hits.lead_hours.median(),
                   nonseptic_patients=int((~patients.is_event).sum()),
                   nonseptic_patients_with_alert=int((~patients.is_event & patients.false_alerts.gt(0)).sum()))
    bands = []
    for name, first, last in BANDS:
        eligible = rows.loc[rows.hour.between(first, last)]
        alerts = episodes.loc[episodes.hour.between(first, last)]
        target_hours = eligible.label.eq(1)
        false_alerts = int((~alerts.true_alert).sum())
        nonseptic_hours = int(eligible.onset_hour.isna().sum())
        nonseptic_alerts = int(alerts.nonseptic.sum())
        event_opportunities = eligible.loc[target_hours, "patient_id"].nunique()
        detected = alerts.loc[alerts.true_alert, "patient_id"].nunique()
        bands.append({
            "split": split, "policy": policy, "icu_hour": name,
            "eligible_hours": len(eligible), "false_alerts": false_alerts,
            "false_alerts_per_100_hours": 100 * false_alerts / len(eligible),
            "nonseptic_hours": nonseptic_hours, "nonseptic_alerts": nonseptic_alerts,
            "nonseptic_patients_observed": eligible.loc[eligible.onset_hour.isna(), "patient_id"].nunique(),
            "nonseptic_alerts_per_100_hours": 100 * nonseptic_alerts / nonseptic_hours,
            "patients_with_target_hours": event_opportunities, "patients_detected": detected,
            "event_sensitivity": detected / event_opportunities,
            "positive_hours": int(target_hours.sum()), "true_alerts": int(alerts.true_alert.sum()),
        })
    assert sum(row["false_alerts"] for row in bands) == overall["false_alert_episodes"]
    assert sum(row["eligible_hours"] for row in bands) == len(rows)
    return overall, bands


def main():
    cfg = config()
    horizon = cfg["cohort"]["prediction_horizon_hours"]
    suppression = cfg["alerts"]["suppression_hours"]
    budget = cfg["alerts"]["false_alert_budget_per_100_patient_hours"]
    assert horizon == 6
    frozen = read_json(ROOT / "reports/clock_models/frozen_before_test.json")
    validation = load_split("validation", horizon, frozen["input_sha256"])
    reference = read_json(EVALUATION / "validation/lgb_789/metrics.json")["threshold"]
    selected, search = select_alert_threshold(validation[1], validation[3], cfg)
    selected_row = search.loc[search.threshold.eq(selected)].iloc[0]
    assert selected_row.false_alerts_per_100_patient_hours <= budget

    OUTPUT.mkdir(parents=True, exist_ok=True)
    search.to_csv(OUTPUT / "validation_threshold_grid.csv", index=False)
    protocol = {"model": "lgb_789", "horizon_hours": horizon, "suppression_hours": suppression,
                "validation_false_alert_budget_per_100_eligible_hours": budget,
                "reference_threshold": reference, "selected_threshold": selected,
                "selection": "Existing validation quantile grid: maximize patient detection within budget; "
                             "break ties by precision, fewer false alerts, then higher threshold.",
                "validation_input_sha256": validation[4]}
    (OUTPUT / "validation_selection.json").write_text(json.dumps(protocol, indent=2) + "\n")

    test = load_split("test", horizon, read_json(ROOT / "reports/clock_models/test_input_sha256.json"))
    assert set(validation[0].patient_id).isdisjoint(test[0].patient_id)
    assert original_counts(test[0], test[2], reference) == (257, 1324)
    (OUTPUT / "test_input_sha256.json").write_text(json.dumps(test[4], indent=2) + "\n")

    summaries, strata = [], []
    for split, data in [("validation", validation), ("test", test)]:
        for policy, threshold in [("midpoint_threshold", reference), ("budget_threshold", selected)]:
            result, rows = results_for_threshold(split, data[1], data[3], policy, threshold, suppression)
            summaries.append(result)
            strata.extend(rows)
    pd.DataFrame(summaries).to_csv(OUTPUT / "summary.csv", index=False)
    pd.DataFrame(strata).to_csv(OUTPUT / "by_icu_hour.csv", index=False)
    print(pd.DataFrame(summaries).to_string(index=False))
    print(pd.DataFrame(strata).to_string(index=False))


if __name__ == "__main__":
    main()
