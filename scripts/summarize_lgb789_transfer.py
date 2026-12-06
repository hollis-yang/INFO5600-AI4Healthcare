"""Combine both transfers and add a separate official-style Utility comparison."""

import numpy as np
import pandas as pd

from run_lgb789_a_to_b import EVALUATION, ROOT, original_labels, patients, read_json, write_json
from sepsis_warning import challenge_improvement as study
from sepsis_warning.friend_563 import select_utility_threshold
from sepsis_warning.utility import normalized_utility, patient_utility


def utility(labels, scores, people, threshold):
    decisions = scores >= threshold
    parts = [patient_utility(labels[p.start:p.stop], decisions[p.start:p.stop])
             for p in people.itertuples(index=False)]
    return normalized_utility(pd.DataFrame(parts))["normalized_utility"]


def main():
    folders = {"a_only": ROOT / "outputs/lgb789_a_to_b", "b_only": ROOT / "outputs/lgb789_b_to_a"}
    output = ROOT / "outputs/lgb789_bidirectional"
    output.mkdir(parents=True, exist_ok=True)
    table = pd.concat([pd.read_csv(folder / "test_metrics.csv") for folder in folders.values()], ignore_index=True)
    threshold_by_model = {}
    for model, hospital in (("a_only", "A"), ("b_only", "B"), ("pooled_ab", None)):
        people = patients("validation", hospital)
        indices = study.row_indices(people)
        folder = folders.get(model)
        score_path = (folder / f"{hospital.lower()}_validation_scores.npy" if folder is not None
                      else EVALUATION / "validation/lgb_789/score.npy")
        scores = np.load(score_path)
        labels = original_labels("validation", indices)
        local = study.local_patients(people)
        assert len(scores) == len(labels) == local.hours.sum()
        chosen = select_utility_threshold(labels, scores, local)
        observed = utility(labels, scores, local, chosen["threshold"])
        np.testing.assert_allclose(observed, chosen["max_validation_utility"], atol=1e-12)
        threshold_by_model[model] = {"validation_scope": hospital or "A+B", **chosen}
    original = read_json(ROOT / "outputs/alert_budget_replay/validation_selection.json")
    assert threshold_by_model["pooled_ab"]["threshold"] == original["reference_threshold"]
    write_json(output / "utility_thresholds.json", threshold_by_model)

    for model, group in table.groupby("model", sort=False):
        folder = folders.get(model)
        score_path = (folder / f"{model}_test_scores.npy" if folder is not None
                      else EVALUATION / "test/lgb_789/score.npy")
        scores = np.load(score_path)
        threshold = threshold_by_model[model]["threshold"]
        for i, row in group.iterrows():
            people = patients("test", row.test_hospital)
            indices = study.row_indices(people)
            assert len(people) == row.patients and people.has_event.sum() == row.event_patients
            table.loc[i, "challenge_threshold"] = threshold
            table.loc[i, "challenge_utility_full_records"] = utility(
                original_labels("test", indices), scores[indices], study.local_patients(people), threshold)
    table.to_csv(output / "test_metrics.csv", index=False)
    columns = ["model", "test_hospital", "auroc", "auprc_average_precision", "event_sensitivity",
               "false_alerts_per_100_patient_hours", "challenge_threshold", "challenge_utility_full_records"]
    print(table[columns].to_string(index=False))


if __name__ == "__main__":
    main()
