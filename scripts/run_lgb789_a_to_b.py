"""Fit on one hospital and compare against the pooled LightGBM on the other."""

import argparse
import gc
import json

import numpy as np
import pandas as pd

from replay_lgb789_alert_budget import EVALUATION, PATIENT_DATA, ROOT, read_json
from fit_challenge_improvement import native_fit, predict, valid_matrix
from sepsis_warning import challenge_improvement as study
from sepsis_warning import clock_models
from sepsis_warning.data import config
from sepsis_warning.evaluation import alert_replay, ranking_metrics, select_alert_threshold
from sepsis_warning.history_study import sha_file


OUTPUT = ROOT / "outputs/lgb789_a_to_b"
MODEL = OUTPUT / "a_only_model.txt"
FROZEN = OUTPUT / "frozen_before_test.json"


def write_json(path, content):
    path.write_text(json.dumps(content, indent=2, allow_nan=False) + "\n")


def patients(split, hospital=None):
    people = pd.read_csv(PATIENT_DATA / f"{split}_patients.csv")
    assert people.patient_id.is_unique
    np.testing.assert_array_equal(people.stop, people.hours.cumsum())
    np.testing.assert_array_equal(people.start, people.stop - people.hours)
    if hospital is not None:
        people = people.loc[people.hospital.eq(hospital)].reset_index(drop=True)
    return people


def original_labels(split, indices):
    labels = np.load(PATIENT_DATA / f"{split}_labels.npy", mmap_mode="r")[indices]
    assert np.isin(labels, [0, 1]).all()
    return labels


def preonset_windows(people, labels, scores, horizon):
    """Use the same eligible hours and six-hour target as the prior replay."""
    local = study.local_patients(people)
    assert labels.shape == scores.shape == (int(local.stop.iloc[-1]),)
    assert np.isfinite(scores).all()
    eligible = np.zeros(len(labels), dtype=bool)
    hours = np.empty(len(labels), dtype=int)
    onset = np.full(len(labels), np.nan)
    for person in local.itertuples(index=False):
        span = slice(person.start, person.stop)
        hours[span] = np.arange(person.first_hour, person.first_hour + person.hours)
        positive = np.flatnonzero(labels[span])
        assert bool(len(positive)) == bool(person.has_event)
        if person.has_event:
            first_positive = int(positive[0])
            cutoff = first_positive + horizon
            assert 0 < first_positive < cutoff < person.hours
            assert len(positive) == person.hours - first_positive
            onset[span] = person.first_hour + cutoff
        else:
            cutoff = max(0, person.hours - horizon)
        eligible[person.start:person.start + cutoff] = True
    rows = pd.DataFrame({"patient_id": local.patient_id.repeat(local.hours).to_numpy(),
                         "hour": hours, "label": labels, "onset_hour": onset})
    rows = rows.loc[eligible].reset_index(drop=True)
    assert rows.label.sum() == horizon * people.has_event.sum()
    return rows, scores[eligible]


def calibrate(name, people, labels, scores, cfg):
    rows, scores = preonset_windows(people, labels, scores, cfg["cohort"]["prediction_horizon_hours"])
    threshold, grid = select_alert_threshold(rows, scores, cfg)
    grid.to_csv(OUTPUT / f"{name}_validation_grid.csv", index=False)
    result, _, _ = alert_replay(rows, scores, threshold, cfg["alerts"]["suppression_hours"])
    assert result["false_alerts_per_100_patient_hours"] <= cfg["alerts"]["false_alert_budget_per_100_patient_hours"]
    return {**result, "patients": len(people)}


def fit(hospital="A"):
    OUTPUT.mkdir(parents=True, exist_ok=True)
    protocol = study.load_protocol()
    candidate = study.candidate_by_id("lgb_bce_lag_observed_leaf63")
    names = protocol["feature_names"][candidate["feature_set"]]
    assert names == clock_models.load_protocol()["feature_names"]["baseline_789"]
    assert len(names) == 789 and candidate["target"] == "binary"
    # Keep the source validation patients separate from tree-count selection.
    source_train = patients("train", hospital)
    internal_cal = source_train.loc[source_train.cv_fold.eq(0)]
    internal_fit = source_train.loc[source_train.cv_fold.ne(0)]
    assert len(internal_cal) and len(internal_fit)
    fi, ci, ti = [study.row_indices(p) for p in (internal_fit, internal_cal, source_train)]
    y_fit, y_cal, y_train = [original_labels("train", ids) for ids in (fi, ci, ti)]
    print(f"Selecting tree count within {hospital} training patients ({len(internal_fit):,} fit, {len(internal_cal):,} early stopping)", flush=True)
    x_fit = study.load_features("train", candidate["feature_set"], fi)
    x_cal = study.load_features("train", candidate["feature_set"], ci)
    valid_matrix(x_fit, len(names))
    valid_matrix(x_cal, len(names))
    selection_model, rounds, _, _, _ = native_fit(candidate, names, x_fit, y_fit, None,
                                                   candidate.get("max_rounds", protocol["maximum_rounds"]),
                                                   x_cal, y_cal)
    del selection_model, x_fit, x_cal
    gc.collect()
    print(f"Refitting on {len(source_train):,} {hospital} patients for {rounds} rounds", flush=True)
    x_train = study.load_features("train", candidate["feature_set"], ti)
    model, _, _, params, _ = native_fit(candidate, names, x_train, y_train, None, rounds)
    model.save_model(str(MODEL), num_iteration=rounds)
    del x_train
    gc.collect()

    cfg = config()
    source_val = patients("validation", hospital)
    val_idx = study.row_indices(source_val)
    assert set(source_train.patient_id).isdisjoint(source_val.patient_id)
    print(f"Calibrating {hospital}-only threshold on {hospital} validation patients", flush=True)
    source_scores = predict(model, "lightgbm", study.load_features("validation", candidate["feature_set"], val_idx), rounds)
    validation_path = OUTPUT / f"{hospital.lower()}_validation_scores.npy"
    np.save(validation_path, source_scores)
    source_name = f"{hospital.lower()}_only"
    source_cal = calibrate(source_name, source_val, original_labels("validation", val_idx), source_scores, cfg)

    prior = read_json(ROOT / "outputs/alert_budget_replay/validation_selection.json")
    assert all(sha_file(ROOT / name) == checksum for name, checksum in prior["validation_input_sha256"].items())
    pooled_val = patients("validation")
    pooled_scores = np.load(EVALUATION / "validation/lgb_789/score.npy")
    ab_cal = calibrate("pooled_ab", pooled_val, original_labels("validation", study.row_indices(pooled_val)), pooled_scores, cfg)
    assert ab_cal["threshold"] == prior["selected_threshold"]
    write_json(FROZEN, {source_name: source_cal, "source_hospital": hospital, "pooled_ab": ab_cal,
                        "source_train_patients": len(source_train), "source_train_events": int(source_train.has_event.sum()),
                        "source_train_hours": len(ti), "tree_selection_fit_patients": len(internal_fit),
                        "tree_selection_early_stop_patients": len(internal_cal),
                        "tree_count": rounds, "parameters": params, "feature_set": candidate["feature_set"],
                        "model_sha256": sha_file(MODEL), "validation_scores_sha256": sha_file(validation_path),
                        "feature_names": names, "suppression_hours": cfg["alerts"]["suppression_hours"],
                        "horizon_hours": cfg["cohort"]["prediction_horizon_hours"],
                        "validation_budget": cfg["alerts"]["false_alert_budget_per_100_patient_hours"]})
    print(f"Frozen {hospital}-only threshold: {source_cal['threshold']:.8f}", flush=True)


def evaluate():
    import lightgbm as lgb

    frozen = read_json(FROZEN)
    source_hospital = frozen.get("source_hospital", "A")
    target_hospital = "B" if source_hospital == "A" else "A"
    source_name = f"{source_hospital.lower()}_only"
    rounds = frozen.get("tree_count", frozen.get("a_tree_count"))
    assert frozen["model_sha256"] == sha_file(MODEL)
    model = lgb.Booster(model_file=str(MODEL))
    assert model.current_iteration() == rounds
    assert model.feature_name() == frozen["feature_names"]
    for name, checksum in read_json(ROOT / "outputs/alert_budget_replay/test_input_sha256.json").items():
        assert sha_file(ROOT / name) == checksum
    all_test = patients("test")
    assert set(all_test.patient_id).isdisjoint(patients("train").patient_id)
    assert set(all_test.patient_id).isdisjoint(patients("validation").patient_id)
    features = study.load_features("test", frozen["feature_set"])
    source_scores = predict(model, "lightgbm", features, rounds)
    del features
    np.save(OUTPUT / f"{source_name}_test_scores.npy", source_scores)
    ab_scores = np.load(EVALUATION / "test/lgb_789/score.npy")
    results = []
    for name, hospital, scores in ((source_name, source_hospital, source_scores),
                                   (source_name, target_hospital, source_scores),
                                   ("pooled_ab", target_hospital, ab_scores)):
        people = all_test.loc[all_test.hospital.eq(hospital)]
        idx = study.row_indices(people)
        rows, eligible_scores = preonset_windows(people, original_labels("test", idx), scores[idx], frozen["horizon_hours"])
        threshold = frozen[name]["threshold"]
        replay, _, by_patient = alert_replay(rows, eligible_scores, threshold, frozen["suppression_hours"])
        ranking = ranking_metrics(rows.label.to_numpy(), eligible_scores)
        by_patient.to_csv(OUTPUT / f"{name}_{hospital}_patient_replay.csv", index=False)
        results.append({"model": name, "test_hospital": hospital, "patients": len(people),
                        **ranking, **replay})
    table = pd.DataFrame(results)
    assert table.iloc[1].patients == table.iloc[2].patients
    assert table.iloc[1].eligible_patient_hours == table.iloc[2].eligible_patient_hours
    table.to_csv(OUTPUT / "test_metrics.csv", index=False)
    print(table.to_string(index=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["fit", "evaluate"])
    parser.add_argument("--source", choices=["A", "B"], default="A")
    args = parser.parse_args()
    if args.source == "B":
        OUTPUT = ROOT / "outputs/lgb789_b_to_a"
        MODEL = OUTPUT / "b_only_model.txt"
        FROZEN = OUTPUT / "frozen_before_test.json"
    if args.stage == "fit":
        fit(args.source)
    else:
        evaluate()
