"""Build a static care-day model from Austin Open Data's archived shelter events."""

import argparse
import hashlib
import json
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlretrieve

import numpy as np
import pandas as pd
import sklearn
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.tree import DecisionTreeRegressor

SEED = 1720
HORIZON = 30
FOLLOW_UP = pd.Timedelta(days=HORIZON)
END = pd.Timestamp("2025-05-05")
SOURCES = {
    "intakes": ("wter-evkm", "animal_id,datetime,animal_type,intake_type,intake_condition,age_upon_intake"),
    "outcomes": ("9t4d-g238", "animal_id,datetime"),
}
TYPES = ["Stray", "Owner Surrender", "Public Assist", "Other"]
CONDITIONS = ["Normal", "Injured", "Sick", "Nursing", "Other"]


def fetch(directory):
    """Use only projected columns from the City of Austin's official API."""
    directory.mkdir(parents=True, exist_ok=True)
    for name, (resource, columns) in SOURCES.items():
        dest = directory / f"{name}.csv"
        if dest.exists():
            continue
        query = urlencode({"$select": columns, "$limit": "250000", "$order": ":id"})
        urlretrieve(f"https://data.austintexas.gov/resource/{resource}.csv?{query}", dest)


def age_years(text):
    number, unit = text.fillna("").str.extract(r"^(\d+)\s+(day|week|month|year)s?$").T.values
    years = pd.Series(number, index=text.index, dtype=float) * pd.Series(
        unit, index=text.index
    ).map({"day": 1/365.25, "week": 7/365.25, "month": 1/12, "year": 1})
    return years.where(years <= 30)


def build_episodes(directory):
    intake = pd.read_csv(directory / "intakes.csv", dtype=str)
    outcome = pd.read_csv(directory / "outcomes.csv", dtype=str)
    for table in (intake, outcome):
        # Both tables describe local shelter events; a minority of archived
        # outcome timestamps include an explicit fixed UTC offset.
        local = table["datetime"].str.replace(r"(?:Z|[+-]\d{2}:?\d{2})$", "", regex=True)
        table["datetime"] = pd.to_datetime(local, errors="coerce", format="mixed")
        table.dropna(subset=["animal_id", "datetime"], inplace=True)
        table.drop_duplicates(["animal_id", "datetime"], inplace=True)
    intake.sort_values("datetime", inplace=True)
    outcome.sort_values("datetime", inplace=True)
    intake["next_intake"] = intake.groupby("animal_id")["datetime"].shift(-1)
    joined = pd.merge_asof(
        intake, outcome.rename(columns={"datetime": "exit"}), left_on="datetime",
        right_on="exit", by="animal_id", direction="forward",
    )
    valid_exit = joined["exit"].notna() & (
        joined["next_intake"].isna() | joined["exit"].lt(joined["next_intake"])
    )
    # An event lookup establishes an episode boundary. Exclude ambiguous
    # pairings and use one episode per animal to keep all splits group-disjoint.
    episodes = joined[valid_exit].drop_duplicates("animal_id").copy()
    episodes["age_years"] = age_years(episodes["age_upon_intake"])
    episodes = episodes[
        episodes["animal_type"].isin(["Dog", "Cat"]) & episodes["age_years"].notna()
        & episodes["datetime"].le(END - FOLLOW_UP)
    ].copy()
    episodes["days"] = (episodes["exit"] - episodes["datetime"]).dt.total_seconds().div(
        86400).clip(0, HORIZON)
    return episodes


def design(episodes):
    # Fixed one-hot features avoid imposing an ordinal relationship on labels,
    # and give Python and the browser the same explicit input contract.
    data = episodes
    x = [data["age_years"], data["animal_type"].eq("Cat").astype(int)]
    for column, classes in (("intake_type", TYPES), ("intake_condition", CONDITIONS)):
        values = data[column].where(data[column].isin(classes), "Other")
        x.extend(values.eq(category).astype(int) for category in classes)
    phase = (data["datetime"].dt.month - 1) * 2 * np.pi / 12
    x.extend([np.cos(phase), np.sin(phase)])
    return np.column_stack(x)


def split(episodes, start, stop):
    frame = episodes[episodes["datetime"].between(start, stop, inclusive="left")]
    return design(frame), frame["days"].to_numpy(), frame


def metrics(y, p):
    return {"n": len(y), "mae_days": float(mean_absolute_error(y, p)),
            "rmse_days": float(np.sqrt(mean_squared_error(y, p))),
            "mean_error_days": float(np.mean(p - y))}


def trees_and_values(model):
    fit = model.estimators_ if hasattr(model, "estimators_") else [model]
    return [
        np.column_stack([
            tree.tree_.feature, tree.tree_.threshold, tree.tree_.children_left,
            tree.tree_.children_right, tree.tree_.value[:, 0, 0]
        ]).tolist()
        for tree in fit
    ]


def exported_predict(trees, features):
    result = []
    for tree in trees:
        node = tree[0]
        while node[0] >= 0:
            feature, threshold, left, right, _ = node
            node = tree[int(left if features[int(feature)] <= threshold else right)]
        result.append(node[-1])
    return np.mean(result)


def run(directory, target):
    print("Load data", flush=True)
    fetch(directory)
    episodes = build_episodes(directory)
    x, y, ftrain = split(episodes, pd.Timestamp("2013-10-01"), pd.Timestamp("2022-01-01") - FOLLOW_UP)
    xv, yv, fval = split(episodes, pd.Timestamp("2022-01-01"), pd.Timestamp("2023-01-01") - FOLLOW_UP)
    xo, yo, foffset = split(episodes, pd.Timestamp("2023-01-01"), pd.Timestamp("2023-07-01") - FOLLOW_UP)
    xc, yc, fcal = split(episodes, pd.Timestamp("2023-07-01"), pd.Timestamp("2024-01-01") - FOLLOW_UP)
    xt, yt, ftest = split(episodes, pd.Timestamp("2024-01-01"), END - FOLLOW_UP)
    assert sum(len(frame) for frame in (ftrain, fval, foffset, fcal, ftest)) == len(set(
        pd.concat([ftrain, fval, foffset, fcal, ftest])["animal_id"]
    ))
    techniques = {
        "mean": DummyRegressor(strategy="mean"),
        "tree": DecisionTreeRegressor(max_depth=6, min_samples_leaf=200, random_state=SEED),
        "forest": RandomForestRegressor(
            n_estimators=24, max_depth=6, min_samples_leaf=150, random_state=SEED, n_jobs=2,
        ),
    }
    evaluation = {}
    for key, estimator in techniques.items():
        estimator.fit(x, y)
        evaluation[key] = metrics(yv, estimator.predict(xv))
        print(key, evaluation[key], flush=True)
    best_model = min(("tree", "forest"), key=lambda k: evaluation[k]["rmse_days"])
    if evaluation[best_model]["rmse_days"] >= evaluation["mean"]["rmse_days"]:
        raise ValueError("No portable model improved on the validation baseline.")
    final_model = techniques[best_model].fit(np.concatenate([x, xv]), np.r_[y, yv])
    offset = float(np.mean(yo - final_model.predict(xo)))
    residuals = np.abs(yc - np.clip(final_model.predict(xc) + offset, 0, HORIZON))
    rank = min(len(residuals), int(np.ceil((len(residuals) + 1) * .8)))
    radius = float(np.sort(residuals)[rank-1])
    raw_predictions = final_model.predict(xt)
    predictions = np.clip(raw_predictions + offset, 0, HORIZON)
    trees = trees_and_values(final_model)
    for feature, standard_prediction in zip(xt[:128], raw_predictions[:128]):
        np.testing.assert_allclose(
            exported_predict(trees, feature.astype(np.float32)), standard_prediction, atol=1e-8,
        )
    per_group = {}
    for key in ("animal_type", "intake_type"):
        per_group[key] = {}
        for value in sorted(ftest[key].dropna().unique()):
            take = ftest[key].eq(value).to_numpy()
            if take.sum() >= 50:
                per_group[key][value] = metrics(yt[take], predictions[take])
    # Give the mean baseline the same opportunity to adapt to the offset year.
    baseline = np.full_like(yt, yo.mean())
    cohorts = pd.DataFrame({
        "month": ftest["datetime"].dt.to_period("M"),
        "species": ftest["animal_type"],
        "intake_type": ftest["intake_type"],
        "label": yt,
        "prediction": predictions,
        "baseline": baseline,
    }).groupby(["month", "species", "intake_type"]).agg(
        n=("label", "size"), label=("label", "mean"),
        prediction=("prediction", "mean"), baseline=("baseline", "mean"),
    )
    eligible_cohorts = cohorts[cohorts["n"].ge(20)]
    details = {
        "training_rows": len(x), "tuning_rows": len(xv), "offset_rows": len(xo),
        "calibration_rows": len(xc),
        "test_rows": len(xt), "tuning": evaluation, "test_mean": metrics(yt, baseline),
        "test_model": metrics(yt, predictions), "test_error_by_group": per_group,
        "test_cohort_mean_days": {
            "model": metrics(eligible_cohorts["label"], eligible_cohorts["prediction"]),
            "baseline": metrics(eligible_cohorts["label"], eligible_cohorts["baseline"]),
        },
        "prediction_offset_days": offset,
        "test_80_interval_coverage": float(np.mean(np.abs(yt - predictions) <= radius)),
        "model_type": best_model, "radius_days": radius,
        "seed": SEED, "horizon_days": HORIZON, "sklearn_version": sklearn.__version__,
        "data_shas": {name: hashlib.sha256((directory / f"{name}.csv").read_bytes()).hexdigest()
                      for name in SOURCES},
    }
    target.mkdir(parents=True, exist_ok=True)
    model = {"trees": trees, "radiusDays": radius, "horizon": HORIZON, "offsetDays": offset,
             "types": TYPES, "conditions": CONDITIONS}
    (target / "model.js").write_text("window.CARE_DAYS_MODEL = " + json.dumps(
        model, separators=(",", ":")) + ";\n")
    (target.parent / "validation.json").write_text(json.dumps(details, indent=2) + "\n")
    print("Test", details["test_model"], "baseline", details["test_mean"],
          "interval coverage", details["test_80_interval_coverage"], flush=True)
    return details


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=Path("data"))
    cli.add_argument("--demo", type=Path, default=Path("demo"))
    args = cli.parse_args()
    run(args.data, args.demo)
