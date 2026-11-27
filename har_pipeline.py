"""
har_pipeline.py - End-to-end Human Activity Recognition pipeline (UCI HAR dataset).

Usage in a notebook (2 lines):
    from har_pipeline import run_pipeline
    result = run_pipeline("human+activity+recognition+using+smartphones.zip")

Everything (tables, figures, the saved model and a zip of all outputs) is written to
<work_dir>/outputs. If you edit this file, restart the notebook kernel before re-importing.
"""
import shutil
import zipfile
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import f_classif
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, f1_score
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

sns.set_theme(style="whitegrid")

# run_pipeline() points these at the folder of the current run; the save helpers write to them
OUTPUT_DIR = Path("har_run") / "outputs"
FIG_DIR = OUTPUT_DIR / "figures"


def save_table(table, name):
    table.to_csv(OUTPUT_DIR / f"{name}.csv")


def save_figure(fig, name):
    fig.savefig(FIG_DIR / f"{name}.png", dpi=200, bbox_inches="tight")


# ----------------------------------------------------------------------------------------
# 1. Loading
# ----------------------------------------------------------------------------------------
REQUIRED_FILES = [
    "features.txt",
    "activity_labels.txt",
    "train/X_train.txt",
    "train/y_train.txt",
    "train/subject_train.txt",
    "test/X_test.txt",
    "test/y_test.txt",
    "test/subject_test.txt",
]


def unzip_data(zip_path, work_dir):
    """Extract the zip (including a zip inside a zip) and return the UCI-HAR folder."""
    raw = Path(work_dir) / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    todo, done = [Path(zip_path)], set()
    while todo:
        z_path = todo.pop()
        if z_path in done:
            continue
        done.add(z_path)
        with zipfile.ZipFile(z_path) as z:
            z.extractall(raw)
        todo += [p for p in raw.rglob("*.zip") if p not in done]
    roots = [p.parent for p in raw.rglob("features.txt")
             if (p.parent / "train" / "X_train.txt").exists() and "__MACOSX" not in p.parts]
    if not roots:
        raise FileNotFoundError("No UCI-HAR folder (features.txt + train/ + test/) found in the zip.")
    return roots[0]


def read_whitespace_file(file_path):
    return pd.read_csv(file_path, sep=r"\s+", header=None)


def validate_dataset(data_dir):
    data_dir = Path(data_dir)
    missing_files = [data_dir / f for f in REQUIRED_FILES if not (data_dir / f).is_file()]
    if missing_files:
        raise FileNotFoundError(
            "Dataset files or folders were not found. Missing paths:\n"
            + "\n".join(str(path) for path in missing_files)
        )
    print("Dataset structure validated successfully.")
    return data_dir


def load_har_files(data_dir):
    data_dir = Path(data_dir)
    features_raw = read_whitespace_file(data_dir / "features.txt")
    feature_names_original = features_raw.iloc[:, 1].astype(str).tolist()
    data = {
        "feature_names_original": feature_names_original,
        "X_train": read_whitespace_file(data_dir / "train" / "X_train.txt"),
        "X_test": read_whitespace_file(data_dir / "test" / "X_test.txt"),
        "y_train": read_whitespace_file(data_dir / "train" / "y_train.txt").iloc[:, 0].rename("Activity"),
        "y_test": read_whitespace_file(data_dir / "test" / "y_test.txt").iloc[:, 0].rename("Activity"),
        "subject_train": read_whitespace_file(data_dir / "train" / "subject_train.txt").iloc[:, 0].rename("Subject"),
        "subject_test": read_whitespace_file(data_dir / "test" / "subject_test.txt").iloc[:, 0].rename("Subject"),
    }
    print("Training features:", data["X_train"].shape)
    print("Testing features: ", data["X_test"].shape)
    return data


def make_unique_names(names):
    seen = {}
    unique_names = []
    for name in names:
        count = seen.get(name, 0)
        unique_names.append(name if count == 0 else f"{name}__duplicate_{count}")
        seen[name] = count + 1
    return unique_names


def check_and_name_features(data):
    names_orig = data["feature_names_original"]
    X_train, X_test = data["X_train"], data["X_test"]

    assert X_train.shape[1] == len(names_orig), "Training feature count mismatch."
    assert X_test.shape[1] == len(names_orig), "Testing feature count mismatch."
    assert len(X_train) == len(data["y_train"]) == len(data["subject_train"]), "Training rows are misaligned."
    assert len(X_test) == len(data["y_test"]) == len(data["subject_test"]), "Testing rows are misaligned."

    feature_names = make_unique_names(names_orig)
    data = {**data}
    data["X_train"] = X_train.set_axis(feature_names, axis=1)
    data["X_test"] = X_test.set_axis(feature_names, axis=1)
    data["feature_names"] = feature_names
    print("All dimension and alignment checks passed.")
    return data


def load_activity_map(data_dir):
    activity_labels_df = read_whitespace_file(Path(data_dir) / "activity_labels.txt")
    return dict(zip(activity_labels_df.iloc[:, 0], activity_labels_df.iloc[:, 1].astype(str)))


def build_eda_frame(data, activity_map):
    parts = []
    for split in ("train", "test"):
        part = data[f"X_{split}"].copy()
        y = data[f"y_{split}"]
        part["Activity"] = y.to_numpy()
        part["Activity_Name"] = y.map(activity_map).to_numpy()
        part["Subject"] = data[f"subject_{split}"].to_numpy()
        part["Partition"] = split.capitalize()
        parts.append(part)
    return pd.concat(parts, ignore_index=True)


# ----------------------------------------------------------------------------------------
# 2. EDA
# ----------------------------------------------------------------------------------------
def dataset_overview(data, df):
    train_subjects = set(data["subject_train"].unique())
    test_subjects = set(data["subject_test"].unique())
    overview = pd.Series({
        "Total observations": len(df),
        "Number of features": data["X_train"].shape[1],
        "Number of activity classes": df["Activity"].nunique(),
        "Number of participants": df["Subject"].nunique(),
        "Training observations": len(data["X_train"]),
        "Testing observations": len(data["X_test"]),
        "Training participants": len(train_subjects),
        "Testing participants": len(test_subjects),
        "Participants shared across train/test": len(train_subjects & test_subjects),
    }, name="Value").to_frame()
    print("Participant IDs overlap:", bool(train_subjects & test_subjects))
    return overview


def class_distribution(df, activity_map, show=True):
    activity_order = [activity_map[i] for i in sorted(activity_map)]
    counts = df["Activity_Name"].value_counts().reindex(activity_order)
    summary = pd.DataFrame({"Count": counts, "Percentage": (counts / counts.sum() * 100).round(2)})

    fig, ax = plt.subplots(figsize=(11, 6))
    sns.barplot(x=summary.index, y=summary["Count"], ax=ax)
    ax.set_title("Distribution of Human Activity Classes")
    ax.set_xlabel("Activity")
    ax.set_ylabel("Number of observations")
    for label in ax.get_xticklabels():
        label.set_rotation(25)
        label.set_ha("right")
    fig.tight_layout()
    save_figure(fig, "activity_distribution")
    plt.show() if show else plt.close(fig)
    return summary


def data_quality(data, df):
    X_all = pd.concat([data["X_train"], data["X_test"]], ignore_index=True)
    quality = pd.Series({
        "Missing feature values": int(X_all.isna().sum().sum()),
        "Infinite feature values": int(np.isinf(X_all.to_numpy()).sum()),
        "Duplicate training rows": int(data["X_train"].duplicated().sum()),
        "Duplicate testing rows": int(data["X_test"].duplicated().sum()),
        "Features with values below -1": int((X_all.min() < -1).sum()),
        "Features with values above 1": int((X_all.max() > 1).sum()),
    }, name="Count").to_frame()
    stats = X_all.describe().T

    counts = df.groupby(["Partition", "Subject"]).size().reset_index(name="Observations")
    fig, ax = plt.subplots(figsize=(12, 5))
    sns.barplot(data=counts, x="Subject", y="Observations", hue="Partition", ax=ax)
    ax.set_title("Observation Windows per Participant")
    fig.tight_layout()
    save_figure(fig, "participant_distribution")
    plt.show()

    save_table(quality, "data_quality")
    save_table(stats, "descriptive_statistics")
    return X_all, quality, stats


def feature_visuals(data, df, X_all):
    X_train = data["X_train"]
    patterns = ["tBodyAcc-mean()-X", "tGravityAcc-mean()-X", "tBodyGyro-mean()-X",
                "fBodyAcc-mean()-X", "fBodyAccJerk-mean()-X"]
    rep = [p for p in patterns if p in X_train.columns]

    X_all[rep].hist(bins=35, figsize=(14, 9), edgecolor="black")
    plt.suptitle("Distributions of Representative HAR Features", y=1.02)
    plt.tight_layout()
    save_figure(plt.gcf(), "histograms")
    plt.show()

    plot_df = df[["Activity_Name"] + rep[:4]].melt(id_vars="Activity_Name", var_name="Feature", value_name="Value")
    g = sns.catplot(data=plot_df, x="Activity_Name", y="Value", col="Feature", kind="box",
                    col_wrap=2, sharey=False, height=4, aspect=1.25)
    g.set_xticklabels(rotation=35, ha="right")
    g.fig.suptitle("Feature Distributions Across Activity Classes", y=1.03)
    save_figure(g.fig, "boxplots")
    plt.show()

    top_var = X_train.var().nlargest(15).index
    fig, ax = plt.subplots(figsize=(12, 9))
    sns.heatmap(X_train[top_var].corr(), cmap="coolwarm", center=0, vmin=-1, vmax=1, ax=ax)
    ax.set_title("Correlation Matrix - 15 Highest-Variance Training Features")
    fig.tight_layout()
    save_figure(fig, "correlation_heatmap")
    plt.show()

    q1, q3 = X_train[rep].quantile(0.25), X_train[rep].quantile(0.75)
    low, high = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
    flagged = ((X_train[rep] < low) | (X_train[rep] > high)).sum()
    outliers = pd.DataFrame({"Lower fence": low, "Upper fence": high, "Potential outliers": flagged,
                             "Percent of training rows": (flagged / len(X_train) * 100).round(2)})
    save_table(outliers, "iqr_outlier_summary")
    return rep, outliers


def anova_ranking(data, top_n=10):
    f, p = f_classif(data["X_train"], data["y_train"])
    ranking = (pd.DataFrame({"Feature": data["X_train"].columns, "ANOVA_F_score": f, "p_value": p})
               .replace([np.inf, -np.inf], np.nan).dropna(subset=["ANOVA_F_score"])
               .sort_values("ANOVA_F_score", ascending=False).reset_index(drop=True))
    selected = ranking["Feature"].head(top_n).tolist()

    fig, ax = plt.subplots(figsize=(10, 6))
    sns.barplot(data=ranking.head(top_n), x="ANOVA_F_score", y="Feature", ax=ax)
    ax.set_title(f"Top {top_n} Features Ranked by ANOVA F-score")
    fig.tight_layout()
    save_figure(fig, "anova_top_features")
    plt.show()

    save_table(ranking.set_index("Feature"), "anova_feature_ranking")
    pd.Series(selected, name="Selected_Feature").to_csv(OUTPUT_DIR / "selected_features.csv", index=False)
    return ranking, selected


# ----------------------------------------------------------------------------------------
# 3. Modelling
# ----------------------------------------------------------------------------------------
def build_and_score_baselines(data, seed=42):
    le = LabelEncoder().fit(data["y_train"])  # labels 1-6 -> 0-5, once
    y_train, y_test = le.transform(data["y_train"]), le.transform(data["y_test"])

    models = {
        "Random Forest": Pipeline([("rf", RandomForestClassifier(n_estimators=100, random_state=seed, n_jobs=-1))]),
        "SVM": Pipeline([("scale", StandardScaler()), ("svc", SVC(kernel="rbf", random_state=seed))]),
        "XGBoost": Pipeline([("xgb", XGBClassifier(n_estimators=100, random_state=seed, eval_metric="mlogloss"))]),
    }
    rows = []
    for name, model in models.items():
        model.fit(data["X_train"], y_train)
        pred = model.predict(data["X_test"])
        rows.append({"Model": name, "Accuracy": accuracy_score(y_test, pred),
                     "Macro F1": f1_score(y_test, pred, average="macro")})
    results = pd.DataFrame(rows).set_index("Model").round(4)
    save_table(results, "baseline_results")
    return models, le, y_train, y_test, results


def pca_analysis(data, models, y_train, y_test, variance=0.95, seed=42):
    X_scaled = StandardScaler().fit_transform(data["X_train"])
    pca = PCA(random_state=seed).fit(X_scaled)
    cum = np.cumsum(pca.explained_variance_ratio_)
    n_95 = int(np.argmax(cum >= variance) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    top = min(100, len(cum))
    axes[0].plot(range(1, top + 1), cum[:top])
    axes[0].axhline(variance, color="red", linestyle="--")
    axes[0].axvline(n_95, color="red", linestyle="--")
    axes[0].set(title=f"Cumulative explained variance ({n_95} components reach {variance:.0%})",
                xlabel="Number of components", ylabel="Cumulative variance")
    Z = pca.transform(X_scaled)[:, :2]
    sns.scatterplot(x=Z[:, 0], y=Z[:, 1], hue=data["y_train"].map(data["activity_map"]).to_numpy(), s=10, ax=axes[1])
    axes[1].set(title="First two principal components", xlabel="PC1", ylabel="PC2")
    fig.tight_layout()
    save_figure(fig, "pca_analysis")
    plt.show()

    rows = []
    for name, model in models.items():
        pipe = Pipeline([("scale", StandardScaler()), ("pca", PCA(n_components=variance, random_state=seed)),
                         ("model", clone(model.steps[-1][1]))])
        pipe.fit(data["X_train"], y_train)
        pred = pipe.predict(data["X_test"])
        rows.append({"Model": name, "Components": pipe["pca"].n_components_,
                     "Accuracy": accuracy_score(y_test, pred), "Macro F1": f1_score(y_test, pred, average="macro")})
    results = pd.DataFrame(rows).set_index("Model").round(4)
    save_table(results, "pca_results")
    return results


def tune_models(data, models, y_train, y_test):
    grids = {
        "Random Forest": {"rf__n_estimators": [100, 200], "rf__max_depth": [10, 20, None],
                          "rf__min_samples_split": [2, 5]},
        "SVM": {"svc__C": [0.1, 1, 10], "svc__gamma": ["scale", "auto"]},
        "XGBoost": {"xgb__max_depth": [3, 6], "xgb__learning_rate": [0.1, 0.3]},
    }
    tuned, rows = {}, []
    for name, grid in grids.items():
        print(f"  tuning {name} ...")
        search = GridSearchCV(clone(models[name]), grid, cv=GroupKFold(n_splits=5),
                              scoring="f1_macro", n_jobs=-1)
        search.fit(data["X_train"], y_train, groups=data["subject_train"])
        pred = search.predict(data["X_test"])
        tuned[name] = search.best_estimator_
        rows.append({"Model": name, "Best params": search.best_params_, "CV macro-F1": search.best_score_,
                     "Test accuracy": accuracy_score(y_test, pred),
                     "Test macro-F1": f1_score(y_test, pred, average="macro")})
    results = pd.DataFrame(rows).set_index("Model").round(4)
    save_table(results, "tuning_results")
    return tuned, results


def compare_models(data, tuned, tuning_results, baseline_results, pca_results, y_test, le):
    summary = pd.DataFrame({
        "Baseline accuracy": baseline_results["Accuracy"], "PCA accuracy": pca_results["Accuracy"],
        "Tuned accuracy": tuning_results["Test accuracy"],
        "Baseline macro-F1": baseline_results["Macro F1"], "PCA macro-F1": pca_results["Macro F1"],
        "Tuned macro-F1": tuning_results["Test macro-F1"],
        "CV macro-F1 (tuned)": tuning_results["CV macro-F1"]})
    save_table(summary, "model_comparison")

    names = [data["activity_map"][c] for c in le.classes_]
    fig, axes = plt.subplots(1, 3, figsize=(20, 6))
    for ax, (name, model) in zip(axes, tuned.items()):
        ConfusionMatrixDisplay.from_predictions(
            y_test, model.predict(data["X_test"]), display_labels=names, normalize="true",
            values_format=".2f", cmap="Blues", xticks_rotation=45, colorbar=False, ax=ax)
        ax.grid(False)
        ax.set_title(name)
    fig.tight_layout()
    save_figure(fig, "confusion_matrices")
    plt.show()

    best_name = tuning_results["CV macro-F1"].idxmax()
    print("Best model by cross-validated macro-F1:", best_name)
    return summary, best_name


def explain_with_shap(data, tuned, tuning_results, le, class_name="SITTING", n_samples=500, seed=42):
    n_samples = min(n_samples, len(data["X_test"]))
    tree_models = ["Random Forest", "XGBoost"]
    name = tuning_results.loc[tree_models, "CV macro-F1"].idxmax()  # best tree model (exact, fast SHAP)
    X_s = data["X_test"].sample(n_samples, random_state=seed)
    sv = shap.TreeExplainer(tuned[name].steps[-1][1]).shap_values(X_s)
    sv = np.stack(sv, axis=-1) if isinstance(sv, list) else sv  # -> (samples, features, classes)

    classes = [data["activity_map"][c] for c in le.classes_]
    imp = pd.DataFrame(np.abs(sv).mean(axis=0), index=X_s.columns, columns=classes)
    top = imp.mean(axis=1).nlargest(15).index

    fig, axes = plt.subplots(1, 2, figsize=(18, 7))
    imp.loc[top].mean(axis=1).sort_values().plot.barh(ax=axes[0], title="Top 15 features (mean |SHAP|, all classes)")
    sns.heatmap(imp.loc[top], cmap="Blues", ax=axes[1])
    axes[1].set_title("Mean |SHAP| per activity")
    axes[1].grid(False)
    fig.tight_layout()
    save_figure(fig, "shap_importance")
    plt.show()

    if class_name not in classes:
        class_name = classes[0]
    shap.summary_plot(sv[:, :, classes.index(class_name)], X_s, max_display=15, show=False)
    plt.title(f"SHAP values for {class_name}")
    save_figure(plt.gcf(), "shap_beeswarm")
    plt.show()
    save_table(imp.loc[top], "shap_top_features")
    return name, imp


# ----------------------------------------------------------------------------------------
# 4. Saving and prediction
# ----------------------------------------------------------------------------------------
def save_model(tuned, best_name, le, data, path):
    joblib.dump({"model": tuned[best_name], "model_name": best_name, "label_encoder": le,
                 "feature_names": data["feature_names"], "activity_map": data["activity_map"]}, path)


def predict_activity(X_new, model_path=None):
    """Predict the activity (and confidence) for new rows of the 561 features."""
    bundle = joblib.load(model_path or OUTPUT_DIR / "har_model.joblib")
    if not isinstance(X_new, pd.DataFrame):  # plain array -> add the feature names
        X_new = pd.DataFrame(np.atleast_2d(X_new), columns=bundle["feature_names"])
    X_new = X_new[bundle["feature_names"]]  # same columns, same order as training
    model = bundle["model"]
    pred = bundle["label_encoder"].inverse_transform(model.predict(X_new))
    conf = model.predict_proba(X_new).max(axis=1).round(3) if hasattr(model, "predict_proba") else np.nan
    return pd.DataFrame({"Predicted activity": [bundle["activity_map"][p] for p in pred],
                         "Confidence": conf}, index=X_new.index)


# ----------------------------------------------------------------------------------------
# 5. The whole pipeline
# ----------------------------------------------------------------------------------------
def run_pipeline(zip_path, work_dir="har_run"):
    """Run every stage on a UCI-HAR zip. Outputs go to <work_dir>/outputs (and a zip of them)."""
    global OUTPUT_DIR, FIG_DIR
    OUTPUT_DIR = Path(work_dir) / "outputs"
    FIG_DIR = OUTPUT_DIR / "figures"
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    print("[1/4] Loading data")
    root = validate_dataset(unzip_data(zip_path, work_dir))
    data = check_and_name_features(load_har_files(root))
    data["activity_map"] = load_activity_map(root)
    df = build_eda_frame(data, data["activity_map"])

    print("[2/4] Exploratory analysis")
    save_table(dataset_overview(data, df), "dataset_overview")
    save_table(class_distribution(df, data["activity_map"], show=False), "activity_distribution")
    X_all, _, _ = data_quality(data, df)
    feature_visuals(data, df, X_all)
    anova_ranking(data)

    print("[3/4] Modelling (tuning is the slowest step, several minutes)")
    models, le, y_train, y_test, baseline = build_and_score_baselines(data)
    pca_results = pca_analysis(data, models, y_train, y_test)
    tuned, tuning = tune_models(data, models, y_train, y_test)
    comparison, best_name = compare_models(data, tuned, tuning, baseline, pca_results, y_test, le)
    shap_model, shap_importance = explain_with_shap(data, tuned, tuning, le)

    print("[4/4] Saving")
    model_path = OUTPUT_DIR / "har_model.joblib"
    save_model(tuned, best_name, le, data, model_path)
    zip_file = shutil.make_archive(str(Path(work_dir) / "har_outputs"), "zip", OUTPUT_DIR)

    print(f"Pipeline finished. Best model: {best_name}")
    print(f"Outputs folder: {OUTPUT_DIR.resolve()}")
    print(f"Zip of all outputs: {Path(zip_file).resolve()}")
    return {"data": data, "le": le, "best_name": best_name, "comparison": comparison,
            "baseline": baseline, "pca": pca_results, "tuning": tuning,
            "shap_importance": shap_importance, "model_path": model_path, "zip_file": zip_file}
