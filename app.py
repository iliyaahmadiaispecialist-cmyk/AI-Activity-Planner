from pathlib import Path
import json
import warnings

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore")

# ============================================================
# 1. PAGE CONFIGURATION AND PROJECT PATHS
# ============================================================

st.set_page_config(
    page_title="AI Activity Planner",
    page_icon="🌍",
    layout="wide",
)

BASE_DIR = Path(__file__).resolve().parent
ARTIFACT_DIR = BASE_DIR / "artifacts"
MODEL_PATH = ARTIFACT_DIR / "activity_planner_model.joblib"
METADATA_PATH = ARTIFACT_DIR / "model_metadata.json"

TARGET = "observed_chosen"
DROP_COLUMNS = [
    "request_id",
    "activity_tags",
    "interest_fit",
    "nature_fit",
    "group_fit",
    "budget_fit",
    "overall_match_score",
]

REQUIRED_DATA_COLUMNS = [
    "city",
    "country",
    "num_people",
    "total_budget_usd",
    "primary_interest",
    "nature_affinity",
    "weekend",
    "weather",
    "activity",
    "setting",
    "duration_hours",
    "base_cost_per_person_usd",
    TARGET,
]

# ============================================================
# 2. LOAD PROJECT DATA
# ============================================================

def find_dataset_path() -> Path:
    """Find the dataset in the project folder, including browser-renamed copies."""
    preferred = BASE_DIR / "activity_planner_dataset.csv"
    if preferred.exists():
        return preferred

    candidates = sorted(BASE_DIR.glob("activity_planner_dataset*.csv"))
    if candidates:
        return candidates[0]

    raise FileNotFoundError(
        "Dataset not found. Put activity_planner_dataset.csv "
        "in the same folder as app.py."
    )


@st.cache_data(show_spinner=False)
def load_dataset(dataset_path: str) -> pd.DataFrame:
    data = pd.read_csv(dataset_path)

    missing = [column for column in REQUIRED_DATA_COLUMNS if column not in data.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")

    if data.empty:
        raise ValueError("The dataset is empty.")

    if data[TARGET].isna().any():
        raise ValueError(f"Target column '{TARGET}' contains missing values.")

    target_values = set(data[TARGET].dropna().unique())
    if not target_values.issubset({0, 1}):
        raise ValueError(f"'{TARGET}' must contain only 0 and 1.")

    return data.drop_duplicates().reset_index(drop=True)


def prepare_features(data: pd.DataFrame):
    """Recreate the exact feature-selection logic used in the training notebook."""
    X = data.drop(
        columns=[column for column in DROP_COLUMNS + [TARGET] if column in data.columns]
    ).copy()

    constant_columns = [
        column for column in X.columns
        if X[column].nunique(dropna=False) <= 1
    ]
    if constant_columns:
        X = X.drop(columns=constant_columns)

    y = data[TARGET].astype(int)
    if y.nunique() < 2:
        raise ValueError("The target must contain both classes (0 and 1).")

    return X, y, constant_columns


# ============================================================
# 3. MACHINE-LEARNING PIPELINE
#    Uses the same three algorithms and CV model selection
#    defined in the supplied Jupyter notebook.
# ============================================================

def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    numeric_features = X.select_dtypes(include=["number"]).columns.tolist()
    categorical_features = X.select_dtypes(
        include=["object", "category", "bool"]
    ).columns.tolist()

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_features),
            ("cat", categorical_pipeline, categorical_features),
        ],
        remainder="drop",
    )


def train_model(data: pd.DataFrame):
    """Train and persist the best notebook-style model if no artifact exists."""
    X, y, constant_columns = prepare_features(data)

    if y.value_counts().min() < 5:
        raise ValueError(
            "At least 5 examples from each target class are required "
            "for the notebook's 5-fold cross-validation."
        )

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )

    preprocessor = build_preprocessor(X)

    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=3000,
            class_weight="balanced",
            random_state=42,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=400,
            max_depth=None,
            min_samples_split=4,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        ),
        "Extra Trees": ExtraTreesClassifier(
            n_estimators=400,
            min_samples_split=4,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        ),
    }

    pipelines = {
        name: Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("model", estimator),
            ]
        )
        for name, estimator in models.items()
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_rows = []

    for name, pipeline in pipelines.items():
        scores = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring={
                "accuracy": "accuracy",
                "precision": "precision",
                "recall": "recall",
                "f1": "f1",
                "roc_auc": "roc_auc",
            },
            n_jobs=-1,
            error_score="raise",
        )

        cv_rows.append(
            {
                "model": name,
                "roc_auc_mean": float(scores["test_roc_auc"].mean()),
                "roc_auc_std": float(scores["test_roc_auc"].std()),
            }
        )

    cv_results = pd.DataFrame(cv_rows).sort_values(
        "roc_auc_mean", ascending=False
    )
    best_model_name = str(cv_results.iloc[0]["model"])
    best_pipeline = pipelines[best_model_name]
    best_pipeline.fit(X_train, y_train)

    # Save the selected, genuinely trained sklearn pipeline.
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipeline, MODEL_PATH)

    metadata = {
        "target": TARGET,
        "selected_model": best_model_name,
        "input_features": X.columns.tolist(),
        "dropped_columns": DROP_COLUMNS + constant_columns,
        "cross_validation": cv_results.to_dict(orient="records"),
        "training_rows": int(len(X_train)),
        "testing_rows": int(len(X_test)),
    }
    METADATA_PATH.write_text(
        json.dumps(metadata, indent=4, ensure_ascii=False),
        encoding="utf-8",
    )

    return best_pipeline, metadata, X.columns.tolist(), True


@st.cache_resource(show_spinner="Preparing the Machine Learning model...")
def load_or_train_model(dataset_path: str, model_path: str, metadata_path: str):
    data = pd.read_csv(dataset_path)
    model_file = Path(model_path)
    metadata_file = Path(metadata_path)

    if model_file.exists():
        loaded_model = joblib.load(model_file)
        metadata = {}
        if metadata_file.exists():
            metadata = json.loads(metadata_file.read_text(encoding="utf-8"))

        features = metadata.get("input_features")
        if not features:
            features = list(getattr(loaded_model, "feature_names_in_", []))

        if not features:
            # Last-resort compatibility for older sklearn artifacts.
            features, _, _ = prepare_features(data)

        return loaded_model, metadata, list(features), False

    trained_model, metadata, features, trained_now = train_model(data)
    return trained_model, metadata, features, trained_now


# ============================================================
# 4. UI STYLING
# ============================================================

st.markdown(
    """
    <style>
    .stApp {
        background-color: #0e1117;
    }
    h1, h2, h3 {
        color: white;
    }
    div.stButton > button {
        background-color: #00c896;
        color: black;
        font-weight: bold;
        border-radius: 10px;
        height: 45px;
        width: 100%;
        border: none;
    }
    div.stButton > button:hover {
        background-color: #00e0aa;
        color: black;
        border: none;
    }
    .activity-card {
        background-color: #1c2333;
        border: 1px solid #30394d;
        border-radius: 14px;
        padding: 20px;
        margin-bottom: 15px;
    }
    .muted {
        color: #9ca3af;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ============================================================
# 5. LOAD DATA AND MODEL SAFELY
# ============================================================

st.markdown(
    "<h1 style='text-align:center;'>🌍 AI ACTIVITY PLANNER</h1>",
    unsafe_allow_html=True,
)
st.markdown(
    "<p style='text-align:center;color:#9ca3af;'>"
    "Discover personalized activities powered by Machine Learning."
    "</p>",
    unsafe_allow_html=True,
)
st.divider()

try:
    DATA_PATH = find_dataset_path()
    df = load_dataset(str(DATA_PATH))
    X, y, constant_columns = prepare_features(df)

    model, metadata, model_features, trained_now = load_or_train_model(
        str(DATA_PATH),
        str(MODEL_PATH),
        str(METADATA_PATH),
    )

    missing_features = [column for column in model_features if column not in X.columns]
    if missing_features:
        raise ValueError(
            "The model expects features that are not in the current dataset: "
            f"{missing_features}. Use the matching training dataset/model."
        )

    # Use exactly the same feature order that the model saw during training.
    X = X[model_features].copy()

except Exception as error:
    st.error(f"Project loading error: {error}")
    st.info(
        "Check that the dataset is in the same folder as app.py and that "
        "the model artifact belongs to this dataset."
    )
    st.stop()

if trained_now:
    st.success(
        f"Machine Learning model trained successfully: "
        f"{metadata.get('selected_model', 'Selected model')}. "
        "The model and metadata have been saved in the artifacts folder."
    )
elif metadata.get("selected_model"):
    st.caption(f"Loaded model: {metadata['selected_model']}")

# ============================================================
# 6. ACTIVITY CATALOG
# ============================================================

catalog_columns = [
    "activity",
    "setting",
    "duration_hours",
    "base_cost_per_person_usd",
]
activity_catalog = (
    df[catalog_columns]
    .dropna(subset=["activity", "base_cost_per_person_usd"])
    .drop_duplicates()
    .reset_index(drop=True)
)

if activity_catalog.empty:
    st.error("No activities were found in the Activity Catalog.")
    st.stop()

# ============================================================
# 7. SIDEBAR INPUTS
# ============================================================

st.sidebar.title("Your Preferences")

known_cities = sorted(df["city"].dropna().astype(str).unique().tolist())
default_city = "Baku" if "Baku" in known_cities else known_cities[0]

city = st.sidebar.text_input("City", value=default_city).strip()
if not city:
    city = default_city

num_people = int(
    st.sidebar.number_input(
        "Number of People",
        min_value=1,
        max_value=20,
        value=3,
        step=1,
    )
)

total_budget = float(
    st.sidebar.number_input(
        "Total Budget (USD)",
        min_value=1.0,
        max_value=100000.0,
        value=100.0,
        step=10.0,
    )
)

interest_options = sorted(
    df["primary_interest"].dropna().astype(str).unique().tolist()
)
nature_options = sorted(
    df["nature_affinity"].dropna().astype(str).unique().tolist()
)
weather_options = sorted(
    df["weather"].dropna().astype(str).unique().tolist()
)

primary_interest = st.sidebar.selectbox(
    "Primary Interest",
    interest_options,
    index=interest_options.index("adventure")
    if "adventure" in interest_options else 0,
)
nature_affinity = st.sidebar.selectbox(
    "Nature Preference",
    nature_options,
    index=nature_options.index("medium")
    if "medium" in nature_options else 0,
)
weekend_label = st.sidebar.selectbox("Day Type", ["Weekend", "Weekday"])
weather = st.sidebar.selectbox(
    "Weather",
    weather_options,
    index=weather_options.index("sunny") if "sunny" in weather_options else 0,
)

st.sidebar.divider()
find_button = st.sidebar.button("🚀 Find Activities", type="primary")

# ============================================================
# 8. DASHBOARD OVERVIEW
# ============================================================

col1, col2, col3 = st.columns(3)
col1.metric("👥 People", num_people)
col2.metric("💰 Budget", f"${total_budget:,.2f}")
col3.metric("📍 City", city)
st.divider()

# ============================================================
# 9. RECOMMENDATION ENGINE
#    All recommendation variables are created and used inside
#    this button block to prevent NameError / scope problems.
# ============================================================

if find_button:
    try:
        # Build the user profile from an actual dataset row so every
        # expected feature starts with a valid value and correct dtype.
        profile = X.iloc[0].copy()

        # If the requested city exists in the dataset, use its most
        # common country. Otherwise use the dataset's most common country.
        city_rows = df[df["city"].astype(str).str.casefold() == city.casefold()]
        if not city_rows.empty:
            selected_country = str(city_rows["country"].mode().iloc[0])
        else:
            selected_country = str(df["country"].mode().iloc[0])

        user_values = {
            "city": city,
            "country": selected_country,
            "num_people": num_people,
            "total_budget_usd": total_budget,
            "primary_interest": primary_interest,
            "nature_affinity": nature_affinity,
            "weekend": 1 if weekend_label == "Weekend" else 0,
            "weather": weather,
        }

        for feature, value in user_values.items():
            if feature in profile.index:
                profile.loc[feature] = value

        # One candidate is generated for every activity in the catalog.
        candidates = pd.DataFrame(
            [profile.to_dict().copy() for _ in range(len(activity_catalog))]
        ).reset_index(drop=True)

        for column in catalog_columns:
            candidates[column] = activity_catalog[column].to_numpy()

        # Recalculate cost features for this user's group and budget.
        candidates["budget_per_person_usd"] = total_budget / num_people
        candidates["estimated_total_cost_usd"] = (
            candidates["base_cost_per_person_usd"].astype(float) * num_people
        )
        candidates["budget_remaining_usd"] = (
            total_budget - candidates["estimated_total_cost_usd"]
        )

        # Budget filtering is based on total group cost.
        affordable = candidates[
            candidates["estimated_total_cost_usd"] <= total_budget
        ].copy()

        if affordable.empty:
            st.warning(
                "No activities fit this total budget. Try increasing the budget "
                "or reducing the number of people."
            )
        else:
            # Keep model input columns in the exact training order.
            prediction_input = affordable[model_features].copy()

            if not hasattr(model, "predict_proba"):
                raise AttributeError(
                    "The loaded model does not support predict_proba(). "
                    "Please use the sklearn pipeline generated by the project notebook."
                )

            probabilities = model.predict_proba(prediction_input)[:, 1]
            affordable["recommendation_score"] = np.asarray(probabilities, dtype=float)

            # Highest predicted probability first, one row per activity.
            recommendations = (
                affordable.sort_values(
                    by="recommendation_score",
                    ascending=False,
                    kind="mergesort",
                )
                .drop_duplicates(subset=["activity"])
                .head(10)
                .reset_index(drop=True)
            )

            if recommendations.empty:
                st.info(
                    "No recommendations are available. Try changing your "
                    "preferences or increasing your budget."
                )
            else:
                st.success(f"{len(recommendations)} recommendations found!")

                st.subheader("📊 Recommendation Summary")
                metric1, metric2, metric3 = st.columns(3)
                metric1.metric("Affordable Options", len(affordable))
                metric2.metric("Top Recommendations", len(recommendations))
                metric3.metric(
                    "Average Match Score",
                    f"{recommendations['recommendation_score'].mean():.1%}",
                )

                total_avg_cost = recommendations["estimated_total_cost_usd"].mean()
                st.caption(
                    f"Average estimated group cost among the top recommendations: "
                    f"${total_avg_cost:,.2f}"
                )
                st.divider()

                # Recommendation cards
                st.subheader("🏆 Top Recommended Activities")
                for _, row in recommendations.iterrows():
                    st.markdown(
                        f"""
                        <div class="activity-card">
                            <h3>⭐ {row['activity']}</h3>
                            <p>📍 Setting: {row['setting']}</p>
                            <p>⏱ Duration: {float(row['duration_hours']):.1f} hours</p>
                            <p>💵 Per Person: ${float(row['base_cost_per_person_usd']):,.2f}</p>
                            <p>💰 Total Cost: ${float(row['estimated_total_cost_usd']):,.2f}</p>
                            <p>🟢 Remaining Budget: ${float(row['budget_remaining_usd']):,.2f}</p>
                            <h3>AI Match Score: {float(row['recommendation_score']):.1%}</h3>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                # Recommendation chart
                st.divider()
                st.subheader("📈 Recommendation Scores")
                chart = recommendations[
                    ["activity", "recommendation_score"]
                ].set_index("activity")
                st.bar_chart(chart, use_container_width=True)

                # CSV download
                csv_bytes = recommendations.to_csv(index=False).encode("utf-8-sig")
                st.download_button(
                    label="⬇️ Download Recommendations",
                    data=csv_bytes,
                    file_name="activity_recommendations.csv",
                    mime="text/csv",
                )

    except Exception as error:
        st.error(f"Recommendation error: {error}")
        st.info(
            "The app loaded, but the recommendation process could not complete. "
            "Check that the saved model and dataset come from the same training run."
        )
else:
    st.info("Set your preferences in the sidebar, then click **Find Activities**.")

# ============================================================
# 10. FOOTER
# ============================================================

st.divider()
st.markdown(
    "<p style='text-align:center;color:#777;'>"
    "AI Activity Planner | Machine Learning Project"
    "</p>",
    unsafe_allow_html=True,
)
