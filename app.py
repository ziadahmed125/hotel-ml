"""The web app. Run it with: streamlit run app.py

The app only loads the saved models, it never trains. Streamlit runs this file again
from top to bottom after every change on the page, so the predictions are always live.
"""
import datetime

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from src.classification.train import SEARCH_SPACES as CLF_SPACES
from src.config import ROOT, load_config
from src.data.load import load_clean
from src.features import classification as clf_feats
from src.features import regression as reg_feats
from src.regression.train import SEARCH_SPACES as REG_SPACES

TABLES = ROOT / "outputs" / "tables"
FIGURES = ROOT / "outputs" / "figures"
MONTHS = ["January", "February", "March", "April", "May", "June", "July",
          "August", "September", "October", "November", "December"]
NONE = "(none)"  # shown in the lists when the booking has no agent or company


# ---------- loading ----------
# Streamlit runs this file again after every change. "cache" keeps the models and the data
# in memory, so they are read from the disk only once.

@st.cache_resource
def load_final_model(task):
    """The saved dictionary: the whole pipeline, its name and its test scores."""
    path = ROOT / "artifacts" / f"{task}_final.joblib"
    return joblib.load(path) if path.exists() else None


@st.cache_data
def load_bookings():
    """The cleaned bookings, for the lists in the form and for the Data tab."""
    return load_clean(load_config())


# ---------- small helpers ----------

def show_table(name):
    """Show a saved result table. The app never calculates the results again."""
    path = TABLES / name
    if path.exists():
        st.dataframe(pd.read_csv(path).round(3), hide_index=True)
    else:
        st.info(f"{name} is not there yet.")


def show_figure(name, caption):
    """Show a saved figure, if it exists."""
    path = FIGURES / name
    if path.exists():
        st.image(str(path), caption=caption)


def hotel_week(date):
    """Week number as in H2.csv: weeks start on Sunday and week 1 contains January 1.

    Python's isocalendar() starts on Monday and is wrong for most of our bookings.
    """
    # Count the days from the Sunday that starts week 1, then divide by 7.
    jan1 = datetime.date(date.year, 1, 1)
    days_before_jan1 = (jan1.weekday() + 1) % 7  # days from the last Sunday to January 1
    return ((date - jan1).days + days_before_jan1) // 7 + 1


def options(df, col):
    """The values of a column in the data, the most common first."""
    return df[col].value_counts().index.tolist()


def booking_form(df):
    """Draw the form and return the booking as a table with one row.

    The choices in the lists come from the data, so the user can only choose known values.
    """
    a, b = st.columns(2)
    arrival = a.date_input("Arrival date", datetime.date(2017, 8, 1),
                           min_value=datetime.date(2015, 7, 1), max_value=datetime.date(2017, 8, 31))
    lead_time = b.number_input("Lead time (days booked before arrival)", 0, 700, 50)
    week_nights = a.number_input("Week nights", 0, 50, 2)
    weekend_nights = b.number_input("Weekend nights", 0, 20, 1)

    a, b, c = st.columns(3)
    adults = a.number_input("Adults", 0, 4, 2)
    children = b.number_input("Children", 0, 3, 0)
    babies = c.number_input("Babies", 0, 10, 0)

    a, b = st.columns(2)
    room = a.selectbox("Reserved room type", sorted(options(df, "ReservedRoomType")))
    meal = b.selectbox("Meal", options(df, "Meal"))
    segment = a.selectbox("Market segment", options(df, "MarketSegment"))
    channel = b.selectbox("Distribution channel", options(df, "DistributionChannel"))
    deposit = a.selectbox("Deposit type", options(df, "DepositType"))
    customer = b.selectbox("Customer type", options(df, "CustomerType"))
    country = a.selectbox("Country", options(df, "Country"))
    agent = b.selectbox("Travel agent number", [NONE] + options(df, "Agent"), index=1)

    with st.expander("More details"):
        company = st.selectbox("Company number", [NONE] + options(df, "Company"))
        repeated = st.checkbox("Repeated guest")
        cancelled_before = st.number_input("Previous bookings canceled", 0, 30, 0)
        kept_before = st.number_input("Previous bookings not canceled", 0, 80, 0)
        waiting_days = st.number_input("Days on the waiting list", 0, 400, 0)

    # The model needs the same columns as in the training. The user enters a date, and we make
    # the year, month, week and day from it. The two totals are calculated as in prepare().
    return pd.DataFrame([{
        "LeadTime": lead_time,
        "ArrivalDateYear": arrival.year,
        "ArrivalDateMonth": MONTHS[arrival.month - 1],
        "ArrivalDateWeekNumber": hotel_week(arrival),
        "ArrivalDateDayOfMonth": arrival.day,
        "StaysInWeekendNights": weekend_nights,
        "StaysInWeekNights": week_nights,
        "Adults": adults,
        "Children": children,
        "Babies": babies,
        "Meal": meal,
        "Country": country,
        "MarketSegment": segment,
        "DistributionChannel": channel,
        "ReservedRoomType": room,
        "DepositType": deposit,
        "CustomerType": customer,
        # np.nan, not None: the pipeline sees only np.nan as missing, and None gives a wrong price.
        "Agent": np.nan if agent == NONE else agent,
        "Company": np.nan if company == NONE else company,
        "IsRepeatedGuest": int(repeated),
        "PreviousCancellations": cancelled_before,
        "PreviousBookingsNotCanceled": kept_before,
        "DaysInWaitingList": waiting_days,
        "TotalNights": weekend_nights + week_nights,
        "TotalGuests": adults + children + babies,
    }])


# ---------- the page ----------

st.set_page_config(page_title="City Hotel ML", layout="wide")
st.title("City Hotel bookings")

# The two final models. Each file has the whole pipeline, so we can send a raw booking.
reg = load_final_model("regression")
clf = load_final_model("classification")

# The side bar shows which models are loaded, or the commands that create a missing one.
st.sidebar.header("Saved models")
for task, final in [("regression", reg), ("classification", clf)]:
    if final is not None:
        st.sidebar.success(f"{task}: {final['name']}")
    else:
        st.sidebar.error(f"{task}: missing. Create it with:")
        st.sidebar.code(f"python main.py tune --task {task} --model xgboost\n"
                        f"python main.py evaluate --task {task}")

if not (ROOT / load_config()["data"]["raw_path"]).exists():
    st.error("The data is missing. Download it, then refresh this page:")
    st.code("python main.py download")
    st.stop()
bookings = load_bookings()

predict_tab, data_tab, results_tab, tuning_tab, clustering_tab = st.tabs(
    ["Predict", "Data", "Results", "Tuning", "Clustering"])

with predict_tab:
    form_side, result_side = st.columns([3, 2])
    with form_side:
        st.subheader("The booking")
        row = booking_form(bookings)

    with result_side:
        st.subheader("Live predictions")
        if row["TotalGuests"].iloc[0] == 0 or row["TotalNights"].iloc[0] == 0:
            st.warning("Enter at least one guest and one night.")
        elif reg is None or clf is None:
            st.warning("A saved model is missing: see the commands on the left.")
        else:
            # 1. The price. The pipeline prepares the row and XGBoost predicts.
            #    predict() returns a list, and [0] takes its only value.
            adr = reg["model"].predict(row[reg_feats.NUM_COLS + reg_feats.CAT_COLS])[0]
            adr = max(float(adr), 0.0)  # a price can't be negative
            st.metric("Predicted price per night (ADR)", f"{adr:.0f}")
            scores = reg["test_scores"]
            st.caption(f"Model: {reg['name']}. On the test set: average error (MAE) "
                       f"{scores['MAE']:.1f}, R² {scores['R2']:.2f}")

            # 2. The cancellation risk. This model uses the price as an input, so the price comes
            #    first. The user can change it, because the hotel may offer another price.
            row["ADR"] = st.number_input("Price used for the cancellation risk (you can change it)",
                                         0.0, 1000.0, round(adr, 2))
            # [0, 1] = first row, second column: the probability of "canceled".
            # The limit is not 0.5. It was chosen on the validation rows for the best F1.
            risk = clf["model"].predict_proba(row[clf_feats.NUM_COLS + clf_feats.CAT_COLS])[0, 1]
            answer = "likely to cancel" if risk >= clf["threshold"] else "likely to stay"
            st.metric("Cancellation risk", f"{risk:.0%}")
            st.progress(float(risk))
            st.write(f"This booking is **{answer}** (limit: {clf['threshold']:.0%}).")
            scores = clf["test_scores"]
            st.caption(f"Model: {clf['name']}. On the test set: F1 {scores['f1']:.2f}, "
                       f"recall {scores['recall']:.2f}, ROC-AUC {scores['roc_auc']:.2f}")

with data_tab:
    a, b, c, d = st.columns(4)
    a.metric("Bookings after cleaning", f"{len(bookings):,}")
    b.metric("Columns", bookings.shape[1])
    c.metric("Average price (ADR)", f"{bookings['ADR'].mean():.1f}")
    d.metric("Canceled", f"{bookings['IsCanceled'].mean():.0%}")
    st.subheader("First rows")
    st.dataframe(bookings.head(20), hide_index=True)
    st.subheader("Missing values")
    missing = bookings.isna().sum()
    st.dataframe(missing[missing > 0].rename("missing rows"))
    st.subheader("What we found")
    show_figure("regression_adr_distribution.png", "Distribution of the price")
    show_figure("regression_adr_by_month.png", "Price by month")
    show_figure("regression_adr_by_room_and_segment.png", "Price by room type and market segment")
    show_figure("classification_cancel_rate_by_category.png", "Cancellation rate by category")
    show_figure("classification_cancel_rate_by_time.png", "Cancellation rate by time")

with results_tab:
    st.subheader("Regression (price): baseline and tuned")
    show_table("regression_results.csv")
    st.write("Final model on the test set:")
    show_table("regression_test.csv")
    show_figure("regression_final_test.png", "Final regression model on the test set")
    st.subheader("Classification (cancellation): baseline and tuned")
    show_table("classification_results.csv")
    st.write("Final model on the test set:")
    show_table("classification_test.csv")
    show_figure("classification_final_test.png", "Final classification model on the test set")
    st.subheader("PCA and LDA")
    show_table("pca_lda_comparison.csv")
    show_figure("pca_explained_variance.png", "Variance explained by the PCA components")
    show_figure("lda_projection.png", "LDA projection")

# The search spaces come directly from the training code, so the app always shows the real ones.
with tuning_tab:
    st.write("Technique: RandomizedSearchCV on the training rows. "
             "It keeps the settings with the lowest RMSE (regression) or the highest F1 (classification).")
    for title, spaces, file in [("Regression", REG_SPACES, "regression_results.csv"),
                                ("Classification", CLF_SPACES, "classification_results.csv")]:
        st.subheader(title)
        st.write("Settings we tried:")
        st.dataframe(pd.DataFrame([{"model": model, "setting": setting.replace("model__", ""),
                                    "values": ", ".join(map(str, values))}
                                   for model, space in spaces.items()
                                   for setting, values in space.items()]), hide_index=True)
        st.write("Best settings found:")
        results = pd.read_csv(TABLES / file)
        st.dataframe(results.loc[results["config"] == "tuned", ["model", "best_params"]], hide_index=True)

with clustering_tab:
    st.subheader("Comparison of the algorithms")
    files = [TABLES / f"{name}_results.csv" for name in ["kmeans", "gmm", "agglomerative", "dbscan"]]
    comparison = pd.concat([pd.read_csv(f) for f in files if f.exists()])
    st.dataframe(comparison[["algorithm", "config", "params", "k", "silhouette", "davies_bouldin",
                             "noise_pct"]].round(3), hide_index=True)
    st.caption("K-Means and GMM use all the bookings. Agglomerative and DBSCAN use a sample of 5,000, "
               "so their scores are not directly comparable.")
    st.subheader("K-Means: the booking types")
    show_table("kmeans_profile.csv")
    show_figure("kmeans_optimized.png", "K-Means clusters")
    st.subheader("Gaussian Mixture")
    show_table("gmm_profile.csv")
    show_figure("gmm_optimized.png", "GMM clusters")
    show_figure("gmm_bic.png", "Choosing the number of components with BIC")
    st.subheader("Hierarchical clustering")
    show_figure("hierarchical_dendrogram.png", "Dendrogram")
    show_figure("hierarchical_pca.png", "Agglomerative clusters in 2D")
    st.subheader("DBSCAN")
    show_figure("dbscan_k_distance.png", "Choosing eps")
    show_figure("dbscan_pca.png", "DBSCAN clusters in 2D")
