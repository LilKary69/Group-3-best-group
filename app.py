import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
import seaborn as sns

# Page configuration
st.set_page_config(
    page_title="Myocardial Infarction Analysis",
    page_icon="❤️",
    layout="wide"
)



# Title
st.title("Myocardial Infarction Analysis")
st.caption("MAI3002 - Phase 2 | Group 3")

# Introduction
st.header("Introduction")
st.write(
    "This project investigates myocardial infarction "
    "using data from the Framingham Heart Study."
)

# Load the Framingham dataset
@st.cache_data
def load_data():
    data = pd.read_csv(
        "https://raw.githubusercontent.com/LUCE-Blockchain/Databases-for-teaching/refs/heads/main/Framingham%20Dataset.csv"
    )
    return data

data = load_data()

# Check whether the dataset loaded successfully
st.header("Dataset overview")
st.write("Number of observations:", data.shape[0])
st.write("Number of variables:", data.shape[1])



# Select relevant variables

cat = [
    "PREVCHD",
    "SEX",
    "CURSMOKE",
    "educ",
    "DIABETES",
    "PREVSTRK",
    "PREVHYP",
    "CVD",
    "ANYCHD",
    "STROKE",
    "HYPERTEN",
    "PERIOD",
    "DEATH"
]

num = [
    "AGE",
    "SYSBP",
    "DIABP",
    "CIGPDAY",
    "TOTCHOL",
    "HEARTRTE"
]

target = ["PREVMI"]

selected_vars = cat + num + target

dataset = data[["RANDID"] + selected_vars].copy()

st.write("Number of selected variables:", len(selected_vars))



# Handle missing data
patients_with_na = data.loc[
    data[selected_vars].isna().any(axis=1),
    "RANDID"
].unique()

dataset = data.loc[
    ~data["RANDID"].isin(patients_with_na),
    ["RANDID"] + selected_vars
].copy()

# Display data cleaning results
st.header("Data cleaning")
st.subheader("Missing values")

st.write(
    "Patients with missing values in any selected variable "
    "were excluded from the dataset."
)

st.write("Original patients:", data["RANDID"].nunique())
st.write("Excluded patients:", len(patients_with_na))
st.write("Remaining patients:", dataset["RANDID"].nunique())
st.write("Remaining observations:", dataset.shape[0])
st.write("Remaining missing values:", dataset.isna().sum().sum())



# Check for erroneous data
st.subheader("Erroneous data")

total_patients = data["RANDID"].nunique()

impossible_zero_vars = ["AGE", "SYSBP", "DIABP", "TOTCHOL", "HEARTRTE", "GLUCOSE", 'HDLC','LDLC']

zero_patients = ((data[impossible_zero_vars] == 0).groupby(data["RANDID"]).any().sum())

zero_percentage = (zero_patients / total_patients) * 100

zero_summary = pd.DataFrame(
    {
        "Patients with Impossible Zeros": zero_patients,
        "Percentage of Patients (%)": zero_percentage,
    }
)

st.dataframe(zero_summary)

dataset['SEX'] = dataset['SEX'].replace({1: 1, 2: 0})
st.write(dataset['SEX'].value_counts())

X = dataset[['PREVCHD','SEX','AGE','SYSBP','DIABP','CURSMOKE','educ','CIGPDAY','TOTCHOL','DIABETES','HEARTRTE','PREVSTRK','PREVHYP','CVD','ANYCHD','STROKE','HYPERTEN']]
y = dataset['PREVMI']


# Outlier detection
st.subheader("Outlier detection")

def is_outlier(s, k=1.5):
    q1, q3 = s.quantile([0.25, 0.75])
    iqr = q3 - q1
    return (s < q1 - k * iqr) | (s > q3 + k * iqr)

rows = []

for period, grp in dataset.groupby("PERIOD"):
    for col in num:
        out = grp[is_outlier(grp[col])]
        rows.append({
            "PERIOD": period,
            "feature": col,
            "n_outliers": len(out),
            "PREVMI=0": (out["PREVMI"] == 0).sum(),
            "PREVMI=1": (out["PREVMI"] == 1).sum()
        })

outlier_summary = pd.DataFrame(rows).set_index(
    ["PERIOD", "feature"]
)

st.write(
    "Outliers were identified using the 1.5 × IQR "
    "method for each numerical variable and "
    "examination period separately."
)

st.dataframe(outlier_summary)



# Data description
st.header("Data description")

period1 = dataset[dataset["PERIOD"] == 1]
period2 = dataset[dataset["PERIOD"] == 2]
period3 = dataset[dataset["PERIOD"] == 3]

st.write(len(period1), len(period2), len(period3))

st.subheader("Period 1")
st.dataframe(period1[num].describe())

st.subheader("Period 2")
st.dataframe(period2[num].describe())

st.subheader("Period 3")
st.dataframe(period3[num].describe())
st.subheader("Smoking and education")

st.dataframe(dataset.groupby(["PERIOD","PREVMI", "educ"])["CIGPDAY"].agg(["min", "max", "mean", "std", "count"]))

group_cols = ["PERIOD", "PREVMI", "educ"]

smokers = dataset[dataset["CURSMOKE"] == 1]          # current smokers only

smoking_summary = pd.DataFrame({
    "n patients": dataset.groupby(group_cols).size(),
    "% smokers": dataset.groupby(group_cols)["CURSMOKE"].mean() * 100,
    "n smokers": dataset.groupby(group_cols)["CURSMOKE"].sum(),
    "% mortality": dataset.groupby(group_cols)["DEATH"].mean() * 100,
    "mean cig/day (smokers)": smokers.groupby(group_cols)["CIGPDAY"].mean(),
    "std (smokers)": smokers.groupby(group_cols)["CIGPDAY"].std(),
})

st.dataframe(smoking_summary.round(1))

st.subheader("Smoking intensity")

clean_df = dataset.dropna(subset=["PERIOD", "educ", "CIGPDAY"]).copy()

clean_df["CIG_GROUP"] = pd.cut(
    clean_df["CIGPDAY"],
    bins=[-1, 0, 10, 20, 90],
    labels=["Non-smoker", "1-10 / day", "11-20 / day", "21+ / day"]
)

group_cols = ["PERIOD", "educ", "CIG_GROUP"]
smokers = clean_df[clean_df["CURSMOKE"] == 1]

smoking_summary = pd.DataFrame({
    "n patients": clean_df.groupby(group_cols, observed=False).size(),
    #"% smokers": clean_df.groupby(group_cols, observed=False)["CURSMOKE"].mean() * 100,
    #"n smokers": clean_df.groupby(group_cols, observed=False)["CURSMOKE"].sum(),
    "% prevMI": clean_df.groupby(group_cols, observed=False)["PREVMI"].mean() * 100,
    "% mortality": clean_df.groupby(group_cols, observed=False)["DEATH"].mean() * 100,
    "mean cig/day (smokers)": smokers.groupby(group_cols, observed=False)["CIGPDAY"].mean(),
    "std (smokers)": smokers.groupby(group_cols, observed=False)["CIGPDAY"].std(),
})

st.dataframe(smoking_summary.round(1))

st.subheader("Mortality and CHD among smokers")

cols = ["CURSMOKE", "CIGPDAY", "educ", "DEATH", "PREVCHD", "AGE", "SEX"]
df = dataset[cols].copy()

# Smokers only, with known education and cigarette count
smokers = df[df["CIGPDAY"] > 0].dropna(subset=["educ", "CIGPDAY"]).copy()

# Bin cigarettes per day
smokers["CIG_GROUP"] = pd.cut(
    smokers["CIGPDAY"],
    bins=[0, 10, 20, 90],
    labels=["1-10 / day", "11-20 / day", "21+ / day"]
)

# Labels
educ_labels = {1: "0-11 yrs", 2: "HS/GED", 3: "College", 4: "Uni"}
smokers["EDUC_LABEL"] = pd.Categorical(
    smokers["educ"].map(educ_labels),
    categories=list(educ_labels.values()),
    ordered=True
)

# Summary
summary = (
    smokers.groupby(["CIG_GROUP", "EDUC_LABEL"], observed=True)
    .agg(n=("DEATH", "size"),
         death_rate=("DEATH", "mean"),
         chd_rate=("PREVCHD", "mean"))
    .round(3)
    .reset_index()
)
st.dataframe(summary)

# Choose one of the original smoking plots
outcome = st.selectbox("Smoking and education outcome", ["DEATH", "PREVCHD"], format_func=lambda x: {"DEATH": "Mortality", "PREVCHD": "CHD prevalence"}[x])
g = sns.catplot(data=smokers, x="EDUC_LABEL", y=outcome, col="CIG_GROUP", kind="bar", errorbar=("ci", 95), height=4, aspect=0.9)
g.set_axis_labels("Education", "Proportion who died" if outcome == "DEATH" else "Proportion with CHD")
g.set_titles("{col_name}")
g.fig.suptitle("Mortality by education among smokers" if outcome == "DEATH" else "CHD prevalence by education among smokers", y=1.05)
st.pyplot(g.fig)
plt.close(g.fig)

st.header("Bar charts for categorical variables")
# label for value 0 and value 1 of each categorical variable
categories = {
    'PREVCHD':  ['no CHD prevalence', 'CHD prevalence'],
    'CURSMOKE': ['not current smoker', 'current smoker'],
    'DIABETES': ['no diabetes', 'diabetes'],
    'PREVSTRK': ['no stroke prevalence', 'stroke prevalence'],
    'PREVHYP':  ['no hypertension prevalence', 'hypertension prevalence'],
    'CVD':      ['no CVD', 'CVD'],
    'ANYCHD':   ['no CHD', 'CHD'],
    'STROKE':   ['no stroke', 'stroke'],
    'HYPERTEN': ['no hypertension', 'hypertension'],
}

def select_period_data(period, df):
    '''Takes period (1, 2, 3 or 'all') and df as input.
    Returns the rows in df belonging to that period.'''
    if period == 'all':
        return df
    return df.loc[df['PERIOD'] == period, ]


def plot_bar(variable, period, show_percent, df):
    '''Draws a bar chart of the variable for the chosen period(s).'''

    # 1. decide which periods to draw: 'compare' draws 3 charts next to each other
    if period == 'compare':
        periods = [1, 2, 3]
    else:
        periods = [period]

    # 2. one chart (axis) per period
    fig, axes = plt.subplots(1, len(periods), figsize=(5 * len(periods), 4),
                             sharey=True, squeeze=False)

    for ax, p in zip(axes[0], periods):
        # 3. select the data and count the 0s and 1s
        data_p = select_period_data(p, df)
        counts = data_p[variable].value_counts().reindex([0, 1], fill_value=0)

        # 4. percentages instead of counts?
        if show_percent:
            counts = counts / counts.sum() * 100

        # 5. draw the bars (green = absent, red = present)
        ax.bar(categories[variable], counts.values, color=['#10B981', '#B91C1C'])
        ax.set_title(f'Period {p}' if p != 'all' else 'All periods')
        ax.set_ylabel('Percent' if show_percent else 'Count')

    fig.suptitle(variable)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
period_labels = {"compare": "Compare 1 / 2 / 3", 1: "Period 1", 2: "Period 2", 3: "Period 3", "all": "All periods"}
category_labels = dict(zip(categories, ["Prevalent CHD", "Current smoker", "Diabetes", "Prevalent stroke", "Prevalent hypertension", "CVD", "Any CHD", "Stroke", "Hypertension"]))
variable = st.selectbox("Category", list(categories), format_func=category_labels.get)
period = st.selectbox("Period", list(period_labels), format_func=period_labels.get, key="bar_period")
show_percent = st.checkbox("Show percent")
plot_bar(variable, period, show_percent, dataset)

extra = st.selectbox("Additional categorical plots", ["Sex distribution", "MI prevalence by sex", "Education distribution"])
if extra == 'Sex distribution':
    periods = {1: period1, 2: period2, 3: period3}

    fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=True)

    for ax, (p, df) in zip(axes, periods.items()):
        counts = (
            df["SEX"]
            .value_counts()
            .rename(index={1: "male", 0: "female"})
            .reindex(["male", "female"])
        )
        counts.plot(kind="bar", color=["#6EC9FF", "#FFB3C7"], ax=ax)
        ax.set_title(f"Period {p}")
        ax.set_xlabel("")
        ax.set_ylabel("Count")
        ax.tick_params(axis="x", rotation=0)

    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
elif extra == 'MI prevalence by sex':
    target = "PREVMI"
    sex_colors = {"Male": "#6EC9FF", "Female": "#FFB3C7"}

    periods = {1: period1, 2: period2, 3: period3}

    fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharey=True)

    for ax, (p, df) in zip(axes, periods.items()):
        d = df.copy()

        d["SEX_label"] = d["SEX"].map({0: "Female", 1: "Male"})
        d["MI_label"] = d[target].map({0: "no MI", 1: "MI"})

        comp = (
            pd.crosstab(
                d["MI_label"], d["SEX_label"], normalize="index"
            ) * 100
        ).reindex(
            index=["no MI", "MI"],
            columns=["Male", "Female"],
            fill_value=0
        ).fillna(0)

        comp.plot(
            kind="bar",
            stacked=True,
            ax=ax,
            legend=False,
            color=[sex_colors[c] for c in comp.columns],
            edgecolor="white"
        )

        for c in ax.containers:
            ax.bar_label(
                c, fmt="%.1f%%",
                label_type="center", color="white"
            )

        counts = d["MI_label"].value_counts()

        ax.set_xticklabels(
            [f"{lbl}\n(n={counts.get(lbl, 0)})" for lbl in comp.index],
            rotation=0
        )

        ax.set_title(f"Period {p}")
        ax.set_xlabel("")
        ax.set_ylabel("% of group" if ax is axes[0] else "")

    from matplotlib.patches import Patch

    handles = [
        Patch(color=sex_colors[s])
        for s in ["Male", "Female"]
    ]

    fig.legend(
        handles[::-1],
        ["Female", "Male"],
        loc="upper right"
    )

    fig.suptitle("Sex distribution by MI status")
    plt.tight_layout(rect=[0, 0, 1, 0.90])

    st.pyplot(fig)
    plt.close(fig)
elif extra == 'Education distribution':
    periods = {1: period1, 2: period2, 3: period3}

    column = "educ"

    labels = {
        1: "0-11 years",
        2: "highschool/GED",
        3: "College (Vocational)",
        4: "University",
    }
    colors = ["#D1E8E2", "#7AB8B6", "#34829E", "#1B4F72"]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=True)

    for ax, (p, df) in zip(axes, periods.items()):
        counts = (
            df[column]
            .value_counts()
            .rename(index=labels)
            .reindex(list(labels.values()), fill_value=0)
        )
        counts.plot(kind="bar", color=colors, ax=ax)
        ax.set_title(f"Period {p}")
        ax.set_xlabel("education level")
        ax.set_ylabel("count")
        ax.tick_params(axis="x", rotation=20)

    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

st.header("Histograms for numerical variables")
def plot_hist(variable, period, bins, split_mi, density, df):
    '''Draws a histogram of the variable for the chosen period(s).'''

    # 1. decide which periods to draw
    if period == 'compare':
        periods = [1, 2, 3]
    else:
        periods = [period]

    fig, axes = plt.subplots(1, len(periods), figsize=(5 * len(periods), 4),
                             sharex=True, sharey=True, squeeze=False)

    # 2. the same bin edges for every chart
    lowest = df[variable].min()
    highest = df[variable].max()
    bin_edges = [lowest + (highest - lowest) * i / bins for i in range(bins + 1)]

    for ax, p in zip(axes[0], periods):
        data_p = select_period_data(p, df)

        if split_mi:
            # 3a. one histogram per group: no MI (blue) and MI (red)
            no_mi = data_p.loc[data_p['PREVMI'] == 0, variable]
            mi = data_p.loc[data_p['PREVMI'] == 1, variable]
            ax.hist(no_mi, bins=bin_edges, density=density, histtype='step',
                    color='#0F4392', label=f'no MI (n={len(no_mi)})')
            ax.hist(mi, bins=bin_edges, density=density, histtype='step',
                    color='#FF4949', label=f'MI (n={len(mi)})')
            ax.legend()
        else:
            # 3b. one histogram for everybody
            ax.hist(data_p[variable], bins=bin_edges, density=density,
                    histtype='step', color='#34829E')

        ax.set_title(f'Period {p}' if p != 'all' else 'All periods')
        ax.set_xlabel(variable)
        ax.set_ylabel('Density' if density else 'Count')

    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
num_labels = {"AGE": "Age", "CIGPDAY": "Cigarettes per day", "TOTCHOL": "Total cholesterol", "SYSBP": "Systolic BP", "DIABP": "Diastolic BP", "HEARTRTE": "Heart rate"}
variable = st.selectbox("Numerical variable", list(num_labels), format_func=num_labels.get)
period = st.selectbox("Period", ["all", "compare", 1, 2, 3], format_func=period_labels.get, key="hist_period")
bins = st.slider("Bins", 5, 60, 20)
split_mi = st.checkbox("Split by MI", value=True)
density = st.checkbox("Density", value=True)
plot_hist(variable, period, bins, split_mi, density, dataset)

st.header("Boxplots for numerical variables")
num_cols = [c for c in dataset.select_dtypes(include="number").columns.drop(["RANDID"], errors="ignore") if dataset[c].nunique() > 10]
col = st.selectbox("Boxplot variable", num_cols)
fig, ax = plt.subplots(figsize=(7, 4))
sns.boxplot(data=dataset, x="PERIOD", y=col, hue="PERIOD", palette="Accent", legend=False, ax=ax)
ax.set_title(col)
st.pyplot(fig)
plt.close(fig)

st.header("Correlation heatmap")
# Explicitly use the final cleaned dataset rather than a reused loop variable.
corr = dataset[num].corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
fig, ax = plt.subplots(figsize=(12, 10))
sns.heatmap(corr, cmap="coolwarm", cbar_kws={"shrink": .5}, mask=mask, ax=ax)
st.pyplot(fig)
plt.close(fig)

st.header("Final tuned Random Forest")
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix, ConfusionMatrixDisplay, RocCurveDisplay, roc_auc_score

@st.cache_resource
def train_final_model(X, y, groups):
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    train_idx, test_idx = next(sgkf.split(X, y, groups=groups))
    X_rf = X.drop(columns=["PREVCHD", "CVD", "ANYCHD"])
    train_X_rf, test_X_rf = X_rf.iloc[train_idx], X_rf.iloc[test_idx]
    train_y, test_y = y.iloc[train_idx], y.iloc[test_idx]
    model = RandomForestClassifier(n_estimators=300, max_depth=5, class_weight="balanced", random_state=0, min_samples_leaf=1)
    model.fit(train_X_rf, train_y)
    return model, train_X_rf, test_X_rf, train_y, test_y

model, train_X_rf, test_X_rf, train_y, test_y = train_final_model(X, y, dataset["RANDID"])
prediction = model.predict(test_X_rf)
proba = model.predict_proba(test_X_rf)[:, 1]
st.write("Accuracy:", accuracy_score(test_y, prediction))
st.dataframe(pd.DataFrame(classification_report(test_y, prediction, output_dict=True)).T)
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
ConfusionMatrixDisplay(confusion_matrix(test_y, prediction, normalize="true"), display_labels=["no MI", "MI"]).plot(ax=axes[0], colorbar=False)
RocCurveDisplay.from_predictions(test_y, proba, ax=axes[1])
plt.tight_layout()
st.pyplot(fig)
plt.close(fig)

rf_importance = pd.Series(model.feature_importances_, index=train_X_rf.columns).sort_values()
fig, ax = plt.subplots(figsize=(8, 5))
rf_importance.plot.barh(color="steelblue", ax=ax)
ax.set_title("Random forest feature importance")
ax.set_xlabel("Mean decrease in impurity")
plt.tight_layout()
st.pyplot(fig)
plt.close(fig)


# Interactive MI prediction

st.subheader("Interactive MI prediction")

st.write("Enter patient characteristics to obtain a prediction from the final tuned Random Forest model.")

col1, col2 = st.columns(2)

with col1:
    sex = st.selectbox("Sex", ["Female", "Male"])
    age = st.number_input("Age", min_value=0, value=50)
    sysbp = st.number_input("Systolic blood pressure", min_value=0.0, value=120.0)
    diabp = st.number_input("Diastolic blood pressure", min_value=0.0, value=80.0)
    cursmoke = st.selectbox("Current smoker", ["No", "Yes"])
    educ = st.selectbox("Education", ["0-11 years", "HS/GED", "College", "University"])
    cigpday = st.number_input("Cigarettes per day", min_value=0, value=0)

with col2:
    totchol = st.number_input("Total cholesterol", min_value=0.0, value=200.0)
    diabetes = st.selectbox("Diabetes", ["No", "Yes"])
    heartrte = st.number_input("Heart rate", min_value=0.0, value=75.0)
    prevstrk = st.selectbox("Previous stroke", ["No", "Yes"])
    prevhyp = st.selectbox("Previous hypertension", ["No", "Yes"])
    stroke = st.selectbox("Stroke", ["No", "Yes"])
    hyperten = st.selectbox("Hypertension", ["No", "Yes"])

# Encode categorical variables
sex_mapping = {"Female": 0, "Male": 1}

educ_mapping = {
    "0-11 years": 1,
    "HS/GED": 2,
    "College": 3,
    "University": 4
}

binary_mapping = {"No": 0, "Yes": 1}

# Create a DataFrame containing the manually entered values
patient_data = pd.DataFrame({
    "SEX": [sex_mapping[sex]],
    "AGE": [age],
    "SYSBP": [sysbp],
    "DIABP": [diabp],
    "CURSMOKE": [binary_mapping[cursmoke]],
    "educ": [educ_mapping[educ]],
    "CIGPDAY": [cigpday],
    "TOTCHOL": [totchol],
    "DIABETES": [binary_mapping[diabetes]],
    "HEARTRTE": [heartrte],
    "PREVSTRK": [binary_mapping[prevstrk]],
    "PREVHYP": [binary_mapping[prevhyp]],
    "STROKE": [binary_mapping[stroke]],
    "HYPERTEN": [binary_mapping[hyperten]]
})

# Ensure the features are in the same order as during training
patient_data = patient_data[train_X_rf.columns]

# Obtain prediction from the final trained Random Forest
patient_prediction = model.predict(patient_data)[0]
patient_probability = model.predict_proba(patient_data)[0, 1]

st.subheader("Prediction result")

st.metric(
    "Predicted probability of prevalent MI",
    f"{patient_probability:.2%}"
)

st.write(
    "Predicted class:",
    "MI" if patient_prediction == 1 else "No MI"
)

st.caption("This is only an educational model demonstration. Not intended for clinical use.")
