# This appendix file contains all of the same code within the markdown.ipynb file.
# The goal of this appendix is to run the code in a python file, rather than a notebook.

# ==================================================== Imports ====================================================
import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from scipy.stats import chi2_contingency

# ================================================ Dataset Creation ================================================
# Creating oline
oline = combine_results.loc[
    (combine_results['combine_position'] == 'OL'),
    ['nfl_id', 'combine_weight']
].copy()

# Converting to kg
oline['weight'] = oline['combine_weight'] / 2.20462

# Merge with players
oline = oline.merge(
    players[['nfl_id', 'display_name']],
    on='nfl_id',
    how='left'
)

# Creating drills
drills = combine_tracking.merge(
    oline[['nfl_id', 'weight']],
    on='nfl_id',
    how='inner'
)

# Sort for event_id and time
drills = drills.sort_values(
    ['event_id', 'time']
).copy()

# Creating drill_average
drill_average = (
    drills.groupby(['nfl_id', 'drill_name'])
    .agg(
        average_acceleration=('a', 'mean'),
        weight=('weight', 'first')
    )
    .reset_index()
)

# Create the force statistic
drill_average['Force'] = (
    drill_average['average_acceleration'] *
    drill_average['weight']
)

# Rename the drills
drill_average['drill_name'] = drill_average['drill_name'].replace({
    'FIVE_YARD_WAVE_DRILL_SLIDE_AND_SHUFFLE': 'Wave Drill',
    'OL_PULL_DRILL_DEEP_SHORT_PULL_LEFT': 'Pull Deep Short Left',
    'OL_PULL_DRILL_FOLD_BLOCK_RIGHT': 'Pull Fold Right',
    'OL_PULL_DRILL_LONG_PULL_RIGHT': 'Pull Long Right',
    'PASS_PRO_MIRROR_DRILL': 'Mirror Drill',
    'PASS_PRO-MIRROR_DRILL': 'Mirror Drill',
    'PASS_RUSH_DROP': 'Pass Rush Drop',
    'SCREEN_DRILL': 'Screen Drill',
    'FORTY_YARD_DASH': '40 yd dash',
    'SHORT_SHUTTLE': 'Short Shuttle',
    'THREE_CONE_DRILL': '3-Cone drill'
})

# Creating a new dataset for the boxplot
boxplot_data = drill_average[
    ~drill_average['drill_name'].isin(["3-Cone drill", "Short Shuttle"])
].copy()

# Creating drill_wide to begin the PCA setup
drill_wide = drill_average.pivot_table(
    index='nfl_id',
    columns='drill_name',
    values='Force',
    aggfunc='mean'
)

# =================================================== PCA Model ===================================================
# Dropping low participation drills
pca_data = drill_wide.drop(
    columns=["3-Cone drill", "Short Shuttle"],
    errors="ignore"
)

# Dropping low participation players
missing_counts = pca_data.isna().sum(axis=1)
players_to_remove = missing_counts[missing_counts >= 4].index
pca_data = pca_data.drop(index=players_to_remove)


# Fill remaining missing values with each drill's median
imputer = SimpleImputer(strategy="median")
pca_imputed = imputer.fit_transform(pca_data)

# Standardize the data
scaler = StandardScaler()
pca_scaled = scaler.fit_transform(pca_imputed)

# Fit PCA
pca = PCA()
pca_results = pca.fit_transform(pca_scaled)

# Store component scores
pca_scores = pd.DataFrame(
    pca_results,
    index=pca_data.index,
    columns=[f"PC{i+1}" for i in range(pca.n_components_)]
)

# Variance explained
explained_variance = pd.DataFrame({
    "Principal Component": [
        f"PC{i+1}" for i in range(pca.n_components_)
    ],
    "Variance Explained": pca.explained_variance_ratio_,
    "Cumulative Variance": pca.explained_variance_ratio_.cumsum()
})

# Create a loadings dataframe for all PC's
loadings = pd.DataFrame(
    pca.components_.T,
    index=pca_data.columns,
    columns=[f"PC{i+1}" for i in range(pca.n_components_)]
)

# ============================================ Playing Time Breakdown ============================================
# Calculate the 75th and 50th percentile of PC1
pc1_50 = pca_scores["PC1"].quantile(0.50)
pc1_75 = pca_scores["PC1"].quantile(0.75)

# Index the Top 25%
high_pc1_players = pca_scores[
    pca_scores["PC1"] >= pc1_75
].index.tolist()

# Index the 50th-75th percentile
mid_pc1_players = pca_scores[
    (pca_scores["PC1"] >= pc1_50) &
    (pca_scores["PC1"] < pc1_75)
].index.tolist()

# Index the Bottom 50%
low_pc1_players = pca_scores[
    pca_scores["PC1"] < pc1_50
].index.tolist()

# Classify into groups
pca_scores["PC1_Group"] = np.select(
    [
        pca_scores["PC1"] >= pc1_75,
        (pca_scores["PC1"] >= pc1_50) & (pca_scores["PC1"] < pc1_75),
        pca_scores["PC1"] < pc1_50
    ],
    [
        "Top 25%",
        "50th-75th Percentile",
        "Bottom 50%"
    ],
    default="Unclassified"
)

# Get nfl_id sets
everyday_ids = set(everyday_player)
someday_ids = set(someday_player)

# Define our groups again
pc1_groups = {
    "Top 25%": high_pc1_players,
    "50th-75th Percentile": mid_pc1_players,
    "Bottom 50%": low_pc1_players
}

# Build summary
results = []

for group_name, player_ids in pc1_groups.items():
    player_ids = set(player_ids)

    everyday = len(player_ids & everyday_ids)
    someday = len(player_ids & someday_ids)
    neither = len(player_ids - everyday_ids - someday_ids)

    results.append({
        "PC1 Group": group_name,
        "Every-Down Players": everyday,
        "Rotational Players": someday,
        "Low Impact Players": neither,
        "Total Players": len(player_ids)
    })

pc1_summary = pd.DataFrame(results)

# Create a contingency table
contingency_table = pc1_summary[
    ["Every-Down Players", "Rotational Players", "Low Impact Players"]
].to_numpy()

# Find values for chi-squared, p-value, and degrees of freedom
chi2, p, dof, expected = chi2_contingency(contingency_table)

# Set n and find cramers V value
n = contingency_table.sum()

cramers_v = np.sqrt(
    chi2 / (n * min(contingency_table.shape[0] - 1,
                    contingency_table.shape[1] - 1))
)

# ================================================= Player Table =================================================
