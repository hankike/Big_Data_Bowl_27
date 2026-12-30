# This appendix file contains all of the same code within the markdown.ipynb file.
# The goal of this appendix is to run the code in a python file, rather than a notebook.

# ==================================================== Imports ====================================================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.cm as cm
import seaborn as sns
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from scipy.stats import chi2_contingency

# ===================================================== Data =====================================================
player_play = pd.read_csv("data/player_play.csv")
game_tracking_2023 = pd.read_csv("data/game_tracking_2023.csv")
game_tracking_2024 = pd.read_csv("data/game_tracking_2024.csv")
game_tracking_2025 = pd.read_csv("data/game_tracking_2025.csv")
combine_results = pd.read_csv("data/combine_results.csv")
combine_tracking = pd.read_csv("data/combine_tracking.csv")
players = pd.read_csv("data/players.csv")
career_success = pd.read_csv("data/player_career_successes.csv")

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

# Sort for nfl_id, event_id, and time
drills = drills.sort_values(
    ['nfl_id', 'event_id', 'time']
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
# Finding career snaps per game
career_snaps_game = oline.merge(
    career_success[
        [
            'nfl_id',
            'career_offensive_snaps',
            'career_special_teams_snaps',
            'career_games_active',
            'career_games_started'
        ]
    ],
    on='nfl_id',
    how='left'
)

# Calculate total snaps for players
career_snaps_game['career_combined_snaps'] = (
    career_snaps_game['career_offensive_snaps'] +
    career_snaps_game['career_special_teams_snaps']
)

# Calculate snaps per game
career_snaps_game['career_snaps_per_game'] = (
    career_snaps_game['career_combined_snaps'] /
    career_snaps_game['career_games_active']
).fillna(0)

# Sort this dataset
snaps_sorted = (
    career_snaps_game['career_snaps_per_game']
    .sort_values()
    .reset_index(drop=True)
)

# Reshape the dataset
snaps_reshape = snaps_sorted.values.reshape(-1, 1)

# Calculate kmeans
kmeans = KMeans(
    n_clusters=3,
    random_state=42,
    n_init=10
)

# Define clusters
clusters = kmeans.fit_predict(snaps_reshape)

# Apply clusters to this dataframe
cluster_df = pd.DataFrame({
    'Snaps Per Game': snaps_sorted,
    'Cluster': clusters
})

# Separate everyday players
everyday_player = career_snaps_game.loc[
    career_snaps_game['career_snaps_per_game'] >= 49,
    'nfl_id'
].tolist()

# Separate rotational players
someday_player = career_snaps_game.loc[
    (career_snaps_game['career_snaps_per_game'] > 17) &
    (career_snaps_game['career_snaps_per_game'] < 49),
    'nfl_id'
].tolist()

# Separate low impact players
low_impact = career_snaps_game.loc[
    career_snaps_game['career_snaps_per_game'] <= 17,
    'nfl_id'
].tolist()

# ============================================== PC1 Breakdown ==============================================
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
# Create plays to isolate every play including an offensive lineman
plays = player_play.loc[
    (player_play['lined_up_position'] == 'T') |
    (player_play['lined_up_position'] == 'G') |
    (player_play['lined_up_position'] == 'C'),
    ['game_id', 'play_id', 'nfl_id', 'lined_up_position', 'pass_result']
]

# Isolate passing plays and drop duplicates
passing = plays[plays['pass_result'].notna()]

passing = passing.drop_duplicates(
    subset=['game_id', 'play_id', 'nfl_id']
)

# Repeat for rushing plays
rushing = plays[plays['pass_result'].isna()]

rushing = rushing.drop_duplicates(
    subset=['game_id', 'play_id', 'nfl_id']
)

# Combining all game tracking data
game_tracking = pd.concat(
    [game_tracking_2023, game_tracking_2024, game_tracking_2025], ignore_index=True)

# Merge game tracking with our oline dataset
oline_tracking_pass = game_tracking.merge(
    oline[['nfl_id', 'weight']],
    on='nfl_id',
    how='inner'
)

# Sort every play by player, game, play, and time
oline_tracking_pass = oline_tracking_pass.sort_values(
    ['nfl_id', 'game_id', 'play_id', 'time']
).copy()

# With each row tracked, group the game_id, play_id, and nfl_id with a new column
oline_tracking_pass['row_num'] = (
    oline_tracking_pass.groupby(
        ['game_id', 'play_id', 'nfl_id']
    ).cumcount()
)

# Identify when the snap occurs in this new row and rename it
snap_rows_pass = (
    oline_tracking_pass[oline_tracking_pass['event'] == 'ball_snap']
    [['game_id', 'play_id', 'nfl_id', 'row_num']]
    .rename(columns={'row_num': 'snap_row'})
)

# Merge our snap rows into the tracking dataset
oline_tracking_pass = oline_tracking_pass.merge(
    snap_rows_pass,
    on=['game_id', 'play_id', 'nfl_id'],
    how='left'
)

# Repeat the same process for run plays
# Merge game tracking with our oline dataset
oline_tracking_run = game_tracking.merge(
    oline[['nfl_id', 'weight']],
    on='nfl_id',
    how='inner'
)

# Sort every play by player, game, play, and time
oline_tracking_run = oline_tracking_run.sort_values(
    ['nfl_id', 'game_id', 'play_id', 'time']
).copy()

# With each row tracked, group the game_id, play_id, and nfl_id with a new column
oline_tracking_run['row_num'] = (
    oline_tracking_run.groupby(
        ['game_id', 'play_id', 'nfl_id']
    ).cumcount()
)

# Identify when the snap occurs in this new row and rename it
snap_rows_run = (
    oline_tracking_run[oline_tracking_run['event'] == 'ball_snap']
    [['game_id', 'play_id', 'nfl_id', 'row_num']]
    .rename(columns={'row_num': 'snap_row'})
)

# Merge our snap rows into the tracking dataset
oline_tracking_run = oline_tracking_run.merge(
    snap_rows_run,
    on=['game_id', 'play_id', 'nfl_id'],
    how='left'
)

# From the snap_row identified, isolate the next 30 rows following the snap
first_three_pass = oline_tracking_pass[
    oline_tracking_pass['row_num'].between(
        oline_tracking_pass['snap_row'],
        oline_tracking_pass['snap_row'] + 30
    )
].copy()

# Merge this with our passing dataset
first_three_pass = first_three_pass.merge(
    passing[['game_id', 'play_id', 'nfl_id']],
    on=['game_id', 'play_id', 'nfl_id'],
    how='inner'
)

# Rename for aesthetic purposes
first_three_pass['seconds_after_snap'] = (
    first_three_pass['row_num'] - first_three_pass['snap_row']
) * 0.1

# Again, repeat for run plays
# From the snap_row identified, isolate the next 30 rows following the snap
first_three_run = oline_tracking_run[
    oline_tracking_run['row_num'].between(
        oline_tracking_run['snap_row'],
        oline_tracking_run['snap_row'] + 30
    )
].copy()

# Merge this with our rushing dataset
first_three_run = first_three_run.merge(
    rushing[['game_id', 'play_id', 'nfl_id']],
    on=['game_id', 'play_id', 'nfl_id'],
    how='inner'
)

# Rename for aesthetic purposes
first_three_run['seconds_after_snap'] = (
    first_three_run['row_num'] - first_three_run['snap_row']
) * 0.1

# Create time groups for the intervals used
time_groups = [1.0, 1.5, 2.0, 2.5, 3.0]

# Create average acceleration by finding average instantaneous acceleration within time groups
average_acceleration = []

for nfl_id, player_data in first_three_pass.groupby('nfl_id'):

    for seconds in time_groups:

        group = player_data[
            player_data['seconds_after_snap'] <= seconds
        ]

        average_acceleration.append({
            'nfl_id': nfl_id,
            'Time Interval': f'0.0 - {seconds}',
            'Average Acceleration': group['a'].mean()
        })

average_acceleration_pass = pd.DataFrame(average_acceleration)

# Merge this average acceleration with our dataset for passing
average_acceleration_pass = average_acceleration_pass.merge(
    first_three_pass[['nfl_id', 'weight']].drop_duplicates('nfl_id'),
    on='nfl_id',
    how='left'
)

# Calculate Force
average_acceleration_pass['Force'] = (
    average_acceleration_pass['Average Acceleration'] *
    average_acceleration_pass['weight']
)

# Repeat for run plays
# Time groups will be used from before for rushing as well
# Create average acceleration by finding average instantaneous acceleration within time groups
average_acceleration = []

for nfl_id, player_data in first_three_run.groupby('nfl_id'):

    for seconds in time_groups:

        group = player_data[
            player_data['seconds_after_snap'] <= seconds
        ]

        average_acceleration.append({
            'nfl_id': nfl_id,
            'Time Interval': f'0.0 - {seconds}',
            'Average Acceleration': group['a'].mean()
        })

average_acceleration_run = pd.DataFrame(average_acceleration)

# Merge this average acceleration with our dataset for rushing
average_acceleration_run = average_acceleration_run.merge(
    first_three_run[['nfl_id', 'weight']].drop_duplicates('nfl_id'),
    on='nfl_id',
    how='left'
)

# Calculate Force
average_acceleration_run['Force'] = (
    average_acceleration_run['Average Acceleration'] *
    average_acceleration_run['weight']
)

# =================================================== Analysis ===================================================
# Creating a subset for each of the PC1 groups established earlier
top25_pass = average_acceleration_pass[
    average_acceleration_pass['nfl_id'].isin(high_pc1_players)
].copy()

mid50_75_pass = average_acceleration_pass[
    average_acceleration_pass['nfl_id'].isin(mid_pc1_players)
].copy()

bottom50_pass = average_acceleration_pass[
    average_acceleration_pass['nfl_id'].isin(low_pc1_players)
].copy()

# Creating new subsets for these groups using descriptive stats
force_stats_pass_top25 = top25_pass.groupby('Time Interval')[
    'Force'].describe()

force_stats_pass_mid50_75 = mid50_75_pass.groupby('Time Interval')[
    'Force'].describe()

force_stats_pass_bottom50 = bottom50_pass.groupby('Time Interval')[
    'Force'].describe()

# Creating a count for the group sizes
n_top25 = top25_pass.groupby('Time Interval')['Force'].count()
n_mid50_75 = mid50_75_pass.groupby('Time Interval')['Force'].count()
n_bottom50 = bottom50_pass.groupby('Time Interval')['Force'].count()

# Repeating the same process for run plays
# Creating a subset for each of the PC1 groups established earlier
top25_run = average_acceleration_run[
    average_acceleration_run['nfl_id'].isin(pc1_groups['Top 25%'])
].copy()

mid50_75_run = average_acceleration_run[
    average_acceleration_run['nfl_id'].isin(pc1_groups['50th-75th Percentile'])
].copy()

bottom50_run = average_acceleration_run[
    average_acceleration_run['nfl_id'].isin(pc1_groups['Bottom 50%'])
].copy()

# Creating new subsets for these groups using descriptive stats
force_stats_run_top25 = top25_run.groupby('Time Interval')[
    'Force'].describe()

force_stats_run_mid50_75 = mid50_75_run.groupby('Time Interval')[
    'Force'].describe()

force_stats_run_bottom50 = bottom50_run.groupby('Time Interval')[
    'Force'].describe()

# =================================================== Tables ===================================================
# Creating table for top 25% of PC1 scorers
pc1_t25_percentile_players = players.loc[
    players['nfl_id'].isin(high_pc1_players),
    ['nfl_id', 'display_name', 'draft_year',
        'nfl_position', 'draft_round', 'draft_overall_pick']
]

# Creating a table for every-down players
full_everyday_players = players.loc[
    players['nfl_id'].isin(everyday_ids),
    ['nfl_id', 'display_name', 'draft_year',
        'nfl_position', 'draft_round', 'draft_overall_pick']
]

# Round count for top 25% of PC1 scorers
round_count_pc1 = pc1_t25_percentile_players['draft_round'].value_counts(
    dropna=False)

# Round count for every-down players
round_count_every = full_everyday_players['draft_round'].value_counts()

# Adding conditions from the play count grouping
conditions = [
    pc1_t25_percentile_players['nfl_id'].isin(everyday_player),
    pc1_t25_percentile_players['nfl_id'].isin(someday_player),
    pc1_t25_percentile_players['nfl_id'].isin(low_impact)
]

# Making them choices
choices = [
    'Every-Down Player',
    'Rotational Player',
    'Low Impact Player'
]

# Combining
pc1_t25_percentile_players['snap_group'] = np.select(
    conditions,
    choices,
    default='Unclassified'
)

# Merge with career snaps
pc1_t25_percentile_players = pc1_t25_percentile_players.merge(
    career_snaps_game[['nfl_id', 'career_snaps_per_game']],
    on='nfl_id',
    how='left'
)

# Round career snaps
pc1_t25_percentile_players['career_snaps_per_game'] = (
    pc1_t25_percentile_players['career_snaps_per_game'].round(2)
)

# Sort by career snaps
pc1_t25_percentile_players = pc1_t25_percentile_players.sort_values(
    by='career_snaps_per_game',
    ascending=False
).reset_index(drop=True)
