# This appendix file contains all of the same code within the markdown.ipynb file.
# The goal of this appendix is to run the code in a python file, rather than a notebook.

# Imports
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA


# Datasets used
player_play = pd.read_csv("data/player_play.csv")
game_tracking_2023 = pd.read_csv("data/game_tracking_2023.csv")
game_tracking_2024 = pd.read_csv("data/game_tracking_2024.csv")
game_tracking_2025 = pd.read_csv("data/game_tracking_2025.csv")
combine_results = pd.read_csv("data/combine_results.csv")
combine_tracking = pd.read_csv("data/combine_tracking.csv")
career_success = pd.read_csv("data/player_career_successes.csv")

# -------------------Data Preparation-------------------
# Filtering to only include offensive linemen
oline = combine_results.loc[
    (combine_results['combine_position'] == 'OL'),
    ['nfl_id', 'combine_weight']
]

# Convert to kg for force
oline['weight'] = oline['combine_weight'] / 2.20462

# Gather plays for all offensive linemen positions
plays = player_play.loc[
    (player_play['lined_up_position'] == 'T') |
    (player_play['lined_up_position'] == 'G') |
    (player_play['lined_up_position'] == 'C'),
    ['game_id', 'play_id', 'nfl_id', 'lined_up_position', 'pass_result']
]

# Filter all pass plays
passing = plays[plays['pass_result'].notna()]

passing = passing.drop_duplicates(
    subset=['game_id', 'play_id', 'nfl_id']
)  # make sure no duplicate values

# Filter all rush plays
rushing = plays[plays['pass_result'].isna()]

rushing = rushing.drop_duplicates(
    subset=['game_id', 'play_id', 'nfl_id']
)  # make sure no duplicate values

# Combine all game_tracking datasets
game_tracking = pd.concat(
    [game_tracking_2023, game_tracking_2024, game_tracking_2025], ignore_index=True)

# Join game_tracking to oline to filter
oline_tracking_pass = game_tracking.merge(
    oline[['nfl_id', 'weight']],
    on='nfl_id',
    how='inner'
)

oline_tracking_run = game_tracking.merge(
    oline[['nfl_id', 'weight']],
    on='nfl_id',
    how='inner'
)

# Sort by game_id, play_id, and time so all is in order
oline_tracking_pass = oline_tracking_pass.sort_values(
    ['nfl_id', 'game_id', 'play_id', 'time']
).copy()

oline_tracking_run = oline_tracking_run.sort_values(
    ['nfl_id', 'game_id', 'play_id', 'time']
).copy()

# Create row numbers for every distinct play
oline_tracking_pass['row_num'] = (
    oline_tracking_pass.groupby(['game_id', 'play_id']).cumcount()
)

# Identify when snap occurs
snap_rows_pass = (
    oline_tracking_pass[oline_tracking_pass['event'] == 'ball_snap']
    [['game_id', 'play_id', 'row_num']]
    .rename(columns={'row_num': 'snap_row'})
)

# Combine with other dataset
oline_tracking_pass = oline_tracking_pass.merge(
    snap_rows_pass,
    on=['game_id', 'play_id'],
    how='left'
)

# Repeat process for rushing
oline_tracking_run['row_num'] = (
    oline_tracking_run.groupby(['game_id', 'play_id']).cumcount()
)

snap_rows_run = (
    oline_tracking_run[oline_tracking_run['event'] == 'ball_snap']
    [['game_id', 'play_id', 'row_num']]
    .rename(columns={'row_num': 'snap_row'})
)

oline_tracking_run = oline_tracking_run.merge(
    snap_rows_run,
    on=['game_id', 'play_id'],
    how='left'
)

# Identify the first 3 seconds of every play for both datasets
first_three_pass = oline_tracking_pass[
    oline_tracking_pass['row_num'].between(
        oline_tracking_pass['snap_row'],
        oline_tracking_pass['snap_row'] + 30
    )
].copy()

first_three_run = oline_tracking_run[
    oline_tracking_run['row_num'].between(
        oline_tracking_run['snap_row'],
        oline_tracking_run['snap_row'] + 30
    )
].copy()

# Merge both datasets with ones created earlier
first_three_pass = first_three_pass.merge(
    passing[['game_id', 'play_id', 'nfl_id']],
    on=['game_id', 'play_id', 'nfl_id'],
    how='inner'
)

first_three_run = first_three_run.merge(
    rushing[['game_id', 'play_id', 'nfl_id']],
    on=['game_id', 'play_id', 'nfl_id'],
    how='inner'
)

# Visual fix to keep rows in 0-3 range rather than 0-30. Not essential to project
first_three_pass['seconds_after_snap'] = (
    first_three_pass['row_num'] - first_three_pass['snap_row']
) * 0.1

first_three_run['seconds_after_snap'] = (
    first_three_run['row_num'] - first_three_run['snap_row']
) * 0.1

# Create average_acceleration_pass with time intervals
time_groups = [1.0, 1.5, 2.0, 2.5, 3.0]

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

# Create average_acceleration_run with time intervals
time_groups = [1.0, 1.5, 2.0, 2.5, 3.0]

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

# Merge datasets again and create force statistic
average_acceleration_pass = average_acceleration_pass.merge(
    first_three_pass[['nfl_id', 'weight']].drop_duplicates('nfl_id'),
    on='nfl_id',
    how='left'
)

average_acceleration_pass['Force'] = (
    average_acceleration_pass['Average Acceleration'] *
    average_acceleration_pass['weight']
)

# Do the same for rushing plays
average_acceleration_run = average_acceleration_run.merge(
    first_three_run[['nfl_id', 'weight']].drop_duplicates('nfl_id'),
    on='nfl_id',
    how='left'
)

average_acceleration_run['Force'] = (
    average_acceleration_run['Average Acceleration'] *
    average_acceleration_run['weight']
)

# Merging combine_tracking with oline dataset
drills = combine_tracking.merge(
    oline[['nfl_id', 'weight']],
    on='nfl_id',
    how='inner'
)

# Sort these plays by time and drill
drills = drills.sort_values(
    ['event_id', 'time']
).copy()

# Find mean of acceleration
drill_average = (
    drills.groupby(['nfl_id', 'drill_name'])
    .agg(
        average_acceleration=('a', 'mean'),
        weight=('weight', 'first')
    )
    .reset_index()
)

# Use this to calculate force
drill_average['Force'] = (
    drill_average['average_acceleration'] *
    drill_average['weight']
)

# Rename drills for convenience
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

# Creating career_from_pass that determines career snaps in offense and special teams
career_from_pass = oline.merge(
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

# Combining these snaps
career_from_pass['career_combined_snaps'] = (
    career_from_pass['career_offensive_snaps'] +
    career_from_pass['career_special_teams_snaps']
)

# Creating a snaps per game
career_from_pass['career_snaps_per_game'] = (
    career_from_pass['career_combined_snaps'] /
    career_from_pass['career_games_active']
)

# Sorting dataset
career_from_pass = career_from_pass.sort_values(
    by='career_snaps_per_game',
    ascending=False
)

# Isolate players in the top third
everyday_player = career_from_pass.loc[
    career_from_pass['career_snaps_per_game'] > 49,
    'nfl_id'
].tolist()

# Determine the force generated for top third
everyday_pass = average_acceleration_pass[
    average_acceleration_pass['nfl_id'].isin(everyday_player)
].copy()

everyday_run = average_acceleration_run[
    average_acceleration_run['nfl_id'].isin(everyday_player)
].copy()

# Isolate players in the middle third
someday_player = career_from_pass.loc[
    (career_from_pass['career_snaps_per_game'] > 20) &
    (career_from_pass['career_snaps_per_game'] < 50),
    'nfl_id'
].tolist()

# Determine the force generated for middle third
someday_pass = average_acceleration_pass[
    average_acceleration_pass['nfl_id'].isin(someday_player)
].copy()

someday_run = average_acceleration_run[
    average_acceleration_run['nfl_id'].isin(someday_player)
].copy()

# Create breakdown tables for all three groups
force_stats_pass = average_acceleration_pass.groupby('Time Interval')[
    'Force'].describe()

force_stats_pass_every = everyday_pass.groupby('Time Interval')[
    'Force'].describe()

force_stats_pass_some = someday_pass.groupby('Time Interval')[
    'Force'].describe()

force_stats_run = average_acceleration_run.groupby('Time Interval')[
    'Force'].describe()

force_stats_run_every = everyday_run.groupby('Time Interval')[
    'Force'].describe()

force_stats_run_some = someday_run.groupby('Time Interval')['Force'].describe()

# -------------------PCA Model-------------------
# Creating drill_wide
drill_wide = drill_average.pivot_table(
    index='nfl_id',
    columns='drill_name',
    values='Force',
    aggfunc='mean'
)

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

# Calculate the 75th percentile of PC1
pc1_threshold = pca_scores["PC1"].quantile(0.75)

# Get players IDs
high_pc1_players = pca_scores[
    pca_scores["PC1"] >= pc1_threshold
].index.tolist()

# Isolate the force in run and pass plays for these players
top_pc1_pass = average_acceleration_pass[
    average_acceleration_pass["nfl_id"].isin(high_pc1_players)
]

top_pc1_run = average_acceleration_run[
    average_acceleration_run["nfl_id"].isin(high_pc1_players)
]

# Determine breakdowns
force_stats_pass_pc1 = top_pc1_pass.groupby('Time Interval')[
    'Force'].describe()

force_stats_run_pc1 = top_pc1_run.groupby('Time Interval')['Force'].describe()

# Same process, but now for PC2
pc2_threshold = pca_scores["PC2"].quantile(0.75)

# Get players IDs
high_pc2_players = pca_scores[
    pca_scores["PC2"] >= pc2_threshold
].index.tolist()

# Isolate the force in run and pass plays for these players
top_pc2_pass = average_acceleration_pass[
    average_acceleration_pass["nfl_id"].isin(high_pc2_players)
]

top_pc2_run = average_acceleration_run[
    average_acceleration_run["nfl_id"].isin(high_pc2_players)
]

# determine breakdowns
force_stats_pass_pc2 = top_pc2_pass.groupby('Time Interval')[
    'Force'].describe()

force_stats_run_pc2 = top_pc2_run.groupby('Time Interval')['Force'].describe()

# Showing quantity of players in PC1
# every down
pc1_everyday_overlap = set(high_pc1_players).intersection(everyday_player)
# rotational
pc1_someday_overlap = set(high_pc1_players).intersection(someday_player)
# pc1 and pc2
pc1_pc2_overlap = set(high_pc1_players).intersection(high_pc2_players)
# both and every down
pc1_pc2_everyday_overlap = pc1_pc2_overlap & set(everyday_player)
# both and rotational
pc1_pc2_someday_overlap = pc1_pc2_overlap & set(someday_player)

# Code for showing the tables
pc1_everyday_list = players.loc[
    players['nfl_id'].isin(pc1_everyday_overlap),
    ['nfl_id', 'display_name', 'draft_year',
        'nfl_position', 'draft_round', 'draft_overall_pick']
]

pc1_someday_list = players.loc[
    players['nfl_id'].isin(pc1_someday_overlap),
    ['nfl_id', 'display_name', 'draft_year',
        'nfl_position', 'draft_round', 'draft_overall_pick']
]

pc1_pc2_list = players.loc[
    players['nfl_id'].isin(pc1_pc2_overlap),
    ['nfl_id', 'display_name', 'draft_year',
        'nfl_position', 'draft_round', 'draft_overall_pick']
]

pc1_pc2_some_list = players.loc[
    players['nfl_id'].isin(pc1_pc2_someday_overlap),
    ['nfl_id', 'display_name', 'draft_year',
        'nfl_position', 'draft_round', 'draft_overall_pick']
]
