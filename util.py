import pandas as pd
import numpy as np

# datasets used
player_play = pd.read_csv("data/player_play.csv")
game_tracking_2023 = pd.read_csv("data/game_tracking_2023.csv")
game_tracking_2024 = pd.read_csv("data/game_tracking_2024.csv")
game_tracking_2025 = pd.read_csv("data/game_tracking_2025.csv")
combine_results = pd.read_csv("data/combine_results.csv")
combine_tracking = pd.read_csv("data/combine_tracking.csv")
players = pd.read_csv("data/players.csv")
career_success = pd.read_csv("data/player_career_successes.csv")

# Creating oline
oline = combine_results.loc[
    (combine_results['combine_position'] == 'OL'),
    ['nfl_id', 'combine_weight']
].copy()

oline['weight'] = oline['combine_weight'] / 2.20462  # Convert to kg

oline = oline.merge(
    players[['nfl_id', 'display_name']],
    on='nfl_id',
    how='left'
)

# Creating drills
drills = combine_tracking.merge(
    oline[['nfl_id', 'weight', 'display_name']],
    on='nfl_id',
    how='inner'
)

drills = drills.sort_values(
    ['event_id', 'time']
).copy()

# Creating drill_average
drill_average = (
    drills.groupby(['nfl_id', 'display_name', 'drill_name'])
    .agg(
        average_acceleration=('a', 'mean'),
        weight=('weight', 'first')
    )
    .reset_index()
)

drill_average['Force'] = (
    drill_average['average_acceleration'] *
    drill_average['weight']
)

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

drill_classes = {
    '3-Cone drill': 'athletic',
    '40 yd dash': 'athletic',
    'Short Shuttle': 'athletic',

    'Mirror Drill': 'pass',
    'Wave Drill': 'pass',
    'Screen Drill': 'pass',
    'Pass Rush Drop': 'pass',

    'Pull Deep Short Left': 'rush',
    'Pull Fold Right': 'rush',
    'Pull Long Right': 'rush'
}

drill_average['drill_class'] = (
    drill_average['drill_name'].map(drill_classes)
)

# Creating plays and then rushing and passing
plays = player_play.loc[
    (player_play['lined_up_position'] == 'T') |
    (player_play['lined_up_position'] == 'G') |
    (player_play['lined_up_position'] == 'C'),
    ['game_id', 'play_id', 'nfl_id', 'lined_up_position', 'pass_result']
]

rushing = plays[plays['pass_result'].isna()]

passing = plays[plays['pass_result'].notna()]

passing = passing.drop_duplicates(
    subset=['game_id', 'play_id', 'nfl_id']
)  # Make sure no duplicate values

rushing = rushing.drop_duplicates(
    subset=['game_id', 'play_id', 'nfl_id']
)  # Make sure no duplicate values

# Combining all of our game tracking data
game_tracking = pd.concat(
    [game_tracking_2023, game_tracking_2024, game_tracking_2025], ignore_index=True)

# Creating oline tracking for pass plays
oline_tracking_pass = game_tracking.merge(
    oline[['nfl_id', 'weight']],
    on='nfl_id',
    how='inner'
)

oline_tracking_pass = oline_tracking_pass.sort_values(
    ['game_id', 'play_id', 'time']
).copy()

oline_tracking_pass['row_num'] = (
    oline_tracking_pass.groupby(['game_id', 'play_id']).cumcount()
)

# identify when snap occurs
snap_rows_pass = (
    oline_tracking_pass[oline_tracking_pass['event'] == 'ball_snap']
    [['game_id', 'play_id', 'row_num']]
    .rename(columns={'row_num': 'snap_row'})
)

oline_tracking_pass = oline_tracking_pass.merge(
    snap_rows_pass,
    on=['game_id', 'play_id'],
    how='left'
)

# Creating oline tracking for rush plays
oline_tracking_run = game_tracking.merge(
    oline[['nfl_id', 'weight']],
    on='nfl_id',
    how='inner'
)

oline_tracking_run = oline_tracking_run.sort_values(
    ['game_id', 'play_id', 'time']
).copy()

oline_tracking_run['row_num'] = (
    oline_tracking_run.groupby(['game_id', 'play_id']).cumcount()
)

# identify when snap occurs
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

# Locating first three seconds of the play for pass plays
first_three_pass = oline_tracking_pass[
    oline_tracking_pass['row_num'].between(
        oline_tracking_pass['snap_row'],
        oline_tracking_pass['snap_row'] + 30
    )
].copy()

first_three_pass = first_three_pass.merge(
    passing[['game_id', 'play_id', 'nfl_id']],
    on=['game_id', 'play_id', 'nfl_id'],
    how='inner'
)

first_three_pass['seconds_after_snap'] = (
    first_three_pass['row_num'] - first_three_pass['snap_row']
) * 0.1

# Locating first three seconds of the play for rush plays
first_three_run = oline_tracking_run[
    oline_tracking_run['row_num'].between(
        oline_tracking_run['snap_row'],
        oline_tracking_run['snap_row'] + 30
    )
].copy()

first_three_run = first_three_run.merge(
    rushing[['game_id', 'play_id', 'nfl_id']],
    on=['game_id', 'play_id', 'nfl_id'],
    how='inner'
)

first_three_run['seconds_after_snap'] = (
    first_three_run['row_num'] - first_three_run['snap_row']
) * 0.1

# Creating average acceleration for pass plays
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

average_acceleration_pass = average_acceleration_pass.merge(
    first_three_pass[['nfl_id', 'weight']].drop_duplicates('nfl_id'),
    on='nfl_id',
    how='left'
)

average_acceleration_pass['Force'] = (
    average_acceleration_pass['Average Acceleration'] *
    average_acceleration_pass['weight']
)

# Creating average acceleration for rush plays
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

average_acceleration_run = average_acceleration_run.merge(
    first_three_run[['nfl_id', 'weight']].drop_duplicates('nfl_id'),
    on='nfl_id',
    how='left'
)

average_acceleration_run['Force'] = (
    average_acceleration_run['Average Acceleration'] *
    average_acceleration_run['weight']
)
