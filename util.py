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
