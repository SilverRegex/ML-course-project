# Cell 0
# This Python 3 environment comes with many helpful analytics libraries installed
# It is defined by the kaggle/python Docker image: https://github.com/kaggle/docker-python
# For example, here's several helpful packages to load

import numpy as np # linear algebra
import pandas as pd # data processing, CSV file I/O (e.g. pd.read_csv)

# Input data files are available in the read-only "../input/" directory
# For example, running this (by clicking run or pressing Shift+Enter) will list all files under the input directory

import os
for dirname, _, filenames in os.walk('/kaggle/input'):
    for filename in filenames:
        print(os.path.join(dirname, filename))

# You can write up to 20GB to the current directory (/kaggle/working/) that gets preserved as output when you create a version using "Save & Run All" 
# You can also write temporary files to /kaggle/temp/, but they won't be saved outside of the current session

# Cell 1
INPUT_WEEK_1_PATH = '/kaggle/input/nfl-big-data-bowl-2026-prediction/train/input_2023_w01.csv'
OUTPUT_WEEK_1_PATH = '/kaggle/input/nfl-big-data-bowl-2026-prediction/train/output_2023_w01.csv'

# Cell 3
# imports

import pandas as pd
import matplotlib.pyplot as plt

# Cell 4
input_week_1 = pd.read_csv(INPUT_WEEK_1_PATH)
output_week_1 = pd.read_csv(OUTPUT_WEEK_1_PATH)

# Cell 5
input_week_1.head()

# Cell 6
input_week_1.describe()

# Cell 7
input_week_1.info()

# Cell 8
players_to_predict = input_week_1[input_week_1['player_to_predict']==True].reset_index(drop=True)
players_to_predict

# Cell 9
# CROSS - CHECKING THE NUMBER OF PLAYERS TO PREDICT IN THE INPUT DATASET
print("Players in the input data set to predict: ",len(players_to_predict.nfl_id.unique()))
print("Player that are predicted in the output data set: " ,len(output_week_1.nfl_id.unique()))

# Cell 10
# CHECKING TO BE PREDICTED PLAYER ROLES
players_to_predict.player_role.value_counts()

# Cell 11
plt.scatter(
    int(input_week_1.describe()['x']['mean']),
    int(input_week_1.describe()['y']['mean']),
    color='blue',
    s=100
    )
plt.scatter(
    int(input_week_1.describe()['ball_land_x']['mean']),
    int(input_week_1.describe()['ball_land_y']['mean']),
    color='red',
    s=10
    )
plt.xlim(0,125)
plt.ylim(0,54)
plt.show()

# Cell 12
import matplotlib.pyplot as plt
import numpy as np

# Sample player position
x, y = 50, 30  # example coordinates

# Your mean angles in degrees
dir_angle = 177.926268
o_angle = 181.198227

# Convert to standard matplotlib angles
dir_std = (90 - dir_angle) % 360
o_std = (90 - o_angle) % 360

# Convert to radians
dir_rad = np.deg2rad(dir_std)
o_rad = np.deg2rad(o_std)

# Arrow length
arrow_length = 5

# Calculate components
dir_dx = arrow_length * np.cos(dir_rad)
dir_dy = arrow_length * np.sin(dir_rad)
o_dx = arrow_length * np.cos(o_rad)
o_dy = arrow_length * np.sin(o_rad)

# Plot player position
plt.scatter(x, y, color='blue', label='Player')

# Plot direction arrow in red
plt.arrow(x, y, dir_dx, dir_dy, color='red', head_width=1, label='Direction')

# Plot orientation arrow in green
plt.arrow(x, y, o_dx, o_dy, color='green', head_width=1, label='Orientation')

plt.xlim(0, 120)
plt.ylim(0, 54)
plt.legend()
plt.title('Player Direction (red) and Orientation (green)')
plt.xlabel('X (yards)')
plt.ylabel('Y (yards)')
plt.show()


# Cell 13
# COUNT OF ALL PLAYERS IN THEIR RESPECTIVE POSITION
input_week_1.player_role.value_counts()

# Cell 14
# COUNT OF PLAYERS TO BE PREDICTED 
input_week_1.player_to_predict.value_counts()

# Cell 15
# CATEGORY OF PEOPLE WRT PREDICTION
input_week_1.groupby(['player_role', 'player_to_predict']).size()

# Cell 17
def check_player_orientation_and_direction(data,nfl_id):
    
    player_id = nfl_id
    df = data[data['nfl_id'] == player_id].sort_values('frame_id')
    
    # Extract direction and orientation as series
    df['dir_std'] = (90 - df['dir']) % 360
    df['o_std'] = (90 - df['o']) % 360

    # Convert to radians
    df['dir_rad'] = np.deg2rad(df['dir_std'])
    df['o_rad'] = np.deg2rad(df['o_std'])

    arrow_length = 4 # smaller for many arrows

    df['dir_dx'] = arrow_length * np.cos(df['dir_rad'])
    df['dir_dy'] = arrow_length * np.sin(df['dir_rad'])
    df['o_dx'] = arrow_length * np.cos(df['o_rad'])
    df['o_dy'] = arrow_length * np.sin(df['o_rad'])

    plt.figure(figsize=(12, 6))
    
    # Direction arrows in red
    plt.quiver(df['x'], df['y'], df['dir_dx'], df['dir_dy'],
               color='red', angles='xy', scale_units='xy', scale=1, label='Direction')
    
    # Orientation arrows in green
    plt.quiver(df['x'], df['y'], df['o_dx'], df['o_dy'],
               color='green', angles='xy', scale_units='xy', scale=1, label='Orientation')

    # Scatter all players
    plt.scatter(df['x'], df['y'], color='blue', s=5, label='Players')

    # plot the yard lines
    yard_lines = list(df['absolute_yardline_number'].unique())
    plt.vlines(x=yard_lines,ymin=0,ymax=54,colors='gray',linestyles='--',linewidth=1,label='Yard line')

    # plot the endzone
    end_zones = [11,109]
    plt.vlines(x=end_zones,ymin=0,ymax=54,colors='red',linestyles='-',linewidth=1,label='End Zone')
    
    plt.xlim(0, 120)
    plt.ylim(0, 54)
    plt.title(f'Player ID: {nfl_id} | {df["player_name"].unique()[0]} | {df["player_role"].unique()[0]}')
    plt.xlabel('X (yards)')
    plt.ylabel('Y (yards)')
    plt.legend()
    # plt.grid(True)
    plt.show()


# Cell 18
check_player_orientation_and_direction(input_week_1,42489)

# Cell 19
check_player_orientation_and_direction(input_week_1,46137)

# Cell 20
check_player_orientation_and_direction(input_week_1,43290)

# Cell 21
check_player_orientation_and_direction(input_week_1,53541)

# Cell 23
import seaborn as sns
fig, ax = plt.subplots(figsize=(15, 8))
sns.heatmap(input_week_1.select_dtypes(['int64', 'float64']).corr(), annot=True, cmap='crest', ax=ax)

# Cell 25
input_week_1.play_direction.value_counts()

# Cell 26
input_week_1.num_frames_output.value_counts()

# Cell 27
input_week_1.absolute_yardline_number.describe()

# Cell 29
def check_player_orientation_and_direction_group(data, nfl_id, ax):
    
    df = data[data['nfl_id'] == nfl_id].sort_values('frame_id').copy()
    
    # Extract direction and orientation
    df['dir_std'] = (90 - df['dir']) % 360
    df['o_std']  = (90 - df['o'])  % 360
    df['dir_rad'] = np.deg2rad(df['dir_std'])
    df['o_rad']  = np.deg2rad(df['o_std'])

    arrow_length = 4
    
    df['dir_dx'] = arrow_length * np.cos(df['dir_rad'])
    df['dir_dy'] = arrow_length * np.sin(df['dir_rad'])
    df['o_dx']   = arrow_length * np.cos(df['o_rad'])
    df['o_dy']   = arrow_length * np.sin(df['o_rad'])

    ax.quiver(
        df['x'], df['y'], df['dir_dx'], df['dir_dy'],
        color='red', angles='xy', scale_units='xy', scale=1, label='Direction'
    )

    ax.quiver(
        df['x'], df['y'], df['o_dx'], df['o_dy'],
        color='green', angles='xy', scale_units='xy', scale=1, label='Orientation'
    )

    ax.scatter(df['x'], df['y'], color='blue', s=5, label='Player positions')

    # Yard line list
    yard_lines = sorted(df['absolute_yardline_number'].unique().tolist())

    ax.vlines(yard_lines, ymin=0, ymax=54, color='gray', linestyle='--', linewidth=1)

    # Endzones at known field coordinates
    end_zones = [11, 109]
    ax.vlines(end_zones, ymin=0, ymax=54, color='red', linewidth=1)

    ax.set_xlim(0, 120)
    ax.set_ylim(0, 54)

    ax.set_title(f"ID {nfl_id} | {df['player_name'].iloc[0]} | {df['player_role'].iloc[0]}")
    ax.set_xlabel('X (yards)')
    ax.set_ylabel('Y (yards)')
    ax.legend(loc='upper right')


# Cell 30
PLAYER_IDS = [42489, 46137, 43290, 53541, 54527]

fig, axes = plt.subplots(len(PLAYER_IDS), 1, figsize=(12, 24), sharex=True)

for ax, pid in zip(axes, PLAYER_IDS):
    check_player_orientation_and_direction_group(input_week_1, pid, ax)

plt.tight_layout()
plt.show()

# Cell 31
input_week_1.play_direction.value_counts()

# Cell 32
import matplotlib.pyplot as plt
import numpy as np

def check_player_orientation_by_play_direction(data, nfl_id):
    df = data[data['nfl_id'] == nfl_id].sort_values('frame_id').copy()
    
    # Compute direction and orientation vectors
    df['dir_std'] = (90 - df['dir']) % 360
    df['o_std'] = (90 - df['o']) % 360
    df['dir_rad'] = np.deg2rad(df['dir_std'])
    df['o_rad'] = np.deg2rad(df['o_std'])
    
    arrow_length = 4
    df['dir_dx'] = arrow_length * np.cos(df['dir_rad'])
    df['dir_dy'] = arrow_length * np.sin(df['dir_rad'])
    df['o_dx'] = arrow_length * np.cos(df['o_rad'])
    df['o_dy'] = arrow_length * np.sin(df['o_rad'])

    # Create subplots: left=right plays, right=left plays
    fig, axes = plt.subplots(1, 2, figsize=(18, 6), sharey=True)
    directions = ['right', 'left']

    for ax, play_dir in zip(axes, directions):
        df_dir = df[df['play_direction'] == play_dir]

        # Direction arrows
        ax.quiver(df_dir['x'], df_dir['y'], df_dir['dir_dx'], df_dir['dir_dy'],
                  color='red', angles='xy', scale_units='xy', scale=1, label='Direction')
        # Orientation arrows
        ax.quiver(df_dir['x'], df_dir['y'], df_dir['o_dx'], df_dir['o_dy'],
                  color='green', angles='xy', scale_units='xy', scale=1, label='Orientation')
        # Player points
        ax.scatter(df_dir['x'], df_dir['y'], color='blue', s=5, label='Player')

        # Yard lines
        yard_lines = sorted(df['absolute_yardline_number'].unique())
        ax.vlines(x=yard_lines, ymin=0, ymax=54, colors='gray', linestyles='--', linewidth=1)

        # Endzones
        end_zones = [11, 109]
        ax.vlines(x=end_zones, ymin=0, ymax=54, colors='red', linestyles='-', linewidth=1)

        ax.set_xlim(0, 120)
        ax.set_ylim(0, 54)
        ax.set_title(f'Play direction: {play_dir}')
        ax.set_xlabel('X (yards)')
        ax.set_ylabel('Y (yards)')

    fig.suptitle(f'Player ID: {nfl_id} | {df["player_name"].unique()[0]} | {df["player_role"].unique()[0]}', fontsize=16)
    plt.legend()
    plt.show()

# Cell 33
check_player_orientation_by_play_direction(input_week_1,53541)

# Cell 34
check_player_orientation_by_play_direction(input_week_1,42489)

# Cell 35
check_player_orientation_by_play_direction(input_week_1,43290)

# Cell 36
check_player_orientation_by_play_direction(input_week_1,54527)

# Cell 39
 # CHANGE THE PLAYER IDS AND GAME IDS TO OBJECT TO MAKE IT UNIQUE
to_object = ['game_id', 'play_id', 'nfl_id', 'frame_id']
input_week_1[to_object] = input_week_1[to_object].astype('object')

# Cell 40
# WE CHECK THE DATATYPES OF THE DATASET
input_week_1.dtypes

# Cell 41
# CHANGE THE PLAYER HEIGHT OBJECT TO STRING
to_string = ['player_height']
input_week_1[to_string] = input_week_1[to_string].astype('string')

# Cell 42
input_week_1.dtypes

# Cell 44
def convert_player_height_to_inches(player_height):
    """
    Converts player height from FT-IN to Inches
    Formula = (FT*12) + IN

    Args: 
        player_height
    Returns:
        player_height in int
    """
    split = player_height.split('-')
    ft = split[0]
    inch = split[1]
    res = (int(ft)*12) + int(inch)
    return int(res)

# Cell 45
height_inches = input_week_1['player_height'].apply(convert_player_height_to_inches)
input_week_1['player_height_inches'] = height_inches

# Cell 46
input_week_1.head()

# Cell 47
import seaborn as sns
fig, ax = plt.subplots(figsize=(15, 8))
sns.heatmap(input_week_1.select_dtypes(['int64', 'float64']).corr(), annot=True, cmap='crest', ax=ax)

# Cell 49
input_week_1.play_id.unique()

# Cell 50
GAME_ID = 2023090700
PLAY_ID = 101

play_data_101 = input_week_1[(input_week_1['game_id']==GAME_ID) & ((input_week_1['play_id']==PLAY_ID))]
play_data_101

# Cell 51
play_data_101.frame_id.unique()

# Cell 52
input_week_1.head()

# Cell 53
play_data_101.player_role.value_counts()

# Cell 54
play_data_101.player_to_predict.value_counts()

# Cell 55
play_data_101.nfl_id.value_counts()

# Cell 56
from matplotlib.animation import FuncAnimation

# Cell 57
# Example data: replace with your x and y coordinates
x = play_data_101['x']
y = play_data_101['y']

# Cell 58
# Set up the figure and axis
fig, ax = plt.subplots()
line, = ax.plot([], [], 'b-', lw=2)  # For a line
point, = ax.plot([], [], 'ro')       # For a moving point

# Set the limits of the plot
ax.set_xlim(0, 120)
ax.set_ylim(0, 54)

# Initialization function
def init():
    line.set_data([], [])
    point.set_data([], [])
    return line, point

# Animation function: called sequentially
def animate(i):
    # line.set_data(x[:i], y[:i])      # Draw line up to point i
    point.set_data(x[i], y[i])       # Draw point at position i
    return line, point

# Create animation
anim = FuncAnimation(fig, animate, init_func=init, frames=len(x), interval=50, blit=True)

# Display in Jupyter/Kaggle notebook
from IPython.display import HTML
HTML(anim.to_jshtml())

# Cell 60
frame_1_data = play_data_101[play_data_101['frame_id']==1]

# Cell 61
frame_1_data

# Cell 62
def draw_pitch_with_points(data,**args):
    plt.figure(figsize=(12, 6))
    
    # Scatter all players
    plt.scatter(data['x'],data['y'], color='blue', s=5, label='Players')
    
    # plot the yard lines
    yard_lines = list(data['absolute_yardline_number'].unique())
    plt.vlines(x=yard_lines,ymin=0,ymax=54,colors='gray',linestyles='--',linewidth=1,label='Yard line')
    
    # plot the endzone
    end_zones = [11,109]
    plt.vlines(x=end_zones,ymin=0,ymax=54,colors='red',linestyles='-',linewidth=1,label='End Zone')
        
    plt.xlim(0, 120)
    plt.ylim(0, 54)
    # plt.title(f'Player ID: {nfl_id} | {df["player_name"].unique()[0]} | {df["player_role"].unique()[0]}')
    plt.xlabel('X (yards)')
    plt.ylabel('Y (yards)')
    plt.legend()
    plt.show()

# Cell 63
plt.figure(figsize=(12, 6))

# Scatter all players
plt.scatter(frame_1_data['x'],frame_1_data['y'], color='blue', s=5, label='Players')

# ball landing x and y
plt.scatter(frame_1_data['ball_land_x'],frame_1_data['ball_land_y'], color='red', s=50, label='Ball')

# plot the yard lines
yard_lines = list(frame_1_data['absolute_yardline_number'].unique())
plt.vlines(x=yard_lines,ymin=0,ymax=54,colors='gray',linestyles='--',linewidth=1,label='Yard line')

# plot the endzone
end_zones = [11,109]
plt.vlines(x=end_zones,ymin=0,ymax=54,colors='red',linestyles='-',linewidth=1,label='End Zone')
    
plt.xlim(0, 120)
plt.ylim(0, 54)
# plt.title(f'Player ID: {nfl_id} | {df["player_name"].unique()[0]} | {df["player_role"].unique()[0]}')
plt.xlabel('X (yards)')
plt.ylabel('Y (yards)')
plt.legend()
plt.show()

# Cell 64
def player_location_by_frame(data, match_id, play_id, frame):

    plt.figure(figsize=(12, 6))
    try:
        play_data = data[(data['game_id']==match_id) & ((data['play_id']==play_id))]
    except:
        raise f"The dataframe does not exist the game_id {match_id} and play_id {play_id}."
        
    df = play_data[play_data['frame_id']==frame]

    # Scatter all players
    plt.scatter(df['x'],df['y'], color='blue', s=5, label='Players')
    
    # ball landing x and y
    plt.scatter(df['ball_land_x'],df['ball_land_y'], color='red', s=50, label='Ball')
    
    # plot the yard lines
    yard_lines = list(df['absolute_yardline_number'].unique())
    plt.vlines(x=yard_lines,ymin=0,ymax=54,colors='gray',linestyles='--',linewidth=1,label='Yard line')
    
    # plot the endzone
    end_zones = [11,109]
    plt.vlines(x=end_zones,ymin=0,ymax=54,colors='red',linestyles='-',linewidth=1,label='End Zone')
        
    plt.xlim(0, 120)
    plt.ylim(0, 54)
    plt.title(f'Play ID: {play_id} | Play Direction: {df["play_direction"].unique()[0]}')
    plt.xlabel('X (yards)')
    plt.ylabel('Y (yards)')
    plt.legend()
    plt.show()

# Cell 65
GAME_ID = 2023090700
PLAY_ID = 101

player_location_by_frame(input_week_1, GAME_ID, 101, 3)

# Cell 66
player_location_by_frame(input_week_1,2023091100,3987,33)

# Cell 67
player_location_by_frame(input_week_1,2023091008,1626,21)

# Cell 68
input_week_1.sample(10)

# Cell 69
frame_1_data

# Cell 70
play_data_101

# Cell 71


# Cell 73
# NUMBER OF FRAMES AND PLAYERS
frames = play_data_101['frame_id'].nunique()
players = play_data_101['nfl_id'].nunique()

# Cell 74
fig, ax = plt.subplots(figsize=(12, 6))

# plot the endzone
end_zones = [11,109]
ax.vlines(x=end_zones,ymin=0,ymax=54,colors='red',linestyles='-',linewidth=1,label='End Zone')

ax.set_xlim(0, 120)
ax.set_ylim(0, 54)
ax.set_title("NFL Player Tracking Animation")

# Cell 75
player_ids = sorted(play_data_101["nfl_id"].unique())
players = len(player_ids)

# Cell 76
# colors = plt.cm.tab10.colors  # up to 10 distinct colors

player_dots = {}
player_dir = {}
player_a = 

for i, pid in enumerate(player_ids):
    dot, = ax.plot([], [], 'o', color='blue',markersize=5)
    player_dots[pid] = dot

# Cell 77
player_dots

# Cell 78
from matplotlib.animation import FuncAnimation

def animate(frame):
    frame_data = play_data_101[play_data_101["frame_id"] == frame]
    
    for pid in player_ids:
        pdata = frame_data[frame_data["nfl_id"] == pid]
        
        # If player missing in frame, skip
        if pdata.empty:
            continue
        
        x = pdata["x"].values[0]
        y = pdata["y"].values[0]
        
        player_dots[pid].set_data(x, y)
    
    return list(player_dots.values())


# Cell 79
anim = FuncAnimation(
    fig,
    animate,
    frames=play_data_101["frame_id"].nunique(),
    interval=200,   # milliseconds
    blit=True
)

# Cell 80
from IPython.display import HTML
HTML(anim.to_jshtml())

# Cell 81
play_data_101.ball_land_x.unique()

# Cell 83
import numpy as np

# Cell 84
import matplotlib.lines as mlines

fig, ax = plt.subplots(figsize=(12, 6))

# Legend proxies
player_proxy = mlines.Line2D([], [], color='blue', marker='o', linestyle='None', markersize=8, label='Player')
orientation_proxy = mlines.Line2D([], [], color='green', marker=r'$\rightarrow$', linestyle='None', markersize=12, label='Orientation')
direction_proxy = mlines.Line2D([], [], color='red', marker=r'$\rightarrow$', linestyle='None', markersize=12, label='Direction')

ax.legend(handles=[player_proxy, orientation_proxy, direction_proxy], loc='upper right')

# plot the endzone
end_zones = [11,109]
ax.vlines(x=end_zones,ymin=0,ymax=54,colors='red',linestyles='-',linewidth=1,label='End Zone')

ax.set_xlim(0, 120)
ax.set_ylim(0, 54)
ax.set_title("NFL Player Tracking Animation")

# Cell 85
df101 = play_data_101.copy()
    
# Compute direction and orientation vectors
df101['dir_std'] = (90 - df101['dir']) % 360
df101['o_std'] = (90 - df101['o']) % 360
df101['dir_rad'] = np.deg2rad(df101['dir_std'])
df101['o_rad'] = np.deg2rad(df101['o_std'])
    
arrow_length = 8
df101['dir_dx'] = arrow_length * np.cos(df101['dir_rad'])
df101['dir_dy'] = arrow_length * np.sin(df101['dir_rad'])
df101['o_dx'] = arrow_length * np.cos(df101['o_rad'])
df101['o_dy'] = arrow_length * np.sin(df101['o_rad'])

# Cell 86
df101

# Cell 87
player_ids = sorted(df101["nfl_id"].unique())
players = len(player_ids)

# Cell 88
player_ids, players

# Cell 89
player_info = (
    df101.groupby('nfl_id').agg({"player_name":"first", "player_role":"first", "player_position":"first"}).to_dict('index')
)

# Cell 90
player_info

# Cell 91
# colors = plt.cm.tab10.colors  # up to 10 distinct colors

player_dots = {}
player_labels = {}
player_orientation = {}
player_direction = {} 

for i, pid in enumerate(player_ids):

    # PLAYER POSITION
    dot, = ax.plot([], [], 'o', color='blue',markersize=10)
    player_dots[pid] = dot

    # PLAYER LABEL
    name = player_info[pid]['player_name']
    pos = player_info[pid]['player_role']
    txt = ax.text(0, 0, f"{name}\n({pos})", fontsize=7,
                  ha="left", va="center", color="black")
    player_labels[pid] = txt
 
    # PLAYER ORIENTATION
    quiver_orientation = ax.quiver([0], [0], [0], [0],
                  color='green', angles='xy', scale_units='xy', scale=2, label='Orientation')
    player_orientation[pid] = quiver_orientation
    
    # PLAYER DIRECTION
    quiver_direction = ax.quiver([0], [0], [0], [0],
                  color='red', angles='xy', scale_units='xy', scale=2, label='Direction')
    player_direction[pid] = quiver_direction

# Cell 92
player_dots, player_orientation, player_direction

# Cell 93
from matplotlib.animation import FuncAnimation

def animate(frame):
    frame_data = df101[df101["frame_id"] == frame]
    
    for pid in player_ids:
        pdata = frame_data[frame_data["nfl_id"] == pid]
        
        # If player missing in frame, skip
        if pdata.empty:
            continue
        
        x = pdata["x"].values[0]
        y = pdata["y"].values[0]
        ox = pdata["o_dx"].values[0]
        oy = pdata["o_dy"].values[0]
        dx = pdata["dir_dx"].values[0]
        dy = pdata["dir_dy"].values[0]
        a  = pdata["a"].values[0]
        
        player_dots[pid].set_data(x, y)
        
        # ACCELERATION COLOR SCALING
        color = plt.cm.coolwarm((a + 5) / 10)
        player_dots[pid].set_color(color)

        player_labels[pid].set_position((x+0.4, y+0.4))

        player_orientation[pid].set_offsets([x, y])
        player_orientation[pid].set_UVC(ox, oy)
        
        player_direction[pid].set_offsets([x, y])
        player_direction[pid].set_UVC(dx, dy)

    return (
        list(player_dots.values()) +
        list(player_labels.values()) +
        list(player_orientation.values()) +
        list(player_direction.values())
    )

# Cell 94
anim = FuncAnimation(
    fig,
    animate,
    frames=df101["frame_id"].nunique(),
    interval=200,   # milliseconds
    blit=True
)

# Cell 95
from IPython.display import HTML
HTML(anim.to_jshtml())

# Cell 96
def save_animation(anim):
    anim.save("player_animation.mp4", writer="ffmpeg", fps=5)
# save_animation(anim)

# Cell 97
def animate_play(df, game_id, play_id):

    fig, ax = plt.subplots(figsize=(12, 6))

    # Legend proxies
    player_proxy = mlines.Line2D([], [], color='blue', marker='o', linestyle='None', markersize=8, label='Player')
    orientation_proxy = mlines.Line2D([], [], color='green', marker=r'$\rightarrow$', linestyle='None', markersize=12, label='Orientation')
    direction_proxy = mlines.Line2D([], [], color='red', marker=r'$\rightarrow$', linestyle='None', markersize=12, label='Direction')
    
    ax.legend(handles=[player_proxy, orientation_proxy, direction_proxy], loc='upper right')
    
    # plot the endzone
    end_zones = [11,109]
    ax.vlines(x=end_zones,ymin=0,ymax=54,colors='red',linestyles='-',linewidth=1,label='End Zone')
    
    ax.set_xlim(0, 120)
    ax.set_ylim(0, 54)
    ax.set_title("NFL Player Tracking Animation")

    play_data = df[(df['game_id']==game_id) & ((input_week_1['play_id']==play_id))]
    
    df101 = play_data.copy()
    player_ids = sorted(df101["nfl_id"].unique())
    players = len(player_ids)
    
    player_info = (
    df101.groupby('nfl_id').agg({"player_name":"first", "player_role":"first", "player_position":"first"}).to_dict('index')
)
    
    # Compute direction and orientation vectors
    df101['dir_std'] = (90 - df101['dir']) % 360
    df101['o_std'] = (90 - df101['o']) % 360
    df101['dir_rad'] = np.deg2rad(df101['dir_std'])
    df101['o_rad'] = np.deg2rad(df101['o_std'])
        
    arrow_length = 8
    df101['dir_dx'] = arrow_length * np.cos(df101['dir_rad'])
    df101['dir_dy'] = arrow_length * np.sin(df101['dir_rad'])
    df101['o_dx'] = arrow_length * np.cos(df101['o_rad'])
    df101['o_dy'] = arrow_length * np.sin(df101['o_rad'])

    # colors = plt.cm.tab10.colors  # up to 10 distinct colors
    
    player_dots = {}
    player_labels = {}
    player_orientation = {}
    player_direction = {} 
    
    for i, pid in enumerate(player_ids):
    
        # PLAYER POSITION
        dot, = ax.plot([], [], 'o', color='blue',markersize=10)
        player_dots[pid] = dot
    
        # PLAYER LABEL
        name = player_info[pid]['player_name']
        pos = player_info[pid]['player_role']
        txt = ax.text(0, 0, f"{name}\n({pos})", fontsize=7,
                      ha="left", va="center", color="black")
        player_labels[pid] = txt
     
        # PLAYER ORIENTATION
        quiver_orientation = ax.quiver([0], [0], [0], [0],
                      color='green', angles='xy', scale_units='xy', scale=2, label='Orientation')
        player_orientation[pid] = quiver_orientation
        
        # PLAYER DIRECTION
        quiver_direction = ax.quiver([0], [0], [0], [0],
                      color='red', angles='xy', scale_units='xy', scale=2, label='Direction')
        player_direction[pid] = quiver_direction


    def animate(frame):
        frame_data = df101[df101["frame_id"] == frame]
        
        for pid in player_ids:
            pdata = frame_data[frame_data["nfl_id"] == pid]
            
            # If player missing in frame, skip
            if pdata.empty:
                continue
            
            x = pdata["x"].values[0]
            y = pdata["y"].values[0]
            ox = pdata["o_dx"].values[0]
            oy = pdata["o_dy"].values[0]
            dx = pdata["dir_dx"].values[0]
            dy = pdata["dir_dy"].values[0]
            a  = pdata["a"].values[0]
            
            player_dots[pid].set_data(x, y)
            
            # ACCELERATION COLOR SCALING
            color = plt.cm.coolwarm((a + 5) / 10)
            player_dots[pid].set_color(color)
    
            player_labels[pid].set_position((x+0.4, y+0.4))
    
            player_orientation[pid].set_offsets([x, y])
            player_orientation[pid].set_UVC(ox, oy)
            
            player_direction[pid].set_offsets([x, y])
            player_direction[pid].set_UVC(dx, dy)
    
        return (
            list(player_dots.values()) +
            list(player_labels.values()) +
            list(player_orientation.values()) +
            list(player_direction.values())
        )

    anim = FuncAnimation(
    fig,
    animate,
    frames=df101["frame_id"].nunique(),
    interval=200,   # milliseconds
    blit=True
    )

    return anim

# Cell 98
input_week_1.head()

# Cell 99
match_and_play_id = (
    input_week_1.groupby('game_id').agg({'play_id':"first"}).to_dict('index')
)

# Cell 100
match_and_play_id

# Cell 101
anim=animate_play(input_week_1,2023091013,422)
from IPython.display import HTML
HTML(anim.to_jshtml())

# Cell 103
from matplotlib.animation import FuncAnimation

# Cell 104
def animate_play(df, game_id, play_id):

    fig, ax = plt.subplots(figsize=(12, 6))

    # Legend proxies
    player_proxy = mlines.Line2D([], [], color='blue', marker='o', linestyle='None', markersize=8, label='Player')
    orientation_proxy = mlines.Line2D([], [], color='green', marker=r'$\rightarrow$', linestyle='None', markersize=12, label='Orientation')
    direction_proxy = mlines.Line2D([], [], color='red', marker=r'$\rightarrow$', linestyle='None', markersize=12, label='Direction')
    
    ax.legend(handles=[player_proxy, orientation_proxy, direction_proxy], loc='upper right')
    
    # plot the endzone
    end_zones = [11,109]
    ax.vlines(x=end_zones,ymin=0,ymax=54,colors='red',linestyles='-',linewidth=1,label='End Zone')
    
    ax.set_xlim(0, 120)
    ax.set_ylim(0, 54)
    ax.set_title("NFL Player Tracking Animation")

    play_data = df[(df['game_id']==game_id) & ((input_week_1['play_id']==play_id))]
    
    df101 = play_data.copy()
    player_ids = sorted(df101["nfl_id"].unique())
    players = len(player_ids)
    
    player_info = (
    df101.groupby('nfl_id').agg({"player_name":"first", "player_role":"first", "player_position":"first"}).to_dict('index')
)
    
    # Compute direction and orientation vectors
    df101['dir_std'] = (90 - df101['dir']) % 360
    df101['o_std'] = (90 - df101['o']) % 360
    df101['dir_rad'] = np.deg2rad(df101['dir_std'])
    df101['o_rad'] = np.deg2rad(df101['o_std'])
        
    arrow_length = 8
    df101['dir_dx'] = arrow_length * np.cos(df101['dir_rad'])
    df101['dir_dy'] = arrow_length * np.sin(df101['dir_rad'])
    df101['o_dx'] = arrow_length * np.cos(df101['o_rad'])
    df101['o_dy'] = arrow_length * np.sin(df101['o_rad'])

    # colors = plt.cm.tab10.colors  # up to 10 distinct colors
    
    player_dots = {}
    player_labels = {}
    player_orientation = {}
    player_direction = {} 
    
    for i, pid in enumerate(player_ids):
    
        # PLAYER POSITION
        dot, = ax.plot([], [], 'o', color='blue',markersize=10)
        player_dots[pid] = dot
    
        # PLAYER LABEL
        name = player_info[pid]['player_name']
        pos = player_info[pid]['player_role']
        txt = ax.text(0, 0, f"{name}\n({pos})", fontsize=7,
                      ha="left", va="center", color="black")
        player_labels[pid] = txt
     
        # PLAYER ORIENTATION
        quiver_orientation = ax.quiver([0], [0], [0], [0],
                      color='green', angles='xy', scale_units='xy', scale=2, label='Orientation')
        player_orientation[pid] = quiver_orientation
        
        # PLAYER DIRECTION
        quiver_direction = ax.quiver([0], [0], [0], [0],
                      color='red', angles='xy', scale_units='xy', scale=2, label='Direction')
        player_direction[pid] = quiver_direction

        connection_line, = ax.plot([], [], color="purple", linewidth=2, label="Connections")


    def animate(frame):
        frame_data = df101[df101["frame_id"] == frame]

        line_x = []
        line_y = []
        
        for pid in player_ids:
            pdata = frame_data[frame_data["nfl_id"] == pid]
            
            # If player missing in frame, skip
            if pdata.empty:
                continue
            
            x = pdata["x"].values[0]
            y = pdata["y"].values[0]
            ox = pdata["o_dx"].values[0]
            oy = pdata["o_dy"].values[0]
            dx = pdata["dir_dx"].values[0]
            dy = pdata["dir_dy"].values[0]
            a  = pdata["a"].values[0]
            
            player_dots[pid].set_data(x, y)
            
            # ACCELERATION COLOR SCALING
            color = plt.cm.coolwarm((a + 5) / 10)
            player_dots[pid].set_color(color)
    
            player_labels[pid].set_position((x+0.4, y+0.4))
    
            player_orientation[pid].set_offsets([x, y])
            player_orientation[pid].set_UVC(ox, oy)
            
            player_direction[pid].set_offsets([x, y])
            player_direction[pid].set_UVC(dx, dy)

            line_x.append(x)
            line_y.append(y)

        # UPDATE THE CONENCTION LINE
        connection_line.set_data(line_x, line_y)
    
        return (
            list(player_dots.values()) +
            list(player_labels.values()) +
            list(player_orientation.values()) +
            list(player_direction.values()) +
            [connection_line]
        )

    anim = FuncAnimation(
    fig,
    animate,
    frames=df101["frame_id"].nunique(),
    interval=200,   # milliseconds
    blit=True
    )

    return anim

# Cell 105
anim=animate_play(input_week_1,2023091013,422)
from IPython.display import HTML
HTML(anim.to_jshtml())

# Cell 106
import networkx as nx

# Create a graph for offense
G = nx.Graph()

# Cell 107
# Add players as nodes
frame0 = play_data_101[play_data_101["frame_id"] == play_data_101["frame_id"].min()]
# offense_players = frame0[frame0["team"]=="offense"]

for _, row in frame0.iterrows():
    G.add_node(row["nfl_id"], pos=(row["x"], row["y"]))

# Add edges between all teammates
ids = frame0["nfl_id"].tolist()
for i in range(len(ids)):
    for j in range(i+1, len(ids)):
        G.add_edge(ids[i], ids[j])

# Draw the network
pos = nx.get_node_attributes(G, 'pos')
nx.draw(G, pos, node_color='blue', node_size=50, with_labels=True)

# Cell 108
import matplotlib.pyplot as plt
import networkx as nx
from matplotlib.animation import FuncAnimation

fig, ax = plt.subplots(figsize=(12, 6))

# Legend proxies
player_proxy = mlines.Line2D([], [], color='blue', marker='o', linestyle='None', markersize=8, label='Player')
orientation_proxy = mlines.Line2D([], [], color='green', marker=r'$\rightarrow$', linestyle='None', markersize=12, label='Orientation')
direction_proxy = mlines.Line2D([], [], color='red', marker=r'$\rightarrow$', linestyle='None', markersize=12, label='Direction')
    
ax.legend(handles=[player_proxy, orientation_proxy, direction_proxy], loc='upper right')    

# Plot end zones
end_zones = [11, 109]
ax.vlines(x=end_zones, ymin=0, ymax=54, colors='red', linestyles='-', linewidth=1, label='End Zone')

ax.set_xlim(0, 120)
ax.set_ylim(0, 54)
ax.set_title("NFL Player Tracking Animation")

# Get unique players and teams
player_ids = play_data_101["nfl_id"].unique()
players = len(player_ids)

df101 = play_data_101.copy()
player_info = (
    df101.groupby('nfl_id').agg({"player_name":"first", "player_role":"first", "player_position":"first"}).to_dict('index')
)
    
# Compute direction and orientation vectors
df101['dir_std'] = (90 - df101['dir']) % 360
df101['o_std'] = (90 - df101['o']) % 360
df101['dir_rad'] = np.deg2rad(df101['dir_std'])
df101['o_rad'] = np.deg2rad(df101['o_std'])
        
arrow_length = 8
df101['dir_dx'] = arrow_length * np.cos(df101['dir_rad'])
df101['dir_dy'] = arrow_length * np.sin(df101['dir_rad'])
df101['o_dx'] = arrow_length * np.cos(df101['o_rad'])
df101['o_dy'] = arrow_length * np.sin(df101['o_rad'])

player_dots = {}
player_labels = {}
player_orientation = {}
player_direction = {} 
    
for i, pid in enumerate(player_ids):
    
    # PLAYER POSITION
    dot, = ax.plot([], [], 'o', color='blue',markersize=10)
    player_dots[pid] = dot
    
    # PLAYER LABEL
    name = player_info[pid]['player_name']
    pos = player_info[pid]['player_role']
    txt = ax.text(0, 0, f"{name}\n({pos})", fontsize=7, ha="left", va="center", color="black")
    player_labels[pid] = txt
     
    # PLAYER ORIENTATION
    quiver_orientation = ax.quiver([0], [0], [0], [0],color='green', angles='xy', scale_units='xy', scale=2, label='Orientation')
    player_orientation[pid] = quiver_orientation
        
    # PLAYER DIRECTION
    quiver_direction = ax.quiver([0], [0], [0], [0],color='red', angles='xy', scale_units='xy', scale=2, label='Direction')
    player_direction[pid] = quiver_direction


# Initialize edges as line objects
edges = []  # store player_id pairs
edge_lines = {}  # store Line2D objects

for i in range(len(player_ids)):
    for j in range(i+1, len(player_ids)):
        pid1, pid2 = player_ids[i], player_ids[j]
        line, = ax.plot([], [], color='black', linewidth=1, alpha=0.5)
        edges.append((pid1, pid2))
        edge_lines[(pid1, pid2)] = line

# Cell 109
def animate(frame):
    frame_data = df101[df101["frame_id"] == frame]

    player_pos = {}
    for pid in player_ids:
        pdata = frame_data[frame_data["nfl_id"] == pid]
            
        # If player missing in frame, skip
        if pdata.empty:
            continue
            
        x = pdata["x"].values[0]
        y = pdata["y"].values[0]
        ox = pdata["o_dx"].values[0]
        oy = pdata["o_dy"].values[0]
        dx = pdata["dir_dx"].values[0]
        dy = pdata["dir_dy"].values[0]
        a  = pdata["a"].values[0]
            
        player_dots[pid].set_data(x, y)
        player_pos[pid] = (x,y)
            
        # ACCELERATION COLOR SCALING
        color = plt.cm.coolwarm((a + 5) / 10)
        player_dots[pid].set_color(color)
        player_labels[pid].set_position((x+0.4, y+0.4))
    
        player_orientation[pid].set_offsets([x, y])
        player_orientation[pid].set_UVC(ox, oy)
            
        player_direction[pid].set_offsets([x, y])
        player_direction[pid].set_UVC(dx, dy)

    # Update edges
    for pid1, pid2 in edges:
        if pid1 in player_pos and pid2 in player_pos:
            xdata = [player_pos[pid1][0], player_pos[pid2][0]]
            ydata = [player_pos[pid1][1], player_pos[pid2][1]]
            edge_lines[(pid1, pid2)].set_data(xdata, ydata)
            
    return (
        list(player_dots.values()) +
        list(player_labels.values()) +
        list(player_orientation.values()) +
        list(player_direction.values()) +
        list(edge_lines.values())
    )

# Cell 110
anim = FuncAnimation(
    fig,
    animate,
    frames=df101["frame_id"].nunique(),
    interval=200,
    blit=True
)

# Cell 111
from IPython.display import HTML
HTML(anim.to_jshtml())

# Cell 112
save_animation(anim)

# Cell 113
player_role_abrev = {
    "Defensive Coverage": "dc",
    "Other Route Runner": '2r',
    "Passer": 'p',
    "Targeted Receiver": 'tr' 
}
player_role_abrev['Passer']

# Cell 114
'Sai Aditya'.split(' ')[0]

# Cell 115
anim=animate_play_with_graph(input_week_1,2023090700,101)
from IPython.display import HTML
HTML(anim.to_jshtml())

# Cell 116
def animate_play_with_graph(df, game_id, play_id):
    import matplotlib.pyplot as plt
    import networkx as nx
    from matplotlib.animation import FuncAnimation
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    # Legend proxies
    off_proxy = mlines.Line2D([], [], color='blue', marker='o', linestyle='None', markersize=5, label='Offense')
    def_proxy = mlines.Line2D([], [], color='black', marker='o', linestyle='None', markersize=5, label='Defense')
    orientation_proxy = mlines.Line2D([], [], color='green', marker=r'$\rightarrow$', linestyle='None', markersize=12, label='Orientation')
    direction_proxy = mlines.Line2D([], [], color='red', marker=r'$\rightarrow$', linestyle='None', markersize=12, label='Direction')

    p_proxy = mlines.Line2D([], [], color='red', marker='o', linestyle='None', markersize=5, label="P = Passer")
    r_proxy = mlines.Line2D([], [], color='red', marker='o', linestyle='None', markersize=5, label="2R = Other Route Runner")
    dc_proxy = mlines.Line2D([], [], color='red', marker='o', linestyle='None', markersize=5, label="DC = Defensive Coverage")
    tr_proxy = mlines.Line2D([], [], color='red', marker='o', linestyle='None', markersize=5, label="TR = Targeted Reciever")
    
    ax.legend(handles=[off_proxy, def_proxy, orientation_proxy, direction_proxy, p_proxy, r_proxy, dc_proxy, tr_proxy], loc='upper right', fontsize=8)    
    
    # Plot end zones
    end_zones = [11, 109]
    ax.vlines(x=end_zones, ymin=0, ymax=54, colors='red', linestyles='-', linewidth=1, label='End Zone')
    
    ax.set_xlim(0, 120)
    ax.set_ylim(0, 54)
    ax.set_title("NFL Player Tracking Animation")

    play_data = df[(df['game_id']==game_id) & ((input_week_1['play_id']==play_id))]
    
    df101 = play_data.copy()
    # Get unique players and teams
    player_ids = df101["nfl_id"].unique()
    teams = df101.set_index("nfl_id")["player_side"].to_dict()
    players = len(player_ids)
    player_info = (
        df101.groupby('nfl_id').agg({"player_name":"first", "player_role":"first", "player_position":"first"}).to_dict('index')
    )
    player_role_abrev = {
    "Defensive Coverage": "DC",
    "Other Route Runner": '2R',
    "Passer": 'P',
    "Targeted Receiver": 'TR' 
    }
    # Compute direction and orientation vectors
    df101['dir_std'] = (90 - df101['dir']) % 360
    df101['o_std'] = (90 - df101['o']) % 360
    df101['dir_rad'] = np.deg2rad(df101['dir_std'])
    df101['o_rad'] = np.deg2rad(df101['o_std'])
            
    arrow_length = 8
    df101['dir_dx'] = arrow_length * np.cos(df101['dir_rad'])
    df101['dir_dy'] = arrow_length * np.sin(df101['dir_rad'])
    df101['o_dx'] = arrow_length * np.cos(df101['o_rad'])
    df101['o_dy'] = arrow_length * np.sin(df101['o_rad'])
    
    player_dots = {}
    player_labels = {}
    player_orientation = {}
    player_direction = {} 
        
    for i, pid in enumerate(player_ids):
        
        # PLAYER POSITION
        dot, = ax.plot([], [], 'o',markersize=10, color='blue' if teams[pid]=='Offense' else 'black')
        player_dots[pid] = dot
        
        # PLAYER LABEL
        name = player_info[pid]['player_name'].split(" ")[0]
        pos = player_info[pid]['player_role']
        pos = player_role_abrev[pos]
        txt = ax.text(0, 0, f"{name}-{pos}", fontsize=9, ha="left", va="center", color="black")
        player_labels[pid] = txt
         
        # PLAYER ORIENTATION
        quiver_orientation = ax.quiver([0], [0], [0], [0],color='green', angles='xy', scale_units='xy', scale=2, label='Orientation')
        player_orientation[pid] = quiver_orientation
            
        # PLAYER DIRECTION
        quiver_direction = ax.quiver([0], [0], [0], [0],color='red', angles='xy', scale_units='xy', scale=2, label='Direction')
        player_direction[pid] = quiver_direction
    
    
    # Initialize edges as line objects
    # edges = [(player_ids[0], player_ids[-1])]  # store player_id pairs
    edges = []  # store player_id pairs
    edge_lines = {}  # store Line2D objects

    # # Create one Line2D object
    # edge_lines[edges[0]] = ax.plot([], [], color='purple', linewidth=2, alpha=0.7)[0]
    # Example: connect every player to every other teammate
    offense_ids = [pid for pid in player_ids if teams[pid]=='Offense']
    defense_ids = [pid for pid in player_ids if teams[pid]=='Defense']

    for group in [offense_ids, defense_ids]:
        for i in range(len(group)):
            for j in range(i+1, len(group)):
                pid1, pid2 = group[i], group[j]
                line, = ax.plot([], [], color='purple', linewidth=1, alpha=0.5)
                edges.append((pid1, pid2))
                edge_lines[(pid1, pid2)] = line


    def animate(frame):
        frame_data = df101[df101["frame_id"] == frame]
    
        player_pos = {}
        for pid in player_ids:
            pdata = frame_data[frame_data["nfl_id"] == pid]
                
            # If player missing in frame, skip
            if pdata.empty:
                continue
                
            x = pdata["x"].values[0]
            y = pdata["y"].values[0]
            ox = pdata["o_dx"].values[0]
            oy = pdata["o_dy"].values[0]
            dx = pdata["dir_dx"].values[0]
            dy = pdata["dir_dy"].values[0]
            a  = pdata["a"].values[0]
                
            player_dots[pid].set_data(x, y)
            player_pos[pid] = (x,y)
                
            # ACCELERATION COLOR SCALING
            # color = plt.cm.coolwarm((a + 5) / 10)
            # player_dots[pid].set_color(color)
            player_labels[pid].set_position((x+0.4, y+0.4))
        
            player_orientation[pid].set_offsets([x, y])
            player_orientation[pid].set_UVC(ox, oy)
                
            player_direction[pid].set_offsets([x, y])
            player_direction[pid].set_UVC(dx, dy)

        
        # Update edges
        for pid1, pid2 in edges:
            if pid1 in player_pos and pid2 in player_pos:
                xdata = [player_pos[pid1][0], player_pos[pid2][0]]
                ydata = [player_pos[pid1][1], player_pos[pid2][1]]
                edge_lines[(pid1, pid2)].set_data(xdata, ydata)
                
        return (
            list(player_dots.values()) +
            list(player_labels.values()) +
            list(player_orientation.values()) +
            list(player_direction.values()) +
            list(edge_lines.values())
        )

    anim = FuncAnimation(
    fig,
    animate,
    frames=df101["frame_id"].nunique(),
    interval=200,
    blit=True
    )

    return anim

# Cell 117
anim=animate_play_with_graph(input_week_1,2023091013,422)
from IPython.display import HTML
HTML(anim.to_jshtml())

# Cell 118
save_animation(anim)

# Cell 119
input_week_1.columns

# Cell 120
play_data_101.player_side.unique()

# Cell 121
play_data_101.player_side.value_counts()

# Cell 123
input_week_1.iloc[0,:]

# Cell 124
dfs = input_week_1.copy()

dfs['player_to_predict'] = np.where(dfs['player_to_predict']==True, 1, 0)
dfs['player_side'] = np.where(dfs['player_side']=="Offense", 1, 0)

# Cell 125
# WE TAKE ALL NUMERICAL COLUMNS

numerical_data = dfs.select_dtypes(['int64', 'float64'])

# Cell 126
numerical_data

# Cell 127
numerical_data['speed_per_weight'] = numerical_data['s'] / numerical_data['player_weight']
# Compute direction and orientation vectors
numerical_data['dir_std'] = (90 - numerical_data['dir']) % 360
numerical_data['o_std'] = (90 - numerical_data['o']) % 360
numerical_data['dir_rad'] = np.deg2rad(numerical_data['dir_std'])
numerical_data['o_rad'] = np.deg2rad(numerical_data['o_std'])

# Cell 128
numerical_data

# Cell 129

