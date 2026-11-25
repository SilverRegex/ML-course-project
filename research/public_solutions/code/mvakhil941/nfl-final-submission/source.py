# Cell 0
import pandas as pd
import numpy as np
from kaggle_evaluation.nfl_inference_server import NFLInferenceServer

def predict(test_batch, test_input_batch):
    # convert to pandas
    test = test_batch.to_pandas()
    test_input = test_input_batch.to_pandas()

    # get last 2 frames for each player
    input_sorted = test_input.sort_values(['nfl_id', 'frame_id'])
    last_two_frames = input_sorted.groupby('nfl_id').tail(2)

    velocity_data = []
    for nfl_id, group in last_two_frames.groupby('nfl_id'):
        if len(group) >= 2:
            dx = group.iloc[1]['x'] - group.iloc[0]['x']
            dy = group.iloc[1]['y'] - group.iloc[0]['y']
            x0, y0 = group.iloc[1]['x'], group.iloc[1]['y']

            # direction to ball
            ball_x = group.iloc[0]['ball_land_x']
            ball_y = group.iloc[0]['ball_land_y']
            dx_to_ball = ball_x - x0
            dy_to_ball = ball_y - y0
            dist = np.sqrt(dx_to_ball**2 + dy_to_ball**2)

            if dist > 0:
                dx_norm, dy_norm = dx_to_ball / dist, dy_to_ball / dist
            else:
                dx_norm, dy_norm = 0, 0

            # blend velocities (alpha=0.4)
            speed = np.sqrt(dx**2 + dy**2)
            vx_to_ball = dx_norm * speed
            vy_to_ball = dy_norm * speed
            vx = 0.6 * dx + 0.4 * vx_to_ball
            vy = 0.6 * dy + 0.4 * vy_to_ball

            velocity_data.append({'nfl_id': nfl_id, 'vx': vx, 'vy': vy, 'x0': x0, 'y0': y0})
        else:
            velocity_data.append({'nfl_id': nfl_id, 'vx': 0, 'vy': 0,
                                'x0': group.iloc[0]['x'], 'y0': group.iloc[0]['y']})

    velocity_df = pd.DataFrame(velocity_data)
    test_merged = test.merge(velocity_df, on='nfl_id', how='left')
    test_merged['x'] = test_merged['x0'] + test_merged['vx'] * test_merged['frame_id']
    test_merged['y'] = test_merged['y0'] + test_merged['vy'] * test_merged['frame_id']

    return test_merged[['x', 'y']]

inference_server = NFLInferenceServer(predict)

if __name__ == '__main__':
    import os
    if os.getenv('KAGGLE_IS_COMPETITION_RERUN'):
        inference_server.serve()
    else:
        inference_server.run_local_gateway()
