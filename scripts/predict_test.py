"""Run both baselines on the mock test set and validate submission format."""
import sys, os; sys.path.insert(0, 'src')
import numpy as np, pandas as pd, xgboost as xgb
import nfl_data as nd, nfl_xgb as nx, nfl_predict as npd

def main():
    test = pd.read_csv('data/raw/test_input.csv')
    test['week'] = -1
    for c in ['x','y','s','a','dir','o','ball_land_x','ball_land_y']:
        test[c] = test[c].astype(np.float32)
    test['height_in'] = test.player_height.str.split('-', n=1, expand=True).astype(float).pipe(lambda d: d[0]*12+d[1]).astype(np.float32)
    test['weight_lb'] = test.player_weight.astype(np.float32)
    test['age_days'] = (pd.to_datetime(test.game_id.astype(str).str[:8], format='%Y%m%d')
                        - pd.to_datetime(test.player_birth_date)).dt.days.astype(np.float32)
    feats = nd.build_split(test)
    req = pd.read_csv('data/raw/test.csv')
    print('test plays', test.groupby(['game_id','play_id']).ngroups,
          'requested rows', len(req))

    models = {a: xgb.Booster() for a in ('x', 'y')}
    for a in models:
        models[a].load_model(f'out/xgb_{a}.json')
    nx.categories_from_models(models)
    cv = npd.predict_cv(feats, req).drop(columns=['id'], errors='ignore')
    sub = npd.predict_xgb(feats, req, models).drop(columns=['id'], errors='ignore')
    os.makedirs('out', exist_ok=True)
    cv.to_csv('out/submission_cv.csv', index=False)
    print('cv submission ok', cv.shape, '-> gate format (x,y) only')
    sub.to_csv('out/submission_xgb.csv', index=False)
    print('xgb submission ok', sub.shape, '-> gate format (x,y) only')
    print(sub.describe().to_string())

if __name__ == '__main__':
    main()
