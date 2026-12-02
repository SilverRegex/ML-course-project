"""Check native integrated controls against their explicit energy releases."""
import json

import numpy as np
import pandas as pd

from score import HERE, ROOT, KEYS, controls, digest, read


keys, members, _, _ = controls()
receipts = {}
for seed in (0, 1):
    folder = ROOT / f'runtime/role_energy_confirmation/seed_{seed}/release'
    seal = read(folder / 'sealed.json')
    path = folder / 'means.parquet'
    assert digest(path) == seal['hashes']['means.parquet']
    table = pd.read_parquet(path).sort_values(KEYS, ignore_index=True)
    assert table[KEYS + ['week']].equals(keys)
    expected = table[['player_energy_x', 'player_energy_y']].to_numpy()
    difference = float(np.max(np.abs(expected - members[f'energy{seed}'])))
    assert difference < 0.000002
    receipts[str(seed)] = dict(rows=len(table), max_coordinate_difference=difference,
                               release_sha256=digest(folder / 'sealed.json'),
                               means_sha256=digest(path))
(HERE / 'scored/native_control_audit.json').write_text(json.dumps(receipts, indent=2) + '\n')
print(json.dumps(receipts, indent=2), flush=True)
