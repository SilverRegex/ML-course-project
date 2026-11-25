"""Competition inference entry point for a checksum-verified model bundle."""
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys
import zipfile

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
os.environ.setdefault('no_grpc_proxy', 'localhost,127.0.0.1,::1')
import pandas as pd
import polars as pl
import torch


def locate_bundle():
    configured = os.environ.get('NFL_MODEL_BUNDLE')
    if configured:
        root = Path(configured).resolve()
    else:
        matches = list(Path('/kaggle/input').glob('**/bundle_manifest.json'))
        if len(matches) != 1:
            raise ValueError(f'Expected exactly one NFL model bundle, found {len(matches)}')
        root = matches[0].parent
    manifest = json.loads((root / 'bundle_manifest.json').read_text())
    for name, expected in manifest['files_sha256'].items():
        digest = hashlib.sha256((root / name).read_bytes()).hexdigest()
        if digest != expected:
            raise ValueError(f'Model bundle checksum mismatch: {name}')
    return root, manifest


BUNDLE, MANIFEST = locate_bundle()
runtime_code = Path.cwd() / 'nfl_runtime_code'
runtime_code.mkdir(exist_ok=True)
with zipfile.ZipFile(BUNDLE / 'code.zip') as archive:
    for name in archive.namelist():
        member = Path(name)
        if member.is_absolute() or '..' in member.parts or member.parts[0] != 'src':
            raise ValueError(f'Unexpected code archive member: {name}')
    archive.extractall(runtime_code)
sys.path.insert(0, str(runtime_code / 'src'))
device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
torch.set_num_threads(4)
torch.use_deterministic_algorithms(True)
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.enable_flash_sdp(False)
torch.backends.cuda.enable_mem_efficient_sdp(False)
_predictor = None


def load_predictor():
    global _predictor
    if _predictor is None:
        if MANIFEST['model_kind'] == 'reference':
            from nfl_reference_predict import ReferencePredictor
            _predictor = ReferencePredictor(BUNDLE / 'model.pt',
                                            source_path=BUNDLE / 'champion_source.py', device=device)
        else:
            from nfl_neural_predict import predict_requests
            checkpoint = torch.load(BUNDLE / 'model.pt', map_location='cpu', weights_only=True)
            kind = checkpoint['arguments']['model']
            if kind == 'champion':
                from nfl_champion import ChampionModel
                model = ChampionModel()
            else:
                from nfl_gru import GRUInteractionModel
                model = GRUInteractionModel(interaction=kind == 'gru')
            model.load_state_dict(checkpoint['state_dict'], strict=True)
            model.to(device).eval()

            class ControlledPredictor:
                def predict(self, requests, history):
                    return predict_requests(model, requests, history, device=device, batch_size=32)

            _predictor = ControlledPredictor()
        environment = {'device': device, 'model_kind': MANIFEST['model_kind'],
                       'git_commit': MANIFEST['git_commit'],
                       'versions': {name: importlib.metadata.version(name)
                                    for name in ('torch', 'numpy', 'pandas', 'polars', 'pyarrow')},
                       'training_conditions': MANIFEST['training_conditions']}
        Path('inference_environment.json').write_text(json.dumps(environment, indent=2) + '\n')
    return _predictor


def predict(test: pl.DataFrame, test_input: pl.DataFrame) -> pd.DataFrame:
    print(json.dumps({'event': 'predict', 'rows': len(test)}), flush=True)
    result = load_predictor().predict(test.to_pandas(), test_input.to_pandas())
    if list(result.columns) != ['x', 'y'] or len(result) != len(test):
        raise ValueError('Inference must return exactly x/y in the requested row order')
    return result


competition = os.environ.get('NFL_COMPETITION_DATA', '/kaggle/input/nfl-big-data-bowl-2026-prediction')
sys.path.insert(0, competition)
import kaggle_evaluation.nfl_inference_server

server = kaggle_evaluation.nfl_inference_server.NFLInferenceServer(predict)
if os.getenv('KAGGLE_IS_COMPETITION_RERUN'):
    server.serve()
else:
    server.run_local_gateway((competition,))
