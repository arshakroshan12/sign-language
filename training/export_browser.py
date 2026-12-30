"""Export the project's Keras HDF5 model and preprocessing for the static site.

Run from any directory with h5py, joblib, NumPy and scikit-learn installed.
Only pass trusted local model and pickle files.
"""
import argparse
import json
from pathlib import Path

import h5py
import joblib
import numpy as np

LAYERS = [
    ('Conv2D', (3, 1, 1, 32)),
    ('Conv2D', (3, 1, 32, 64)),
    ('Dense', (896, 128)),
    ('Dense', (128, 64)),
    ('Dense', (64, 27)),
]
EXPECTED_SEQUENCE = [
    'InputLayer', 'Conv2D', 'MaxPooling2D', 'Conv2D', 'Flatten',
    'Dense', 'Dropout', 'Dense', 'Dense',
]


def export(source, destination):
    with h5py.File(source / 'hand_sign_cnn_model.h5') as model:
        layers = json.loads(model.attrs['model_config'])['config']['layers']
        if [layer['class_name'] for layer in layers] != EXPECTED_SEQUENCE:
            raise ValueError('Model architecture does not match the browser classifier.')
        weights = model['model_weights']
        arrays = []
        weighted_layers = [layer for layer in layers if layer['class_name'] in {'Conv2D', 'Dense'}]
        for layer, (kind, shape) in zip(weighted_layers, LAYERS):
            if layer['class_name'] != kind:
                raise ValueError('Unexpected weighted layer.')
            group = weights[layer['config']['name']]
            datasets = {}

            def collect(name, item):
                if isinstance(item, h5py.Dataset):
                    datasets[name.split('/')[-1].split(':')[0]] = item[()]

            group.visititems(collect)
            if datasets['kernel'].shape != shape or datasets['bias'].shape != (shape[-1],):
                raise ValueError('Unexpected layer weight dimensions.')
            arrays.extend((datasets['kernel'], datasets['bias']))
    scaler = joblib.load(source / 'scaler.pkl')
    mapping = joblib.load(source / 'alphabet_mapping.pkl')
    labels = sorted(mapping, key=mapping.get)
    if [mapping[label] for label in labels] != list(range(27)) or len(scaler.mean_) != 42:
        raise ValueError('Unexpected label mapping or scaler dimensions.')
    destination.mkdir(parents=True, exist_ok=True)
    np.concatenate([array.ravel() for array in arrays]).astype('<f4').tofile(destination / 'weights.bin')
    metadata = {'labels': labels, 'mean': scaler.mean_.tolist(), 'scale': scaler.scale_.tolist()}
    (destination / 'model.json').write_text(json.dumps(metadata, separators=(',', ':')) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path, help='Directory containing the HDF5 model and both pickles')
    parser.add_argument('destination', type=Path, help='Directory for browser assets, typically docs/assets')
    args = parser.parse_args()
    export(args.source, args.destination)
