"""Check the published model recipes and deterministic sampler. Never optimize a model."""
from pathlib import Path
import importlib
import json
import os
import sys
import tempfile

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'training'))
from parameters import SPECS, GRADES
from recipes import detector


def training_inputs():
    from types import SimpleNamespace
    from make_examples import make
    with tempfile.TemporaryDirectory(prefix='notescope-training-test-') as temp:
        base = Path(temp).resolve()
        for key in SPECS:
            if key == 'judge':
                continue
            ref = importlib.import_module('recipes.'+key)
            ref.configure(base, folds={'full': []}, source_groups=[1, 2])
            assert ref.D == base and ref.Z == base and ref.FOLDS == {'full': []}
            try:
                ref.configure(ROOT)
            except ValueError:
                pass
            else:
                raise AssertionError('Private workspace guard failed for '+key)

        path = base/'fixtures'
        make(path)
        sampler, trainer = detector.make_trainer(path)
        pics = sorted((path/'images/train').glob('*.png'))
        records = [json.loads(line) for line in (path/'manifest.jsonl').read_text('utf8').splitlines()]
        names = {r['image']: r['grade'] for r in records if r['split'] == 'train'}
        labels = []
        for f in pics:
            grade = names[f.stem]
            labels.append({'cls': np.array([] if grade == 'BACKGROUND' else [GRADES.index(grade)])})
        instance = sampler(SimpleNamespace(im_files=pics, labels=labels))
        assert len(instance) == 68
        order = list(instance)
        assert set(order) == set(range(24)) and sorted(order) == sorted(instance)
        assert all(order.count(i) == detector.CONFIG['repeat'][names[p.stem]] for i, p in enumerate(pics))
        model = trainer.get_model(SimpleNamespace(data={'nc': 5})).eval()
        assert tuple(model.names.values()) == GRADES
        with torch.inference_mode():
            model(torch.zeros(1, 3, 320, 320))
        # Ensure a bad split cannot silently enter the sampler.
        records[-1]['source'] = records[0]['source']
        (path/'manifest.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records), 'utf8')
        try:
            detector.entries(path)
        except ValueError:
            pass
        else:
            raise AssertionError('Accepted a source crossing the validation boundary')
        print('13 optimization recipes imported. Weighted sampler and numeric detector checked.')


if __name__ == '__main__':
    if not __debug__:
        sys.exit('Run without -O')
    torch.set_num_threads(2)
    training_inputs()
