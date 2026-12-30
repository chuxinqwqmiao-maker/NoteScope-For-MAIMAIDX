# SPDX-License-Identifier: AGPL-3.0-only
"""Train the NoteScope detector with Ultralytics (AGPL-3.0-only).

This standalone training tool is separate from the MIT application. It uses
the application only for dataset validation, progress reporting and the
post-export ONNX self-check.
"""
from pathlib import Path
import argparse
import os
import sys

ROOT = Path(__file__).resolve().parents[1]
PLUGIN = ROOT / 'app' / 'Codex' / 'plugins' / 'notescope'
sys.path.insert(0, str(PLUGIN))

import neural
import studio
from session_store import save


def train(data, epochs, device='auto', batch=8, cache='auto'):
    studio.check_split(data)
    if epochs < 1 or batch < 1:
        raise ValueError('训练轮数和批量必须为正整数')
    # No pretrained or AMP-check downloads. Keep data, logs and checkpoints local.
    os.environ['YOLO_OFFLINE'] = 'true'
    os.environ['YOLO_AUTOINSTALL'] = 'false'
    os.environ['YOLO_CONFIG_DIR'] = str((data / 'runs' / 'local-config').resolve())
    os.environ['WANDB_MODE'] = 'disabled'
    os.environ['COMET_MODE'] = 'DISABLED'
    import torch
    if device == 'auto':
        device = 'cpu'
        if torch.cuda.is_available():
            try:
                torch.zeros(1, device='cuda:0').add_(1)
                torch.cuda.synchronize()
                device = '0'
            except (RuntimeError, OSError) as exc:
                print('GPU 自检失败，使用 CPU。', str(exc)[:120])
    from ultralytics import YOLO, settings
    # Use private per-dataset preferences. No experiment tracking or uploads.
    settings.update({k: False for k in ('sync', 'clearml', 'comet', 'dvc', 'hub', 'mlflow', 'neptune', 'raytune', 'wandb')
                     if k in settings})
    count = sum(1 for _ in (data / 'images' / 'train').glob('*.png'))
    if cache == 'auto':
        cache = 'ram' if count < 2048 else False
    if cache == 'none':
        cache = False
    print('本地训练', dict(device=device, gpu=torch.cuda.get_device_name(0) if device == '0' else None,
                        epochs=epochs, batch=batch, cache=cache, images=count), flush=True)
    if not (data / 'data.yaml').is_file() or not all(any((data / 'images' / s).glob('*.png')) for s in ['train', 'val']):
        raise ValueError('需要非空且独立的训练集和验证集')
    net = YOLO('yolo11n.yaml')

    def progress(trainer):
        import time
        save(Path(trainer.save_dir) / 'progress.json',
             dict(pid=os.getpid(), epoch=min(epochs, int(trainer.epoch) + 1),
                  epochs=epochs, device=str(trainer.device), updated=time.time(), samples=count, state='training'))

    net.add_callback('on_fit_epoch_end', progress)
    net.train(data=str((data / 'data.yaml').resolve()), imgsz=320, epochs=epochs, batch=batch, device=device,
              workers=0, cache=cache, amp=False, fliplr=0., flipud=0., mosaic=0., mixup=0., pretrained=False,
              project=str((data / 'runs').resolve()), name='notescope')
    best = YOLO(str(net.trainer.best))
    file = best.export(format='onnx', imgsz=320, batch=1, dynamic=False, nms=False, simplify=False)
    result = neural.ready({'judge_model': str(Path(file).resolve())})
    progress_file = Path(net.trainer.save_dir) / 'progress.json'
    if progress_file.exists():
        save(progress_file, dict(studio.read(progress_file), state='completed',
                                 model_id=result['model_id'], deployed=False))
    print('导出完成，已通过本地推理自检。先在独立视频上校验，再决定是否启用。', file, result['model_id'])


def main():
    parser = argparse.ArgumentParser(description='Train the NoteScope detector with Ultralytics (AGPL-3.0-only).')
    parser.add_argument('data', type=Path)
    parser.add_argument('--epochs', type=int, default=60)
    parser.add_argument('--device', default='auto')
    parser.add_argument('--batch', type=int, default=8)
    parser.add_argument('--cache', choices=('auto', 'ram', 'disk', 'none'), default='auto')
    args = parser.parse_args()
    train(args.data, args.epochs, args.device, args.batch, args.cache)


if __name__ == '__main__':
    main()
