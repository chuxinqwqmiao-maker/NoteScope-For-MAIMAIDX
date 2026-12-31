"""Build the separate multi-language card add-on. No network or installation."""
import argparse
from hashlib import sha256
from pathlib import Path
import stat
import zipfile

from enable_cards import NAME, SHA256, verified

HERE = Path(__file__).resolve().parent
URL = 'https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.10.0/onnx/PP-OCRv5/rec/' + NAME
BASE = 'https://raw.githubusercontent.com/'
SOURCES = {
    'RapidOCR-LICENSE': ('RapidAI/RapidOCR/main/LICENSE','3e0af25fdd06aa9586ae97adb00ea927ebe5a3805ac77d2d3a81ce5f55693333'),
    'PaddleOCR-LICENSE': ('PaddlePaddle/PaddleOCR/main/LICENSE','3840c5c0c61c294264d2dd77b8777be6ddd90121ef4e0e64abcd22edea581d6e')
}


def contents(sources):
    missing = [name for name in (NAME, *SOURCES) if not (sources / name).is_file()]
    if missing:
        raise ValueError('Missing Cards source files: ' + ', '.join(missing))
    data = {'NoteScope-LICENSE': (HERE.parents[1]/'LICENSE').read_bytes()}
    if not verified(sources / NAME):
        raise ValueError('Expected the verified PP-OCRv5 multilingual mobile ONNX')
    data[NAME] = (sources / NAME).read_bytes()
    for key, (_, code) in SOURCES.items():
        raw = (sources / key).read_bytes()
        if sha256(raw).hexdigest() != code:
            raise ValueError('Review licensing file '+key)
        data[key] = raw
    for key in ('enable_cards.py','README.md','Enable-Cards.cmd'):
        raw = (HERE / key).read_text('utf-8-sig')
        data[key] = (raw.replace('\n','\r\n') if key.endswith('.cmd') else raw).encode('utf8')
    if sha256(data[NAME]).hexdigest() != SHA256:
        raise ValueError('OCR asset changed while building')
    notice = ('NoteScope optional title card reader\n'
              'NoteScope helper files are MIT licensed.\n'
              'PP-OCRv5_mobile_rec by PaddleOCR, Apache License 2.0\n'
              'https://huggingface.co/PaddlePaddle/PP-OCRv5_mobile_rec\n'
              'ONNX conversion by RapidAI / RapidOCR, Apache License 2.0. Unmodified.\n'
              'https://github.com/RapidAI/RapidOCR/blob/main/python/rapidocr/default_models.yaml\n'
              + URL + '\nSHA256  ' + SHA256 + '\n'
              + ''.join(key + '  ' + BASE + value[0] + '\n' for key,value in SOURCES.items()))
    data['NOTICE.txt'] = notice.encode('utf8')
    data['SHA256SUMS.txt'] = ''.join(sha256(v).hexdigest()+'  '+k+'\n'
                                     for k,v in sorted(data.items())).encode('utf8')
    return data


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('sources',type=Path,help='folder with '+NAME+' and both *-LICENSE files')
    ap.add_argument('output',type=Path,help='new ZIP file')
    args = ap.parse_args()
    files = contents(args.sources)
    with zipfile.ZipFile(args.output,'x') as archive:
        for name, raw in sorted(files.items()):
            entry = zipfile.ZipInfo('Cards/'+name, date_time=(2026,12,26,0,0,0))
            entry.create_system = 3
            entry.external_attr = (stat.S_IFREG|0o644)<<16
            archive.writestr(entry,raw,compress_type=zipfile.ZIP_DEFLATED,compresslevel=6)
    with zipfile.ZipFile(args.output) as archive:
        for name, raw in files.items():
            if archive.read('Cards/'+name) != raw:
                raise ValueError('Verification failed for '+name)
    print(len(files),'verified files')
