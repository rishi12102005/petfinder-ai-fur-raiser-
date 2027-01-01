"""Embed the optional PE-Core recipe in the main notebook without importing repository code at runtime.

The normal cell rebuilds features. --replay runs just the added cell locally using the existing
development features, after checking their identity and the network. Other cells keep their outputs.
"""
import ast
import hashlib
import json
import sys
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BOOK = ROOT / 'notebooks/petfinder_fundraising_model.ipynb'
TAG = 'closer-export'


def source(name):
    return (ROOT / 'tools' / (name+'.py')).read_text(encoding='utf8')


def definition(name, symbol):
    text = source(name)
    item = next(n for n in ast.parse(text).body if getattr(n,'name',None)==symbol)
    return ast.get_source_segment(text, item)


def recipe():
    screen = source('screen_encoders')
    head = source('build_encoder_head')
    pe = textwrap.dedent(screen.split("if name == 'pe':",1)[1].split('    from transformers',1)[0].split('\n',1)[1])
    export = definition('export_encoder','main').replace('def main():','def export_pe():')
    export = export.replace('onnx.save(small, TARGET)',"onnx.save(small, OUT / 'pe.onnx')").replace('os.path.getsize(TARGET)',"os.path.getsize(OUT / 'pe.onnx')")
    train = definition('build_encoder_head','main').replace('def main():','def train_pe():')
    train = train.replace('rows = development_rows()', 'rows = adopt_df')
    train = train.replace("    with np.load(DATA / 'review/student_run/photo_risk.npz') as saved:\n        profile = saved['profile']", '    profile = oof_lgb')
    train = train.replace("(APP / 'models/photo_model.json')","(OUT_DIR / 'photo_model.json')")
    train = train.replace("    assert hashlib.sha256(data).hexdigest() == GATED_SHA256, 'not the file that passed the gate'",
                          "    network_hash = hashlib.sha256(data).hexdigest()\n    print('Matches released encoder:', network_hash == GATED_SHA256)")
    train = train.replace('sha256=GATED_SHA256','sha256=network_hash')
    chunks = ["""import os, hashlib, json, tempfile
from pathlib import Path
import torch, timm, onnx, onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper
from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits
import numpy as np
CS = (0.0001, 0.0003, 0.001)
HALF = ((0.5,)*3, (0.5,)*3)
TARGET = OUT_DIR / 'encoder'
""",next(s for s in head.splitlines() if s.startswith('GATED_SHA256 =')),
              next(s for s in head.splitlines() if s.startswith('PART =')),
              'def encoder(name):\n'+textwrap.indent(pe,'    '),
              definition('export_encoder','Browser'),definition('export_encoder','halve_floats'),export,
              definition('ceiling_test','linear'),definition('build_encoder_head','choose_c'),train,
              """with tempfile.TemporaryDirectory() as tmp, threadpool_limits(limits=1,user_api='blas'):
    OUT = Path(tmp)
    if replay is None:
        export_pe()
        session = ort.InferenceSession(str(OUT / 'pe.onnx'), providers=['CPUExecutionProvider'])
        features = np.zeros((len(adopt_df),768), dtype='float32')
        first = {i:path for i, number, path in pet_photos if number == 1}
        for i in np.flatnonzero(adopt_df.PhotoAmt.to_numpy()>0):
            pixels = photo_input(load_rgb(first[i]))[None].astype('float32')
            features[i] = session.run(None, {'pixels':pixels})[0][0]
        del session
        np.save(OUT / 'pe_browser.npy', features)
        print('Rebuilt the encoder and all first-photo vectors.')
    else:
        import shutil
        for path in ['pe_browser.npy','pe.onnx']:
            shutil.copyfile(replay / path, OUT / path)
        print('Local incremental run using cached PE-Core vectors and ONNX. Full training has not been rerun.')
    train_pe()
    # Match the app when there is no first photo. Earlier tables show the original stack.
    available = adopt_df.PhotoAmt.to_numpy()>0
    for label, p in [('Standard', with_photo), ('Closer', np.load(OUT/'photo_risk.npz')['with_photo'])]:
        scores = np.where(available,p,oof_lgb)
        print(label, 'with profile fallback', 'AUC %.6f' % roc_auc_score(y_adopt,scores),
              'Brier %.6f' % np.mean((scores-y_adopt)**2))"""]
    return "def build_closer(replay=None):\n"+textwrap.indent('\n\n'.join(chunks),'    ')+"\n\nbuild_closer(globals().get('PE_REPLAY'))"


def main():
    import nbformat as nb
    book = nb.read(BOOK,as_version=4)
    book.cells = [c for c in book.cells if TAG not in c.metadata.get('tags',[])]
    intro = nb.v4.new_markdown_cell("""## Optional closer photo check and missing-photo evaluation

The final comparison below supersedes the earlier photo-fusion table for deployment. Without a first photo, the visitor sees the profile score. The optional model uses the first picture of each listing, leaving funding rules independent of photo content. Both photo comparisons assume all available images pass the input checks. Actual visitors choose whether to download either network.

The default path exports the pinned PE-Core image tower, extracts features through the browser ONNX graph and fits the head. It needs timm, ONNX Runtime with MatMulNBitsQuantizer, the original photos and access to the pinned pretrained weights. CPU feature extraction may take hours. Only the exported encoder directory belongs in the app. Recheck browser parity after rebuilding. Predictions use grouped development folds with shared upstream fits, so these are development estimates.""")
    cell = nb.v4.new_code_cell(recipe())
    for i,c in enumerate((intro,cell)):
        c.metadata.tags = [TAG]
        c.id = f'closer-export-{i}'
    compile(cell.source,'closer-export','exec')
    if '--replay' in sys.argv:
        from verify_run import development_rows, DATA, APP
        import numpy as np
        import io,contextlib,shutil
        where = DATA/'review/encoders'
        expected = json.loads((APP/'models/encoder/head.json').read_text())
        assert hashlib.sha256((where/'pe.onnx').read_bytes()).hexdigest()==expected['sha256']
        rows = development_rows()
        features = np.load(where/'pe_browser.npy',mmap_mode='r')
        assert features.shape==(len(rows),768) and not features[rows.PhotoAmt.to_numpy()==0].any()
        saved = np.load(DATA/'review/student_run/photo_risk.npz')
        dest = DATA/'review/notebook_closer_replay'
        dest.mkdir(exist_ok=True)
        shutil.copyfile(APP/'models/photo_model.json',dest/'photo_model.json')
        ns = dict(adopt_df=rows,y_adopt=(rows.AdoptionSpeed>=3).to_numpy(int),oof_lgb=saved['profile'],
                  with_photo=saved['with_photo'],OUT_DIR=dest,PE_REPLAY=where)
        capture = io.StringIO()
        with contextlib.redirect_stdout(capture):
            exec(cell.source,ns)
        actual = json.loads((dest/'encoder/head.json').read_text())
        assert actual['sha256']==expected['sha256']
        from scipy.special import expit, logit
        def predict(meta):
            shift = np.clip(features @ np.asarray(meta['weights']) + meta['bias'],meta['low'],meta['high'])
            h = meta['risk_head']
            p = expit(h['intercept'] + h['coef_profile']*logit(saved['profile']) + h['coef_photo']*shift)
            return shift, p
        sa, pa = predict(actual)
        sb, pb = predict(expected)
        has = rows.PhotoAmt.to_numpy()>0
        gap = float(np.max(abs(pa[has]-pb[has])))
        shift_gap = float(np.max(abs(sa[has]-sb[has])))
        # Validate the actual model outputs, including centring and clipping.
        assert shift_gap < .02 and gap < .001, (shift_gap,gap)
        print('Maximum shift and probability differences against release:',shift_gap,gap)
        cell.execution_count = max(c.execution_count or 0 for c in book.cells if c.cell_type=='code')+1
        cell.outputs=[nb.v4.new_output('stream',name='stdout',text=capture.getvalue())]
        print(capture.getvalue())
    book.cells.extend([intro,cell])
    nb.validate(book)
    nb.write(book,BOOK)


if __name__=='__main__':
    main()
