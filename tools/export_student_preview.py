"""Build an isolated browser preview from cross-fitted V2 teacher predictions."""
import hashlib
import json
import shutil
import numpy as np
from scipy.special import logit
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from verify_run import APP, DATA, development_rows


def main(v3=False):
    review = DATA/'review'
    rows = development_rows()
    has = rows.PhotoAmt.to_numpy() > 0
    features, = (review/'encoders/int4_block128').rglob('pe_browser.npy')
    model = (features.parent.parent/'candidate.onnx').read_bytes()
    digest = hashlib.sha256(model).hexdigest()
    assert digest == features.parent.name
    x = np.load(features)[has]
    with np.load(review/'v2_student/oof.npz') as scores:
        np.testing.assert_array_equal(scores['pet'],rows.PetID.to_numpy(str))
        profile = logit(scores['profile'][has])
        target = logit(scores['joint'][has])
    if v3:
        with np.load(review/'v3_time_text/oof.npz') as teacher:
            np.testing.assert_array_equal(teacher['pet'],rows.PetID.to_numpy(str))
            target = logit(teacher['combined'][has])
    scaler = StandardScaler()
    design = np.column_stack([30*profile,scaler.fit_transform(x)])
    fit = Ridge(alpha=1500).fit(design,target)
    weights = fit.coef_[1:]/scaler.scale_
    bias = float(fit.intercept_-scaler.mean_@weights)
    shift = x@weights+bias
    assert np.max(np.abs(shift)) < 40
    np.testing.assert_allclose(shift+30*fit.coef_[0]*profile,fit.predict(design),atol=1e-5)
    dest = review/('v3_preview' if v3 else 'student_preview')
    shutil.copytree(APP,dest,ignore=shutil.ignore_patterns('pe-*.bin'))
    folder = dest/'models/encoder'
    head = folder/'head.json'
    meta = json.loads(head.read_bytes())
    size = 24*1024*1024
    parts = []
    for offset in range(0,len(model),size):
        parts.append(f'pe-{len(parts)}.bin')
        (folder/parts[-1]).write_bytes(model[offset:offset+size])
    meta.update(parts=parts,bytes=len(model),sha256=digest,weights=weights.tolist(),bias=bias,
                low=-40,high=40,risk_head=dict(intercept=0,coef_profile=30*fit.coef_[0],coef_photo=1))
    head.write_text(json.dumps(meta,allow_nan=False),encoding='utf8')
    page = dest/'index.html'
    page.write_bytes(page.read_bytes().replace(b'98 MB',b'52 MB'))
    script = dest/'src/main.js'
    source = script.read_text(encoding='utf8')
    source = source.replace('98 * closerPct','52 * closerPct').replace('98 MB','52 MB')
    source = source.replace('It ranked pets slightly better in our study and can use over 600 MB of memory.',
                            'Experimental model. Memory needs vary by device.').replace('80 seconds','42 seconds')
    start = 'const closer = photo?.closer;'
    expression = 'riskWithPhoto(plan.longStayProb, closer?.riskShift ?? photo.riskShift, closer?.head ?? photoMeta.risk_head)'
    assert source.count(start)==source.count(expression)==1
    if not v3:
        source = source.replace(expression,'photoEstimate()').replace(start,start+"""
  function photoEstimate() {
    const standard = riskWithPhoto(plan.longStayProb, photo.riskShift, photoMeta.risk_head);
    if (!closer) return standard;
    const student = riskWithPhoto(plan.longStayProb, closer.riskShift, closer.head);
    const puppy = +currentProfile.Type === 1 && +currentProfile.Quantity === 1 && +currentProfile.Age < 4;
    return puppy ? (standard + student) / 2 : student;
  }""")
    if v3:
        source = source.replace('Experimental model.', 'Experimental V3 preview. Accuracy has not been independently verified.')
    script.write_text(source,encoding='utf8')
    print(dest, len(model), len(parts))


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        import sys
        main('--v3' in sys.argv)
