"""Confirm the final exported graphs, not merely the NumPy fitting equations."""
import repair as r
from size_probe import np,cv2,Runtime
import json
P=r.P;e=r.e;GATE=(.625,.11544733494520187)
def main():
    cv2.setNumThreads(1);B=e.banks();groups=json.loads((P/'scale_labels.json').read_text())['groups'];raw=r.eval_model(P/'repaired_fused.onnx',B,groups,GATE);ds=r.filt(raw,GATE);m=e.metrics(groups,ds);a=json.loads((P/'species_adapter.json').read_text())['after'];assert all(m[k]['both']['tp']==a[k]['both']['tp'] and m[k]['roi']['fp']==a[k]['roi']['fp'] for k in m)
    name='elafita';b=np.load(e.S/f'bank-{name}.npz');v=b['valid'];x=np.zeros((*v.shape,9,24,24),np.float32);x[v]=b['x'].astype(np.float32)/255;v,z=B[name];args=dict(frames=e.rf.tensor(r.clip(195000,197070)),threshold=np.array([-100],np.float32),**e.rf.st0(),teacher_valid=v,candidate_ids=np.array(e.IDS[name],np.int64));R=Runtime(P/'repaired_raw_teacher.onnx',2);C=Runtime(P/'repaired_fused.onnx',2);y=R.run(dict(args,teacher_frames=x),e.rf.FULL);q=C.run(dict(args,teacher_embedding=z),e.rf.FULL);R.close();C.close();np.testing.assert_allclose(y['candidate_scores'],q['candidate_scores'],atol=4e-5);np.testing.assert_array_equal(y['species_id'],q['species_id']);r.dump('verified_models.json',dict(groups=m,raw_teacher_parity_max_abs=float(np.max(np.abs(y['candidate_scores']-q['candidate_scores']))),fixture=e.physical_policy([d for d in e.rf.convert(y) if e.rf.passgate(d,GATE)])));print('VERIFIED',flush=True)
if __name__=='__main__':main()