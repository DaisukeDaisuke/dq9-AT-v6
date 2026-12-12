"""Reproduce fixed-bank graph used for the adapted audit; diagnostic only."""
from species_adapted import *
def export_fixed(path=P/'species_adapted_fixed.onnx'):
    with np.load(P/WEIGHTS,allow_pickle=False) as w:ids,bank,valid,A,c=(w[k] for k in ('ids','bank','valid','adapter','foreground'))
    g=next(v for k,v in fields((P/ENC).read_bytes()) if k==7)
    ns=[v for k,v in fields(g) if k==1]
    ini={'sa_A':A,'sa_eps':np.array(1e-8,np.float32),'sa_ax':np.array([1],np.int64),
         'sa_bank':bank.reshape(-1,bank.shape[-1]).T.copy(),'sa_valid':valid.astype(np.float32),'sa_floor':np.array(-2,np.float32),'sa_zero':np.array(0,np.float32),
         'sa_shape':np.array([-1,len(ids),bank.shape[1]],np.int64),
         'sa_w':c[:-1,None].copy(),'sa_b':np.array([c[-1]],np.float32)}
    ns.extend([node('MatMul',['embedding','sa_A'],'sa_a'),
               node('Mul',['sa_a','sa_a'],'sa_sq'),
               node('ReduceSum',['sa_sq','sa_ax'],'sa_norm2',keepdims=1),
               node('Max',['sa_norm2','sa_eps'],'sa_safe'),
               node('Sqrt',['sa_safe'],'sa_norm'),
               node('Div',['sa_a','sa_norm'],'sa_q'),
               node('MatMul',['sa_q','sa_bank'],'sa_dot'),
               node('Reshape',['sa_dot','sa_shape'],'sa_views'),
               node('Greater',['sa_valid','sa_zero'],'sa_valid_bool'),
               node('Where',['sa_valid_bool','sa_views','sa_floor'],'sa_mask'),
               node('ReduceMax',['sa_mask'],'candidate_scores',axes=[2],keepdims=0),
               node('MatMul',['sa_q','sa_w'],'sa_raw_foreground'),
               node('Add',['sa_raw_foreground','sa_b'],'sa_fg2'),
               node('Squeeze',['sa_fg2','sa_ax'],'foreground')])
    graph=b''.join(bs(1,n) for n in ns)+bs(2,'External ROI adapted teacher and direct foreground head')
    graph+=b''.join(bs(5,v) for k,v in fields(g) if k==5)
    graph+=b''.join(bs(5,tensor(k,v)) for k,v in ini.items())
    graph+=bs(11,value('roi_frames',['N',9,24,24]))
    graph+=bs(12,value('candidate_scores',['N',len(ids)]))+bs(12,value('foreground',['N']))
    path.write_bytes(vi(1,8)+bs(7,graph)+bs(8,vi(2,13)))
    print(hashlib.sha256(path.read_bytes()).hexdigest())
class Fixed(Adapted):
    def __init__(self):
        with np.load(P/WEIGHTS,allow_pickle=False) as w:self.ids=w['ids'].tolist()
        self.rt=Runtime(P/'species_adapted_fixed.onnx',2)
    def scores(self,im,ds):
        if not ds:return
        x=np.stack([q['_crop'] if '_crop' in q else crop(im,q['box']) for q in ds])
        y=self.rt.run({'roi_frames':x},['candidate_scores','foreground'])
        for q,s,fg in zip(ds,y['candidate_scores'],y['foreground']):
            q.update(candidate_scores={str(i):float(v) for i,v in zip(self.ids,s)},foreground=float(fg),background_similarity=1-float(fg))
if __name__=='__main__':export_fixed()