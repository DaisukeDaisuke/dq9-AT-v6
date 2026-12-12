"""Direct ONNX surgery; no gradient/optimizer. Use preserved proto helpers.
Outputs species_id=-1 for abstention, never a fabricated species.
The optional ROI residual is experimental, not a replacement for baseline.
"""
from pathlib import Path
import numpy as np
from baseline import P,K,load_support
from proto import node,tensor
fields,bs,vi,value,_=load_support(K)

def names(n):
    return [v.decode() for k,v in fields(n) if k==1],[v.decode() for k,v in fields(n) if k==2]
def rename(n,old,new):
    return b''.join(vi(k,v) if isinstance(v,int) else bs(k,new if k==2 and v==old.encode() else v) for k,v in fields(n))
def write_graph(src,dst,transform):
    dst.write_bytes(b''.join(bs(k,transform(v)) if k==7 else vi(k,v) if isinstance(v,int) else bs(k,v) for k,v in fields(src.read_bytes())))
def pack_graph(g,ns,ini,outputs=(),inputs=()):
    return (b''.join(bs(1,n) for n in ns)+
            b''.join(vi(k,v) if isinstance(v,int) else bs(k,v) for k,v in fields(g) if k!=1)+
            b''.join(bs(5,tensor(k,v)) for k,v in ini.items())+
            b''.join(bs(11,v) for v in inputs)+b''.join(bs(12,v) for v in outputs))
def reject(src,dst,negative):
    def transform(g):
        ns=[rename(v,'species_id','raw_species_id') if names(v)[1]==['species_id'] else v for k,v in fields(g) if k==1]
        ini={'os_dummy':np.full((96,1),-2,np.float32),'os_k':np.array([2],np.int64),
             'os_index1':np.array(1,np.int64),'os_unknown_id':np.array(-1,np.int64),
             'os_zero_id':np.array(0,np.int64),'os_negatives':negative.T.astype(np.float32),
             'min_species_similarity':np.array(.20,np.float32),
             'min_species_margin':np.array(.025,np.float32),
             'background_discount':np.array(.35,np.float32)}
        def n(op,ins,out,**attrs):ns.append(node(op,ins,out,**attrs))
        n('Concat',['candidate_scores','os_dummy'],'os_augmented',axis=1)
        ns.append(bs(1,'os_augmented')+bs(1,'os_k')+bs(2,'os_top_values')+bs(2,'os_top_indices')+bs(4,'TopK')+bs(5,bs(1,'axis')+vi(3,1)+vi(20,2)))
        n('Gather',['os_top_values','os_index1'],'os_second',axis=1)
        n('Sub',['best_score','os_second'],'species_margin')
        n('Add',['os_second','min_species_margin'],'os_margin_floor')
        n('MatMul',['v10190','os_negatives'],'os_bg_scores')
        n('ReduceMax',['os_bg_scores'],'background_similarity',axes=[1],keepdims=0)
        n('Sub',['background_similarity','background_discount'],'os_bg_floor')
        n('Max',['min_species_similarity','os_margin_floor','os_bg_floor'],'unknown_score')
        n('Greater',['best_score','unknown_score'],'os_accept')
        n('Greater',['raw_species_id','os_zero_id'],'os_id_ok')
        n('And',['os_accept','os_id_ok'],'os_accept_id')
        n('And',['valid','os_accept_id'],'species_known')
        n('Where',['species_known','raw_species_id','os_unknown_id'],'species_id')
        outs=[value('species_known',[96],9),value('species_margin',[96]),value('background_similarity',[96]),value('unknown_score',[96])]
        inp=[value(k,[]) for k in ('min_species_similarity','min_species_margin','background_discount')]
        return pack_graph(g,ns,ini,outs,inp)
    write_graph(src,dst,transform)

def roi_residual(src,dst,pools,tau=40.,gp=.55,gn=.35):
    def transform(g):
        ns=[];ini={}
        specs={16:('v2508','v2512','v2522'),32:('v2530','v2534','v2544'),64:('v2552','v2556','v2566')}
        # Existing norm has shape [1,1,H,W]. New radial units are much narrower
        # than the original and do not replace box regression outputs.
        ini['rta_tau']=np.array(tau,np.float32);ini['rta_zero']=np.array(0.,np.float32)
        ini['rta_presence_only']=np.array([1,0,0,0,0],np.float32).reshape(1,5,1,1)
        for k,v in fields(g):
            if k!=1:continue
            out=names(v)[1]
            s=next((s for s,(_,_,h) in specs.items() if out==[h]),None)
            if s is None:ns.append(v);continue
            x,norm,h=specs[s];prefix=f'rta{s}_'
            ns.append(rename(v,h,h+'_before_rta'))
            def n(op,ins,suffix,**attrs):
                dst=prefix+suffix;ns.append(node(op,ins,dst,**attrs));return dst
            nm=n('Div',[norm,'rta_tau'],'norm')
            contributions=[]
            for label,z,gain in zip(('positive','negative'),pools[s],(gp,-gn)):
                if not len(z):continue
                w=prefix+label+'_w';b=prefix+label+'_b';weight=prefix+label+'_gain'
                ini[w]=(2*z/tau).astype(np.float32)[:,:,None,None]
                ini[b]=(-(z*z).sum(1)/tau).astype(np.float32)
                ini[weight]=np.array(gain,np.float32)
                v0=n('Conv',[x,w,b],label+'_dot',kernel_shape=[1,1])
                v1=n('Sub',[v0,nm],label+'_distance')
                v2=n('Min',[v1,'rta_zero'],label+'_clamp')
                v3=n('Exp',[v2],label+'_rbf')
                v4=n('ReduceMax',[v3],label+'_max',axes=[1],keepdims=1)
                contributions.append(n('Mul',[v4,weight],label+'_residual'))
            d=contributions[0] if len(contributions)==1 else n('Add',contributions,'residual')
            dd=n('Mul',[d,'rta_presence_only'],'presence_delta')
            ns.append(node('Add',[h+'_before_rta',dd],h))
        return pack_graph(g,ns,ini)
    write_graph(src,dst,transform)

def roi_cosine(src,dst,pools,tau=.4,gp=1.,gn=.7):
    """Scale-normalized RBFs: direct convolution weights are unit prototypes.
    Preserve k16 and every original position/size regression coefficient.
    """
    def transform(g):
        ns=[];ini={}
        specs={32:('v2530','v2534','v2544'),64:('v2552','v2556','v2566')}
        ini['cos_eps']=np.array(1e-12,np.float32)
        ini['cos_zero']=np.array(0.,np.float32)
        ini['cos_shift']=np.array(2/tau,np.float32)
        ini['cos_presence_only']=np.array([1,0,0,0,0],np.float32).reshape(1,5,1,1)
        for k,v in fields(g):
            if k!=1:continue
            out=names(v)[1]
            s=next((s for s,(_,_,h) in specs.items() if out==[h]),None)
            if s is None:ns.append(v);continue
            x,norm,h=specs[s];prefix=f'cos{s}_'
            ns.append(rename(v,h,h+'_before_cos'))
            def n(op,ins,suffix,**attrs):
                dst=prefix+suffix;ns.append(node(op,ins,dst,**attrs));return dst
            normsafe=n('Max',[norm,'cos_eps'],'norm_safe')
            normroot=n('Sqrt',[normsafe],'norm_root')
            unit=n('Div',[x,normroot],'unit')
            contributions=[]
            for label,z,gain in zip(('positive','negative'),pools[s],(gp,-gn)):
                if not len(z):continue
                w=prefix+label+'_w';weight=prefix+label+'_gain'
                unitz=z/np.maximum(np.linalg.norm(z,axis=1,keepdims=True),1e-6)
                ini[w]=(2*unitz/tau).astype(np.float32)[:,:,None,None]
                ini[weight]=np.array(gain,np.float32)
                v0=n('Conv',[unit,w],label+'_dot',kernel_shape=[1,1])
                v1=n('Sub',[v0,'cos_shift'],label+'_distance')
                v2=n('Min',[v1,'cos_zero'],label+'_clamp')
                v3=n('Exp',[v2],label+'_rbf')
                v4=n('ReduceMax',[v3],label+'_max',axes=[1],keepdims=1)
                contributions.append(n('Mul',[v4,weight],label+'_residual'))
            d=contributions[0] if len(contributions)==1 else n('Add',contributions,'residual')
            dd=n('Mul',[d,'cos_presence_only'],'presence_delta')
            ns.append(node('Add',[h+'_before_cos',dd],h))
        return pack_graph(g,ns,ini)
    write_graph(src,dst,transform)

if __name__=='__main__':
    bank=np.load(P/'new_basis.npz')
    neg=bank['negative_species']
    pools={s:(bank[f'{s}_positive'],bank[f'{s}_negative']) for s in (16,32,64)}
    for n in ('rta_refined.onnx','rta_refined_raw_teacher.onnx'):
        reject(P/n,P/('open_'+n),neg)
        roi_residual(P/n,P/('experimental_'+n),pools)
        reject(P/('experimental_'+n),P/('experimental_open_'+n),neg)
    roi_residual(P/'rta_refined_detector.onnx',P/'experimental_rta_refined_detector.onnx',pools)
    if (P/'expanded_basis.npz').exists():
        expanded=np.load(P/'expanded_basis.npz')
        p2={s:(expanded[f'{s}_positive'],expanded[f'{s}_negative']) for s in (32,64)}
        roi_cosine(P/'rta_refined_detector.onnx',P/'cosine_rta_refined_detector.onnx',p2)
        for n in ('rta_refined.onnx','rta_refined_raw_teacher.onnx'):
            roi_cosine(P/n,P/('cosine_'+n),p2)
            reject(P/('cosine_'+n),P/('cosine_open_'+n),neg)