"""Small ONNX writer (opset 13). No optimizer or trainable runtime."""
import numpy as np,struct
from proto import vi,bs,var,value

def tensor(name,a):
    a=np.asarray(a);dt=7 if a.dtype.kind in 'iu' else 9 if a.dtype.kind=='b' else 1;a=np.asarray(a,dtype={7:'<i8',9:'?',1:'<f4'}[dt])
    return b''.join(vi(1,n) for n in a.shape)+vi(2,dt)+bs(8,name)+bs(9,a.tobytes())

class Graph:
    def __init__(self,name):self.name=name;self.nodes=[];self.ini={};self.n=0
    def c(self,name,a):self.ini[name]=np.asarray(a);return name
    def constant(self,a):self.n+=1;return self.c('c'+str(self.n),a)
    def op(self,op,*ins,out=None,**attrs):
        self.n+=1;out=out or 'v'+str(self.n);outs=[out] if isinstance(out,str) else list(out)
        n=b''.join(bs(1,x) for x in ins)+b''.join(bs(2,x) for x in outs)+bs(3,f'{op}_{self.n}')+bs(4,op)
        for k,v in attrs.items():
            a=bs(1,k)
            if isinstance(v,(tuple,list)):a+=b''.join(vi(8,x) for x in v)+vi(20,7)
            elif isinstance(v,float):a+=var(2<<3|5)+struct.pack('<f',v)+vi(20,1)
            elif isinstance(v,str):a+=bs(4,v)+vi(20,3)
            else:a+=vi(3,v)+vi(20,2)
            n+=bs(5,a)
        self.nodes.append(n);return out
    def save(self,path,inputs,outputs):
        graph=b''.join(bs(1,x) for x in self.nodes)+bs(2,self.name)+b''.join(bs(5,tensor(k,v)) for k,v in self.ini.items())+b''.join(bs(11,value(*v)) for v in inputs)+b''.join(bs(12,value(*v)) for v in outputs)
        model=vi(1,8)+bs(2,'DQ9 analytic neural networks')+bs(7,graph)+bs(8,vi(2,13));path.write_bytes(model)
        import torch
        torch._C._check_onnx_proto(model)
        return {'nodes':len(self.nodes),'bytes':len(model),'opset':13}