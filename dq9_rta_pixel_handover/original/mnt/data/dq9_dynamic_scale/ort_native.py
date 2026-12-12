"""Linux ONNX Runtime 1.21 C API binding for test harness (not deployment).
Indices from microsoft/onnxruntime v1.21.0 onnxruntime_c_api.h, OrtApi.
Uses only documented C API, exact ABI version 21; no Python wheel needed.
"""
import ctypes as C,numpy as np
P=C.c_void_p;I=C.c_int;S=C.c_size_t;Q=C.c_int64;CP=C.c_char_p

class Runtime:
    def __init__(self,path,threads=2):
        self.lib=C.CDLL('libonnxruntime.so.1.21');self.lib.OrtGetApiBase.restype=C.POINTER(P);base=self.lib.OrtGetApiBase();self.version=C.CFUNCTYPE(CP)(base[1])().decode();assert self.version.startswith('1.21.'),self.version
        self.api=C.CFUNCTYPE(C.POINTER(P),C.c_uint32)(base[0])(21);assert self.api
        self.env=P();self.opt=P();self.sess=P();self.mem=P()
        self.call(3,[I,CP,C.POINTER(P)],2,b'dq9',C.byref(self.env));self.call(10,[C.POINTER(P)],C.byref(self.opt));self.call(24,[P,I],self.opt,threads);self.call(25,[P,I],self.opt,1);self.call(7,[P,CP,P,C.POINTER(P)],self.env,str(path).encode(),self.opt,C.byref(self.sess));self.call(69,[I,I,C.POINTER(P)],1,0,C.byref(self.mem))
    def fn(self,n,ret,*args):return C.CFUNCTYPE(ret,*args)(self.api[n])
    def call(self,n,types,*args):
        r=self.fn(n,P,*types)(*args)
        if r:
            msg=self.fn(2,CP,P)(r).decode();self.fn(93,None,P)(r);raise RuntimeError(msg)
    def run(self,inputs,outputs):
        vals=[];keep=[];out=(P*len(outputs))()
        try:
            for x in inputs.values():
                x=np.ascontiguousarray(x);keep.append(x);dims=(Q*x.ndim)(*x.shape);v=P();dt={np.dtype('float32'):1,np.dtype('int64'):7,np.dtype('bool'):9}[x.dtype];self.call(49,[P,P,S,C.POINTER(Q),S,I,C.POINTER(P)],self.mem,x.ctypes.data,x.nbytes,dims,x.ndim,dt,C.byref(v));vals.append(v)
            names=(CP*len(vals))(*[k.encode() for k in inputs]);ons=(CP*len(outputs))(*[k.encode() for k in outputs]);self.call(9,[P,P,C.POINTER(CP),C.POINTER(P),S,C.POINTER(CP),S,C.POINTER(P)],self.sess,None,names,(P*len(vals))(*vals),len(vals),ons,len(outputs),out)
            result={}
            for k,v in zip(outputs,out):
                info=P();self.call(65,[P,C.POINTER(P)],v,C.byref(info));rank=S();dt=I();self.call(61,[P,C.POINTER(S)],info,C.byref(rank));dims=(Q*rank.value)();self.call(62,[P,C.POINTER(Q),S],info,dims,rank.value);self.call(60,[P,C.POINTER(I)],info,C.byref(dt));self.fn(99,None,P)(info);ptr=P();self.call(51,[P,C.POINTER(P)],v,C.byref(ptr));ctype={1:C.c_float,7:Q,9:C.c_bool}[dt.value];n=int(np.prod(list(dims),dtype=np.int64));result[k]=np.ctypeslib.as_array((ctype*n).from_address(ptr.value)).reshape(tuple(dims)).copy()
            return result
        finally:
            for v in vals+list(out):
                if v:self.fn(96,None,P)(v)
    def close(self):
        for i,v in [(95,self.sess),(94,self.mem),(100,self.opt),(92,self.env)]:
            if v:self.fn(i,None,P)(v)