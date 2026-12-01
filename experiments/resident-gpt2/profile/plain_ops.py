"""Attribute selected eager expressions on the original execution path."""
import ast
import ctypes
import importlib.machinery
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
import numpy as np

mode, work, output = sys.argv[1:]
kineto = mode == 'torch-kineto'
if kineto: mode = 'torch'
work = Path(work).resolve()
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import plain

# Match assignments within the specific library/module functions.
rules = {
 'Attention': {'qkv':'qkv', 'q, k, v':'qk','scores':'qk','visible':'softmax','exp':'softmax','probs':'softmax','context':'pv'},
 'FlaxGPT2Attention': {'qkv_out':'qkv','query, key, value':'qk','query':'qk','key':'qk','value':'qk','causal_mask':'softmax','attention_mask':'softmax','attention_bias':'softmax','attn_output':'pv'},
 'FlaxGPT2Module': {'input_embeds':'embedding','position_embeds':'embedding'},
}
active=False
def instrument(tree, fullname):
    for cls in ast.walk(tree):
        if not isinstance(cls,ast.ClassDef):continue
        for fn in cls.body:
            if not isinstance(fn,ast.FunctionDef) or fn.name not in ('__call__','forward'):continue
            for node in ast.walk(fn):
                if not isinstance(node,(ast.Assign,ast.Return)):continue
                v=node.value
                if v is None:continue
                dest=ast.unparse(node.targets[0]).strip('()') if isinstance(node,ast.Assign) else ''
                expr=ast.unparse(v)
                name=cls.name
                label=rules.get(name,{}).get(dest)
                if name=='FlaxGPT2Attention' and 'self.c_proj(' in expr:label='att_out'
                if name=='FlaxGPT2Attention' and 'dropout' in expr:label=None
                if name=='FlaxGPT2Block' and 'residual' in expr and '+' in expr:label='residual'
                if name in ('FlaxGPT2Block','FlaxGPT2Module') and expr.startswith('self.ln_'):label='norm'
                if name=='FlaxGPT2Module' and expr=='input_embeds + position_embeds':label='embedding'
                if name=='FlaxGPT2MLP':label={'self.c_fc':'mlp_up','self.c_proj':'mlp_down','self.act':'gelu'}.get(expr.split('(')[0])
                if name=='FlaxGPT2LMHeadModule' and dest=='lm_logits':label='lm'
                if name=='Attention' and expr.startswith('self.c_proj('):label='att_out'
                if label:node.value=wrap(label,v)
    if fullname=='flax.linen.attention':
        fn=next(n for n in tree.body if getattr(n,'name','')=='dot_product_attention_weights')
        for n in ast.walk(fn):
            if isinstance(n,ast.Assign) and ast.unparse(n.targets[0]) in ('query','attn_weights'):
                n.value=wrap('qk' if 'einsum(' in ast.unparse(n.value) or ast.unparse(n.targets[0])=='query' else 'softmax',n.value)
    if fullname in ('gpt2_model','plain_resident_profile'):
        class Torch(ast.NodeTransformer):
            def visit_Call(self,n):
                n=self.generic_visit(n)
                expr=ast.unparse(n.func)
                key={'self.ln_1':'norm','self.ln_2':'norm','model.ln_f':'norm','self.c_fc':'mlp_up','F.gelu':'gelu','torch.nn.functional.linear':'lm','self.c_proj':'mlp_down','model.wte':'embedding'}
                # Attention projection already timed by its enclosing return.
                if expr in key and not (expr=='self.c_proj' and ast.unparse(n.args[0])=='context'):return wrap(key[expr],n)
                return n
            def visit_BinOp(self,n):
                n=self.generic_visit(n)
                t=ast.unparse(n)
                if isinstance(n.op,ast.Add) and (t.startswith('x + self.') or t.startswith('timed(') and 'model.wpe' in t):
                    return ast.copy_location(ast.Call(ast.Name('profile_add',ast.Load()), [ast.Constant('residual' if t.startswith('x + self.') else 'embedding'), n.left, n.right], []),n)
                return n
        Torch().visit(tree)
    if fullname=='plain_resident_profile':
        for n in ast.walk(tree):
            if isinstance(n,ast.Assign) and ast.unparse(n.targets[0])=='ids' and ('argmax' in ast.unparse(n.value)):n.value=wrap('decode',n.value)
    return ast.fix_missing_locations(tree)

def wrap(label, value):
    return ast.copy_location(ast.Call(ast.Name('timed',ast.Load()),[ast.Constant(label),ast.Lambda(ast.arguments([],[],None,[],[],None,[]),value)],[]),value)

# Nested expressions subtract time booked by inner scopes.

def timed(label,fn):
    if not active:return fn()
    sync()
    before=sum(elapsed.values())
    start=time.monotonic_ns()
    result=fn()
    sync()
    elapsed[label]+=(time.monotonic_ns()-start)/1e6-(sum(elapsed.values())-before)
    return result

targets={'gpt2_model','flax.linen.attention','transformers.models.gpt2.modeling_flax_gpt2'}
original=importlib.machinery.SourceFileLoader.get_code
def get_code(self,fullname):
    if fullname not in targets:return original(self,fullname)
    path=self.get_filename(fullname)
    return compile(instrument(ast.parse(Path(path).read_text()),fullname),path,'exec')
import builtins
def record_kernel_scope(label,fn):
    if not active:return fn()
    with torch.profiler.record_function('bench/'+label):return fn()
builtins.timed=record_kernel_scope if kineto else timed
builtins.profile_add=lambda label,x,y: builtins.timed(label,lambda:x+y)
importlib.machinery.SourceFileLoader.get_code=get_code
scope={'__name__':'plain_resident_profile'}
exec(compile(instrument(ast.parse(Path(plain.__file__).read_text()),'plain_resident_profile'),plain.__file__,'exec'),scope)
run=scope[mode+'_runner'](work,work.parents[1]/'src')
if mode=='torch':
    import torch
    sync=torch.cuda.synchronize
else:
    import jax
    cudart=ctypes.CDLL('/usr/local/cuda/lib64/libcudart.so.12')
    def sync():
        if cudart.cudaDeviceSynchronize():raise RuntimeError('CUDA synchronize failed')
ref=np.load(work/'plain-output.npz')
rows=[]
for i in range(10):
    active=i>=2 and i%2==0
    elapsed=defaultdict(float)
    if kineto and active:
        prof=torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA])
        prof.__enter__()
    start=time.monotonic_ns()
    ids,logits=run()
    ms=(time.monotonic_ns()-start)/1e6
    if kineto and active:
        prof.__exit__(None,None,None)
        for ev in prof.events():
            if not ev.kernels:continue
            scope=ev
            while scope and not scope.name.startswith('bench/'):scope=scope.cpu_parent
            category=scope.name[6:] if scope else 'unattributed'
            elapsed[category]+=sum(k.duration for k in ev.kernels)/1000
        assert elapsed['norm']>0 and elapsed['qkv']>0
    assert np.array_equal(ids,ref['ids']) and np.isfinite(logits).all()
    rows.append(dict(ms=ms,profile=active,stages=dict(elapsed),max_abs=float(np.abs(logits-ref['logits']).max())))
Path(output).write_text(json.dumps(rows,indent=2)+'\n')
