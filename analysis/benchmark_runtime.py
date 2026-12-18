"""Generic CUDA benchmark adapter for the final model implementations.

Supply run(batch) that performs the entire in-device prediction path, and a
preloaded batch of exactly the shared shape. This does not train or load models.
No reported PARSR timing is generated until run with an actual GPU/model.
"""
import time
import numpy as np
import torch
from contextlib import contextmanager

def unique_parameter_count(*modules):
    seen=set();total=0
    for module in modules:
        for p in module.parameters():
            if id(p) not in seen:seen.add(id(p));total+=p.numel()
    return total

@contextmanager
def count_denoiser_calls(module):
    counts={"calls":0}
    def hook(*_):counts["calls"]+=1
    handle=module.register_forward_pre_hook(hook)
    try:yield counts
    finally:handle.remove()

@torch.inference_mode()
def benchmark(run,batch,batch_size=1,warmup=50,iterations=200,repeats=3):
    if not torch.cuda.is_available():raise RuntimeError("A CUDA GPU and actual model are required")
    elapsed=[];wall=[];peaks=[]
    for _ in range(repeats):
        for _ in range(warmup):run(batch)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        for _ in range(iterations):
            begin=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True)
            start=time.perf_counter();begin.record();run(batch);end.record()
            end.synchronize()
            elapsed.append(begin.elapsed_time(end));wall.append((time.perf_counter()-start)*1000)
        peaks.append(torch.cuda.max_memory_allocated()/1e9)
    v=np.asarray(elapsed)
    return {"p50_ms":float(np.median(v)),"p95_ms":float(np.quantile(v,.95)),
            "mean_ms":float(v.mean()),"std_ms":float(v.std(ddof=1)),
            "wall_p50_ms":float(np.median(wall)),
            "maps_s":float(1000*batch_size*len(v)/v.sum()),"peak_allocated_gb":float(max(peaks)),
            "gpu":torch.cuda.get_device_name(),"gpu_total_gb":torch.cuda.get_device_properties(0).total_memory/1e9,
            "torch":torch.__version__,"cuda":torch.version.cuda,
            "batch_size":batch_size,"warmup":warmup,"iterations":iterations,"repeats":repeats}
