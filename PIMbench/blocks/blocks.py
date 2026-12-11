#!/usr/bin/env python3
"""Sequential synthetic CNN block benchmarks; no pretrained model downloads."""
import argparse
import contextlib
import csv
import hashlib
import importlib.metadata
import io
import json
import os
from pathlib import Path
import platform
import re
import statistics
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent

def catalog():
    rows = []
    def add(id, h, cs, category, models=None):
        rows.append(dict(id=id, height=h, width=h, channel_sequence=cs,
                         category=category, model_associations=models or [],
                         adaptation=category if category.startswith('fake') else None))
    for n in (2, 3, 4):
        add(f'fake_block1_h224_d64_n{n}', 224, [64]*(n+1), 'fake_block1')
    for n in (3, 4):
        add(f'fake_block2_h112_n{n}', 112, [64]+[128]*n, 'fake_block2')
    add('model_b2_n2',112,[64,128,128],'model_shape',['VGG13/block2','VGG16/block2','VGG19/block2'])
    for n, model in ((2,'VGG13'),(3,'VGG16'),(4,'VGG19')):
        add(f'model_b3_n{n}',56,[128]+[256]*n,'model_shape',[model+'/block3'])
    for n in (2,3,4):
        for h,d in ((448,64),(112,128),(56,256)):
            add(f'synthetic_h{h}_d{d}_n{n}',h,[d]*(n+1),'synthetic_extra')
    return rows

def fingerprint(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True).encode()).hexdigest()

def reference(x, weights):
    import numpy as np
    stages=[]
    for weight in weights:
        c,h,w=x.shape
        padded=np.pad(x.astype(np.float32),((0,0),(1,1),(1,1)))
        # Independent NumPy spatial loop / channel dot, unlike the backend convolution.
        y=np.zeros((len(weight),h,w),np.float32)
        for a in range(3):
            for b in range(3):
                y += (weight[:,:,a,b].astype(np.float32) @
                      padded[:,a:a+h,b:b+w].reshape(c,-1)).reshape(y.shape)
        x=np.maximum(y,0).astype(np.float16)
        stages.append(x)
    return stages, pool(x)

def pool(x):
    c,h,w=x.shape
    return x.reshape(c,h//2,2,w//2,2).max(axis=(2,4))

def dataset(case, path):
    import numpy as np
    cs=case['channel_sequence'];h=case['height'];w=case['width']
    path.mkdir(parents=True,exist_ok=True)
    if not (path/'input.npy').exists():
        rng=np.random.default_rng(1113)
        x=(rng.standard_normal((cs[0],h,w))*.125).astype(np.float16)
        weights=[(rng.standard_normal((co,ci,3,3))*(2/(9*ci))**.5).astype(np.float16)
                 for ci,co in zip(cs,cs[1:])]
        stages,out=reference(x,weights)
        np.save(path/'input.npy',x)
        for l,(weight,stage) in enumerate(zip(weights,stages)):
            np.save(path/f'weight_{l}.npy',weight);np.save(path/f'conv_{l}_output.npy',stage)
        np.save(path/'output.npy',out)
        (path/'metadata.json').write_text(json.dumps(dict(seed=1113,numpy=np.__version__,reference='FP32 NumPy accumulation; FP16 stage rounding',case=case),indent=2))
        (path/'block.txt').write_text(f'{cs[0]} {h} {w} {len(cs)-1}\n'+ ' '.join(map(str,cs[1:]))+'\n')
    dims=list(map(int,(path/'block.txt').read_text().split()))
    assert dims==[cs[0],h,w,len(cs)-1]+cs[1:], 'block.txt differs from manifest'
    x=np.load(path/'input.npy');weights=[np.load(path/f'weight_{i}.npy') for i in range(len(cs)-1)]
    assert x.shape==(cs[0],h,w) and x.dtype==np.float16
    for i,weight in enumerate(weights):
        assert weight.shape==(cs[i+1],cs[i],3,3) and weight.dtype==np.float16
    stages=[np.load(path/f'conv_{i}_output.npy') for i in range(len(weights))]
    out=np.load(path/'output.npy')
    for i,stage in enumerate(stages):assert stage.shape==(cs[i+1],h,w) and stage.dtype==np.float16
    assert out.shape==(cs[-1],h//2,w//2) and out.dtype==np.float16
    assert all(np.all(np.isfinite(a)) for a in [x,*weights,*stages,out]), 'nonfinite dataset'
    digest=hashlib.sha256()
    for arr in [x,*weights,*stages,out]:digest.update(arr.tobytes())
    return x,weights,stages,out,digest.hexdigest()

def validate(actual, expected, atol, rtol):
    import numpy as np
    assert len(actual)==len(expected)
    results=[]
    for a,e in zip(actual,expected):
        assert a.shape==e.shape, (a.shape,e.shape)
        delta=a.astype(np.float64)-e.astype(np.float64)
        results.append(dict(max_abs=float(np.max(np.abs(delta))),rmse=float(np.sqrt(np.mean(delta**2))),
                            passed=bool(np.allclose(a,e,atol=atol,rtol=rtol)),atol=atol,rtol=rtol))
    return dict(passed=all(r['passed'] for r in results),stages_and_pool=results,
                pooling_exact=bool(np.array_equal(pool(actual[-2]),actual[-1])) )

def stats(values):
    return dict(median_ms=statistics.median(values),min_ms=min(values),
                stdev_ms=statistics.stdev(values) if len(values)>1 else 0.,samples_ms=values)

def torch_run(backend,x,weights,args,expected):
    import numpy as np
    try:import torch
    except ImportError:return dict(status='unavailable',reason='PyTorch is not installed')
    if backend=='gpu' and not torch.cuda.is_available():
        return dict(status='unavailable',reason='CUDA is not available; no CPU fallback')
    torch.set_num_threads(args.threads)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    device='cuda' if backend=='gpu' else 'cpu'
    # Explicit FP32 convolution with FP16 stage boundaries, even on CPUs without half kernels.
    host=torch.from_numpy(x.copy()).unsqueeze(0)
    sync=lambda: torch.cuda.synchronize() if device=='cuda' else None
    t=time.perf_counter();ws=[torch.from_numpy(w.copy()).to(device).float() for w in weights];sync()
    weight_ms=(time.perf_counter()-t)*1000
    def block(z,capture=False):
        stages=[]
        for w in ws:
            z=torch.relu(torch.nn.functional.conv2d(z.float(),w,padding=1)).half()
            if capture:stages.append(z[0].cpu().numpy())
        z=torch.nn.functional.max_pool2d(z,2)
        return (stages,z) if capture else z
    with torch.inference_mode():
        stages,out=block(host.to(device),True)
        actual=[*stages,out[0].cpu().numpy()]
        validation=validate(actual,expected,args.atol,args.rtol)
        result=dict(status='passed' if validation['passed'] and validation['pooling_exact'] else 'failed',validation=validation,
                    precision=dict(input='FP16',weight='FP16 expanded to FP32',accumulation='FP32',output='FP16 each stage',precision_matched=False),
                    library_version=torch.__version__,hardware=torch.cuda.get_device_name() if device=='cuda' else platform.processor())
        if result['status']!='passed' or args.mode=='validate':return result
        del stages,out,actual
        for _ in range(args.warmups):block(host.to(device))
        sync()
        samples={k:[] for k in ('input_staging','block_execution','output_staging','total')}
        device_samples={k:[] for k in ('input_staging','block_execution','output_staging')}
        if device=='cuda':torch.cuda.reset_peak_memory_stats()
        for _ in range(args.repetitions):
            sync();start=time.perf_counter()
            phases=[lambda:host.to(device,copy=True),lambda:block(z),lambda:y.cpu().clone() if device=='cuda' else y.clone()]
            for i,key in enumerate(device_samples):
                if device=='cuda':
                    a=torch.cuda.Event(enable_timing=True);b=torch.cuda.Event(enable_timing=True);a.record()
                t=time.perf_counter();value=phases[i]()
                if device=='cuda':b.record()
                sync();samples[key].append((time.perf_counter()-t)*1000)
                if device=='cuda':device_samples[key].append(a.elapsed_time(b))
                if i==0:z=value
                elif i==1:y=value
            samples['total'].append((time.perf_counter()-start)*1000)
        samples['total_with_weight_preparation']=[t+weight_ms for t in samples['total']]
        result.update(timing={k:stats(v) for k,v in samples.items()},cuda_events={k:stats(v) for k,v in device_samples.items()} if device=='cuda' else None,
                      weight_preparation_ms=weight_ms,weight_in_total=False,
                      library=dict(torch=torch.__version__,config=torch.__config__.show(),cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version(),
                                   algorithm='PyTorch conv2d dispatcher; exact kernel not exposed',tf32=False,cudnn_benchmark=False,cudnn_deterministic=True),
                      hardware=torch.cuda.get_device_name() if device=='cuda' else platform.processor(),
                      workspace_peak_allocated_bytes=torch.cuda.max_memory_allocated() if device=='cuda' else None,
                      workspace_peak_reserved_bytes=torch.cuda.max_memory_reserved() if device=='cuda' else None,
                      tensor_live_bytes_upper_estimate=4*sum(w.size for w in weights)+max((6*w.shape[1]+10*w.shape[0])*x.shape[1]*x.shape[2] for w in weights),
                      workspace_policy='CUDA allocator peak includes resident weights and tensors, not isolated convolution scratch; analytical tensor bound excludes library workspace, allocator overhead and host dataset/reference storage',
                      threads_actual=torch.get_num_threads(),interop_threads=torch.get_num_interop_threads(),
                      traffic=dict(h2d_bytes=int(x.nbytes) if device=='cuda' else None,d2h_bytes=int(expected[-1].nbytes) if device=='cuda' else None,
                                   h2d_copy_calls=1 if device=='cuda' else None,d2h_copy_calls=1 if device=='cuda' else None,
                                   weight_upload_bytes=sum(w.nbytes for w in weights) if device=='cuda' else None,
                                   intermediate_transfer_bytes=0 if device=='cuda' else None,
                                   cpu_staging_bytes=int(x.nbytes+expected[-1].nbytes) if device=='cpu' else None,
                                   host_data_read_count=None,host_data_write_count=None,hardware_transactions=None),
                      ledger='total: synchronized wall input staging + block + output staging + orchestration; weights excluded; CUDA events are diagnostic, not added to wall time',
                      precision=dict(input='FP16',weight='FP16 expanded to FP32',accumulation='FP32',output='FP16 each stage',precision_matched=False))
        result['phase_traffic'] = dict(
            input_staging=dict(h2d_bytes=int(x.nbytes) if device=='cuda' else None,cpu_copy_bytes=int(x.nbytes) if device=='cpu' else None,copy_calls=1),
            block_execution=dict(h2d_bytes=0 if device=='cuda' else None,d2h_bytes=0 if device=='cuda' else None,hardware_transactions=None),
            output_staging=dict(d2h_bytes=int(expected[-1].nbytes) if device=='cuda' else None,cpu_copy_bytes=int(expected[-1].nbytes) if device=='cpu' else None,copy_calls=1),
            weight_preparation_excluded=dict(h2d_bytes=sum(w.nbytes for w in weights) if device=='cuda' else None,copy_calls=len(weights) if device=='cuda' else None))
        return result

def pim_run(case,path,x,weights,args,expected):
    import numpy as np
    binary=HERE/'pim_block.out'
    if not binary.exists():return dict(status='unavailable',reason='Run make -C PIMbench/blocks first')
    if binary.stat().st_mtime < max((HERE/'pim_block.cpp').stat().st_mtime,(HERE/'fp16_round.h').stat().st_mtime,(ROOT/'libpimeval/lib/libpimeval.a').stat().st_mtime):
        return dict(status='unavailable',reason='PIM executable is stale; run make -C PIMbench/blocks')
    prep_start=time.perf_counter()
    x.astype(np.float32).tofile(path/'input.bin')
    input_preparation_ms=(time.perf_counter()-prep_start)*1000
    prep_start=time.perf_counter()
    for i,w in enumerate(weights):
        w.astype(np.float32).tofile(path/f'weight_{i}.bin')
    weight_preparation_ms=(time.perf_counter()-prep_start)*1000
    command=[str(binary),str(path.resolve()),str(Path(args.pim_config).resolve()),str(case['height']),str(case['width']),str(args.tile)]
    def run(capture=True):
        proc=subprocess.run(command+[str(int(capture))],capture_output=True,text=True)
        print(proc.stdout);print(proc.stderr,file=sys.stderr)
        if proc.returncode:raise RuntimeError('OOM' if proc.returncode==3 else ('unsupported: PIM API failed; inspect log' if proc.returncode==2 else 'PIM process crashed; inspect log'))
        return proc.stdout
    log=run()
    actual=[np.fromfile(path/f'actual_{i}.bin',np.float32).reshape(e.shape) for i,e in enumerate(expected[:-1])]
    actual.append(np.fromfile(path/'actual_output.bin',np.float32).reshape(expected[-1].shape))
    validation=validate(actual,expected,args.atol,args.rtol)
    result=dict(status='passed' if validation['passed'] and validation['pooling_exact'] else 'failed',validation=validation,
                precision=dict(input='FP16 expanded to FP32',weight='FP16 expanded to FP32',accumulation='FP32 separate mul/add',output='host FP16 rounding per stage',precision_matched=False),
                implementation='host-assisted explicit im2col; PIM convolution; host ReLU, FP16 rounding and terminal pooling',command=command,
                input_preparation_serialization_ms=input_preparation_ms,weight_preparation_serialization_ms=weight_preparation_ms,
                preparation_policy='FP16 to FP32 conversion and binary file IO; excluded from all execution totals; process-side file reads also excluded',weight_upload_ms=None)
    if result['status']!='passed' or args.mode=='validate':return result
    log=run(False) # Separate functional execution precedes the modeled performance run.
    fields=re.search(r'BLOCK_METRICS (.*)',log).group(1).split()
    lower,host,wall=map(float,fields[:3]);h2d,d2h,hcalls,dcalls,peak,intermediate=map(int,fields[3:9])
    copy_ms=float(re.search(r'TOTAL -+\s*:\s*\d+ bytes\s+([\d.]+) ms',log).group(1))
    cmd_ms=float(re.search(r'TOTAL -+\s*:\s*\d+\s+([\d.]+)\s+[\d.]+',log).group(1))
    device=re.search(r'DEVICE (.*)',log).group(1)
    kernel_times=re.findall(r'End kernel timer. Runtime =\s*(-?[\d.]+) ms, CPU =\s*(-?[\d.]+) ms, PIM =\s*(-?[\d.]+) ms',log)
    assert len(kernel_times)==1, 'expected one whole-block PIM kernel timer'
    native_host=float(kernel_times[0][1])
    assert native_host>=0, 'invalid negative native host timer'
    config=Path(args.pim_config).read_text()
    match=re.search(r'memory_config_file\s*=\s*(\S+)',config)
    memory_config=(Path(args.pim_config).resolve().parent/match.group(1)).read_text() if match else None
    result.update(timing=dict(modeled_pim_operations_ms=cmd_ms,modeled_pim_transfers_ms=copy_ms,
                              host_im2col_padding_ms=lower,host_relu_rounding_pool_ms=host,
                              hybrid_component_subtotal_ms=lower+host+copy_ms+cmd_ms,
                              host_time_excluding_pim_api_ms=native_host,hybrid_total_ms=native_host+copy_ms+cmd_ms,simulator_execution_wall_ms=wall,
                              initial_activation_upload_ms=None,final_pooled_download_ms=None,resident_compute_ms=None),
                  traffic=dict(h2d_bytes=h2d,d2h_bytes=d2h,h2d_copy_calls=hcalls,d2h_copy_calls=dcalls,
                               intermediate_activation_transfer_bytes=intermediate,im2col_transferred_bytes=h2d,
                               weight_transfer_bytes=None,scalar_weight_command_count=int(fields[10]),
                               host_data_read_count=None,host_data_write_count=None,hardware_transactions=None),
                  im2col_peak_host_bytes=peak,host_peak_live_tensor_bytes_estimate=int(fields[11]),workspace_estimate_policy='analytical live FP32 weights + x + y + lowered tile + output tile; excludes allocator overhead and simulator storage',device_lowered_workspace_note='tile has K+2 FP32 vectors; allocation halves tile until it fits',
                  device_properties=device,device_properties_order='deviceType simTarget ranks banks/rank subarrays/bank rows/subarray cols/subarray',pim_config=config,memory_timing_config=memory_config,
                  weight_in_total=True,weight_policy='each weight supplied through pimMulScalar for every spatial tile; scalar handling belongs to command model; no invented bulk weight transfer',
                  ledger='hybrid_total = PIMeval kernel CPU time (wall minus instrumented PIM API time) (includes host pooling) + modeled PIM copies + modeled PIM operations. Includes host allocation/control; excludes file IO and weight/dataset loading. host im2col and relu times are nested diagnostics and are not added again. hybrid_component_subtotal omits host control/allocation. This mixed host/measured + device/modeled estimate is not resident latency. All intermediate readbacks are included. Activation starts on host; pooling finishes on host, so separate initial upload and pooled download are inapplicable.',
                  variability=None)
    result['phase_traffic']=dict(initial_activation_upload=None,block_execution=result['traffic'].copy(),final_pooled_download=None,total=result['traffic'].copy())
    return result

def save(rows,out):
    out.mkdir(parents=True,exist_ok=True)
    tmp=out/'summary.json.tmp';tmp.write_text(json.dumps(rows,indent=2));tmp.replace(out/'summary.json')
    keys=['id','backend','status','mode','signature','dataset_sha256','reason','timing','traffic','validation']
    with (out/'summary.csv.tmp').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=keys);writer.writeheader()
        for row in rows:writer.writerow({k:json.dumps(row[k]) if isinstance(row.get(k),(dict,list)) else row.get(k) for k in keys})
    (out/'summary.csv.tmp').replace(out/'summary.csv')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--suite',choices=['models','synthetic','synthetic-extra','all'],default='models')
    p.add_argument('--manifest',type=Path,help='JSON list of workload objects')
    p.add_argument('--case',action='append',help='repeat to select IDs')
    p.add_argument('--backend',nargs='+',choices=['cpu','gpu','pim'],default=['cpu'])
    p.add_argument('--list',action='store_true')
    p.add_argument('--mode',choices=['validate','measure'],default='measure')
    p.add_argument('--output',type=Path,default=HERE/'results')
    p.add_argument('--data-root',type=Path,default=HERE/'datasets')
    p.add_argument('--warmups',type=int,default=2);p.add_argument('--repetitions',type=int,default=5)
    p.add_argument('--threads',type=int,default=1);p.add_argument('--tile',type=int,default=65536)
    p.add_argument('--atol',type=float,default=.003);p.add_argument('--rtol',type=float,default=.02)
    p.add_argument('--pim-config',default=str(ROOT/'configs/taco/PIMeval_HBMBank_Rank1.cfg'))
    p.add_argument('--skip-completed',action='store_true')
    p.add_argument('--require-validation',type=Path,help='successful --mode validate summary JSON for the same signature and arrays')
    args=p.parse_args()
    if args.warmups<0 or args.repetitions<1 or args.threads<1 or args.tile<1:p.error('invalid measurement controls')
    cases=json.loads(args.manifest.read_text()) if args.manifest else catalog()
    if not args.manifest:
        cases=[c for c in cases if args.suite=='all' or
               (args.suite=='models' and c['category']!='synthetic_extra') or
               (args.suite=='synthetic' and c['category']!='model_shape') or
               (args.suite=='synthetic-extra' and c['category']=='synthetic_extra')]
    if args.case:
        missing=set(args.case)-{c['id'] for c in cases}
        if missing:p.error(f'unknown IDs in selected suite: {missing}')
        cases=[c for c in cases if c['id'] in args.case]
    assert len({c['id'] for c in cases})==len(cases),'duplicate IDs'
    for c in cases:
        assert re.fullmatch(r'[A-Za-z0-9_-]+',c['id']) and c['height']%2==0 and c['width']%2==0 and min(c['height'],c['width'])>0
        assert len(c['channel_sequence'])>=2 and all(isinstance(v,int) and v>0 for v in c['channel_sequence'])
    if args.list:print(json.dumps(cases,indent=2));return
    args.output.mkdir(parents=True,exist_ok=True)
    rows=json.loads((args.output/'summary.json').read_text()) if (args.output/'summary.json').exists() else []
    validated=json.loads(args.require_validation.read_text()) if args.require_validation else []
    revision=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    runtime=dict(platform=platform.platform(),python=sys.version,numpy=__import__('numpy').__version__)
    try:runtime['torch']=importlib.metadata.version('torch')
    except importlib.metadata.PackageNotFoundError:runtime['torch']=None
    pim_cfg=Path(args.pim_config)
    pim_config_contents=pim_cfg.read_text() if 'pim' in args.backend else None
    match=re.search(r'memory_config_file\s*=\s*(\S+)',pim_config_contents or '')
    pim_memory_contents=(pim_cfg.resolve().parent/match.group(1)).read_text() if match else None
    source_hash=fingerprint([(f.name,hashlib.sha256(f.read_bytes()).hexdigest()) for f in [Path(__file__),HERE/'pim_block.cpp',HERE/'fp16_round.h',HERE/'pim_block.out',ROOT/'libpimeval/lib/libpimeval.a'] if f.exists()])
    for case in cases:
        for backend in args.backend:
            signature=fingerprint(dict(case=case,backend=backend,threads=args.threads,tile=args.tile,
                                       config=pim_config_contents if backend=='pim' else None,memory_timing=pim_memory_contents if backend=='pim' else None,
                                       source_hash=source_hash,runtime=runtime,atol=args.atol,rtol=args.rtol))
            row=dict(id=case['id'],backend=backend,mode=args.mode,signature=signature,case=case,
                     metadata=dict(revision=revision,source_sha256=source_hash,platform=platform.platform(),python=sys.version,
                                   threads=args.threads,affinity=dict(policy='inherited; runner does not set affinity',
                                   allowed_cpus=sorted(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else None),batch_size=1,numpy=__import__('numpy').__version__,warmups=args.warmups,repetitions=args.repetitions,
                                   argv=sys.argv,allocation_policy='activation allocation included; dataset, reference, weights, initialization and validation excluded',
                                   host_request_read_count=None,host_request_write_count=None))
            logpath=args.output/f"{case['id']}.{backend}.{args.mode}"
            try:
                if backend in ('cpu','gpu'):
                    try:
                        import torch
                        unavailable = backend=='gpu' and not torch.cuda.is_available()
                        reason='CUDA is not available; no CPU fallback'
                    except ImportError:
                        unavailable=True;reason='PyTorch is not installed'
                    if unavailable:
                        row.update(status='unavailable',reason=reason)
                        logpath.with_suffix(logpath.suffix+'.stdout.log').write_text(reason+'\n')
                        logpath.with_suffix(logpath.suffix+'.stderr.log').write_text('')
                        rows=[r for r in rows if not(r['id']==row['id'] and r['backend']==backend and r['mode']==args.mode)]+[row]
                        save(rows,args.output);print(f"{row['id']} {backend}: unavailable",flush=True)
                        continue
                loaded=dataset(case,args.data_root/case['id'])
                digest=loaded[-1]
                if args.skip_completed and any(r.get('signature')==signature and r.get('dataset_sha256')==digest and r['mode']==args.mode and r['status']=='passed' and r.get('metadata',{}).get('repetitions')==args.repetitions and r.get('metadata',{}).get('warmups')==args.warmups for r in rows):
                    print(f"{case['id']} {backend}: skipped completed",flush=True)
                    continue
                with logpath.with_suffix(logpath.suffix+'.stdout.log').open('w') as stdout, logpath.with_suffix(logpath.suffix+'.stderr.log').open('w') as stderr,contextlib.redirect_stdout(stdout),contextlib.redirect_stderr(stderr):
                    x,weights,stages,out,digest=loaded
                    row['dataset_sha256']=digest
                    if args.require_validation and not any(r.get('signature')==signature and r.get('dataset_sha256')==digest and r['mode']=='validate' and r['status']=='passed' for r in validated):
                        raise ValueError('no matching successful functional summary')
                    row.update(pim_run(case,args.data_root/case['id'],x,weights,args,[*stages,out]) if backend=='pim' else torch_run(backend,x,weights,args,[*stages,out]))
            except MemoryError:row.update(status='OOM',reason='host allocation failed')
            except Exception as e:
                row.update(status='OOM' if 'OOM' in str(e) or 'out of memory' in str(e).lower() else ('unsupported' if str(e).startswith('unsupported:') else 'failed'),reason=str(e))
                with logpath.with_suffix(logpath.suffix+'.stderr.log').open('a') as f:traceback.print_exc(file=f)
            rows=[r for r in rows if not(r['id']==row['id'] and r['backend']==backend and r['mode']==args.mode)]+[row]
            save(rows,args.output)
            print(f"{row['id']} {backend}: {row['status']}",flush=True)
    if any(r['status'] in ('failed','OOM') for r in rows):sys.exit(1)

if __name__=='__main__':main()
