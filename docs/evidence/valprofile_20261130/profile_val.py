import argparse, os, sys, time, json
import torch

def build_model(config_path, ckpt_path, device):
    from mmcv import Config
    from mmdet3d.models import build_model
    cfg = Config.fromfile(config_path)
    cfg.model.update(meta_info=dict(
        figures_path='/tmp/valprofile_figures', project_name='tj4d_valprofile'))
    os.makedirs('/tmp/valprofile_figures', exist_ok=True)
    model = build_model(cfg.model)
    ckpt = torch.load(ckpt_path, map_location='cpu')
    state = ckpt.get('state_dict', ckpt)
    missing, unexpected = model.load_state_dict(state, strict=False)
    print(f'load: missing={len(missing)} unexpected={len(unexpected)}', flush=True)
    model = model.to(device).eval()
    # hook 计时：顶层子模块逐个挂前后钩子（带 synchronize，val 本就 sync-bound）
    mod_time = {}
    t_start = {}
    hooks = []
    def wrap(name, mod):
        def pre(m, inp):
            torch.cuda.synchronize(); t_start[name] = time.time()
        def post(m, inp, out):
            torch.cuda.synchronize(); mod_time[name] = mod_time.get(name, 0.0) + time.time() - t_start[name]
        hooks.append(mod.register_forward_pre_hook(pre))
        hooks.append(mod.register_forward_hook(post))
    for name, mod in model.named_children():
        wrap(name, mod)
    from mmcv.parallel import MMDataParallel
    model = MMDataParallel(model, device_ids=[0])  # 与 test_vod 同款 scatter
    return model, cfg, mod_time, hooks

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True)
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--batches', type=int, default=40)
    ap.add_argument('--warmup', type=int, default=3)
    args = ap.parse_args()
    device = 'cuda:0'
    model, cfg, mod_time, hooks = build_model(args.config, args.ckpt, device)
    from mmdet3d.datasets import build_dataloader, build_dataset
    dataset = build_dataset(cfg.data.test)
    loader = build_dataloader(dataset, samples_per_gpu=2, workers_per_gpu=4,
                              shuffle=False, dist=False)
    walls = []
    n_done = 0
    prof = None
    with torch.no_grad():
        for bi, data in enumerate(loader):
            if bi >= args.warmup + args.batches:
                break
            if bi == args.warmup:
                prof = torch.profiler.profile(
                    with_modules=True, activities=[torch.profiler.ProfilerActivity.CPU,
                                torch.profiler.ProfilerActivity.CUDA])
                prof.__enter__()
            t0 = time.time()
            model(return_loss=False, rescale=True, **data)
            torch.cuda.synchronize()
            dt = time.time() - t0
            n_done += 1
            if n_done > args.warmup:
                walls.append(dt)
            if (bi % 10) == 0:
                print(f'batch {bi} wall {dt:.3f}s', flush=True)
    prof.__exit__(None, None, None)
    for h in hooks: h.remove()
    walls = walls[1:]  # 首个 profile batch 含 jit/alloc 冷启动
    rep = {'n_profiled': len(walls),
           'wall_mean_s': sum(walls)/len(walls),
           'wall_all': [round(w,3) for w in walls],
           'module_wall_s': {k: round(v,3) for k, v in sorted(mod_time.items(), key=lambda kv: -kv[1])}}
    ka = prof.key_averages()
    mods = [(e.key, e.cuda_time_total, e.cpu_time_total, e.count) for e in ka
            if ('Module' in e.key or '::forward' in e.key or '.forward' in e.key)
            and (e.cuda_time_total > 0)]
    if not mods:
        mods = [(e.key, e.cuda_time_total, e.cpu_time_total, e.count) for e in ka
                if e.cuda_time_total > 0]
    mods.sort(key=lambda x: -x[1])
    rep['modules_cuda_us_total'] = [(k, int(us), c) for k, us, _, c in mods[:25]]
    kernels = sorted([(e.key, e.self_cuda_time_total, e.count) for e in ka
                      if e.self_cuda_time_total > 0], key=lambda x: -x[1])
    rep['top_cuda_kernels'] = [(k[:90], int(us), c) for k, us, c in kernels[:25]]
    tot = sum(us for _, us, _ in kernels)
    rep['cuda_time_total_us'] = int(tot)
    print(json.dumps(rep, ensure_ascii=False, indent=1))
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'profile_result.json')
    json.dump(rep, open(out, 'w'), ensure_ascii=False, indent=1)
    print('saved:', out, flush=True)

if __name__ == '__main__':
    main()
