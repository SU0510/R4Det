"""Training cannot silently bypass the real-data checks."""
from mmcv.runner import HOOKS, Hook
from .protocol import validate_gate, read_json, source_tensor_digest, sha256


@HOOKS.register_module()
class BoxQueryPreflightHook(Hook):
    def __init__(self, receipt, plan):
        self.receipt, self.plan = receipt, plan

    def before_run(self, runner):
        import torch
        if torch.is_anomaly_enabled():
            raise RuntimeError('use the anomaly-off runtime entrypoint')
        validate_gate(self.receipt, self.plan)
        from mmdet3d.core.bbox.structures import lidar_box3d, box_3d_mode
        if not (lidar_box3d.TRAINING_OLD_VERSION and box_3d_mode.TRAINING_OLD_VERSION):
            raise RuntimeError('formal reader requires legacy Box3D before all framework imports')
        model = runner.model.module if hasattr(runner.model, 'module') else runner.model
        plan = read_json(self.plan)
        if model.box_query_spec != plan['reader'] or model.box_query_mode != 'geometry':
            raise RuntimeError('reader recipe/deployment mode differs from primary preregistration')
        if model.box_query_arm != 'both':
            raise RuntimeError('formal primary config must use the registered both arm')
        if model.box_query_quality_margin != plan['quality_margin']:
            raise RuntimeError('quality margin differs from preregistration')
        from mmcv import Config
        import json
        current = Config.fromstring(runner.meta['config'], '.py')
        expected = Config.fromfile(plan['source_config'])
        def source_part(cfg):
            return {k:v for k,v in cfg.model.items()
                    if k not in ('type','meta_info','pretrained') and not k.startswith('box_query_')}
        if json.dumps(source_part(current),sort_keys=True) != json.dumps(source_part(expected),sort_keys=True):
            raise RuntimeError('frozen source architecture/config was overridden')
        if current.load_from != plan['source_checkpoint']:
            raise RuntimeError('initial load_from must be the registered frozen source checkpoint')
        # Also applies after runner.resume: readers may resume, source may not drift.
        if source_tensor_digest(model) != plan['expected_source_parameter_sha256']:
            raise RuntimeError('loaded/resumed source tensors differ from registered checkpoint')
        if current.get('resume_from'):
            saved = torch.load(current.resume_from,map_location='cpu')
            if saved.get('meta',{}).get('box_query_plan_sha256') != sha256(self.plan):
                raise RuntimeError('resume is not a checkpoint of this frozen reader protocol')
            state = saved['state_dict']
            state = {k[7:] if k.startswith('module.') else k:v for k,v in state.items()}
            expected_reader = {k:v for k,v in model.state_dict().items() if k.startswith('box_query_reader.')}
            actual_reader = {k:v for k,v in state.items() if k.startswith('box_query_reader.')}
            if (set(actual_reader) != set(expected_reader) or
                    any(not torch.equal(v.cpu(),actual_reader[k].cpu()) for k,v in expected_reader.items())):
                raise RuntimeError('resumed reader state is missing or was not restored exactly')
        train = current.data.train
        if (train.type != 'BoxQuerySequenceSubset' or train.role != 'fit' or
                train.split_file != plan['split_file'] or not train.dataset.test_mode or
                train.dataset.pipeline != expected.data.val.pipeline or
                train.dataset.seq_len != expected.data.val.seq_len or
                train.dataset.classes != expected.data.val.classes):
            raise RuntimeError('training split/transform protocol differs from preregistration')
        if (current.optimizer.type != 'AdamW' or current.optimizer.lr != plan['optimizer']['lr'] or
                current.optimizer.weight_decay != plan['optimizer']['weight_decay'] or
                current.runner.max_epochs != plan['reader_epochs'] or current.data.samples_per_gpu != 1 or
                current.get('fp16') is not None or current.evaluation.interval != 1 or
                current.checkpoint_config.interval != 1 or current.seed != plan['seed'] or
                runner.meta.get('seed') != plan['seed'] or
                current.optimizer_config.grad_clip.max_norm != plan['optimizer']['grad_clip']):
            raise RuntimeError('formal optimizer/epochs/precision/evaluation recipe was overridden')
        active = [n for n,p in model.named_parameters() if p.requires_grad]
        if not active or any(not n.startswith('box_query_reader.') for n in active):
            raise RuntimeError('source detector is not completely frozen')
        if any(m.training for n,m in model.named_modules()
               if n and not n.startswith('box_query_reader')):
            raise RuntimeError('source child module left eval mode')

        runner.meta['box_query_plan_sha256'] = sha256(self.plan)
        runner.meta['box_query_source_parameter_sha256'] = plan['expected_source_parameter_sha256']
