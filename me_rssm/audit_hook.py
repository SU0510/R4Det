"""Grad-presence audit hook (2026-11-10).

Runs alongside a short smoke training; after every train iter, records
per-parameter grad state (none / zero / nonzero). At ``iters`` collected,
writes the summary JSON and prints the freeze-viability verdict for
img_roi_head. Read-only w.r.t. training (zero_grad untouched).
"""
import json
from collections import defaultdict

from mmcv.runner import HOOKS, Hook


@HOOKS.register_module()
class GradPresenceAuditHook(Hook):
    def __init__(self, iters=50, out_path=''):
        self.target = iters
        self.out_path = out_path
        self.count = 0
        self.states = defaultdict(lambda: {'none': 0, 'zero': 0,
                                           'nonzero': 0})

    def after_train_iter(self, runner):
        self.count += 1
        model = runner.model.module if hasattr(runner.model, 'module') \
            else runner.model
        for n, p in model.named_parameters():
            if p.grad is None:
                self.states[n]['none'] += 1
            elif p.grad.abs().sum().item() == 0.0:
                self.states[n]['zero'] += 1
            else:
                self.states[n]['nonzero'] += 1
        if self.count >= self.target:
            self._summarize(runner)

    def _summarize(self, runner):
        groups = defaultdict(list)
        for n, s in self.states.items():
            total = s['none'] + s['zero'] + s['nonzero']
            if s['nonzero'] == total:
                cls = 'always'
            elif s['nonzero'] == 0 and s['zero'] == 0:
                cls = 'never'
            else:
                cls = 'sometimes'
            top = '.'.join(n.split('.')[:2])
            groups[(cls, top)].append(n)
        summary = {f'{c}|{t}': len(v) for (c, t), v in
                   sorted(groups.items())}
        print('\n===== GRAD-PRESENCE SUMMARY (%d iters) ====='
              % self.count, flush=True)
        for cls in ('never', 'sometimes', 'always'):
            print('--- %s ---' % cls, flush=True)
            for (c, t), names in sorted(groups.items()):
                if c != cls:
                    continue
                print('  %s: %d params' % (t, len(names)), flush=True)
                for n in sorted(names)[:10]:
                    print('    %s %s' % (n, self.states[n]), flush=True)
                if len(names) > 10:
                    print('    ... +%d more' % (len(names) - 10),
                          flush=True)
        if self.out_path:
            json.dump({'iters': self.count,
                       'summary': summary,
                       'states': dict(self.states)},
                      open(self.out_path, 'w'))
            print('saved', self.out_path, flush=True)
