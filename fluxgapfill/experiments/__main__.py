"""python -m fluxgapfill.experiments --help"""
import argparse
import json
import sys

from .config import load_config
from .io import environment, run_lock
from . import runner


def main(argv=None):
    p = argparse.ArgumentParser(description='Auditable AFM methane gap-filling experiments (Python >=3.10).')
    p.add_argument('command', choices=['doctor', 'prepare', 'freeze', 'train', 'predict', 'score', 'report', 'run'])
    p.add_argument('--config', required=True)
    p.add_argument('--run-id')
    p.add_argument('--device', choices=['cpu', 'cuda'])
    p.add_argument('--batch-size', type=int)
    p.add_argument('--accumulate', type=int)
    for name in ['target-root', 'archive-root', 'metadata-path', 'output-root', 'feature-map']:
        p.add_argument('--'+name)
    args = p.parse_args(argv)
    overrides = {}
    if args.run_id:
        overrides['run_id'] = args.run_id
    if args.device:
        overrides['execution'] = {'device': args.device}
    tr = {}
    if args.batch_size is not None:
        tr['batch_size'] = args.batch_size
    if args.accumulate is not None:
        tr['accumulate'] = args.accumulate
    if tr:
        overrides['training'] = tr
    paths = {key: getattr(args, key) for key in ['target_root', 'archive_root', 'metadata_path', 'output_root', 'feature_map'] if getattr(args, key)}
    if paths:
        overrides['data'] = paths
    c = load_config(args.config, overrides)
    if args.command == 'doctor':
        from .baselines import preflight_optional
        from .network import resolve_device
        info = environment()
        info.update(preflight_optional(c))
        if any(m.startswith(('bert_', 'gpt_', 'causal_')) or m == 'saits' for m in c['models']):
            resolve_device(c)
        print(json.dumps(info, indent=2, ensure_ascii=False))
        return 0
    try:
        with run_lock(runner.root_for(c)):
            if args.command == 'run':
                runner.prepare(c)
                runner.train(c)
                runner.predict(c)
                runner.score(c)
                from .report import report
                report(c)
            elif args.command == 'report':
                from .report import report
                runner.check_manifest(c)
                report(c)
            else:
                getattr(runner, args.command)(c)
    except Exception as error:
        runner.record_failure(c, args.command, error)
        raise
    return 0


if __name__ == '__main__':
    sys.exit(main())
