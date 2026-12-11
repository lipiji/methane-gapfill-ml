#!/usr/bin/env python
"""One command: python run_afm.py; data paths are relative to this project."""
import argparse
from contextlib import redirect_stderr, redirect_stdout
import os
from pathlib import Path
import sys

from fluxgapfill.experiments.config import find_metadata

# 本机和服务器保持相同目录结构即可；默认无需修改路径。
DATA_DIR = os.environ.get('AFM_DATA_DIR', 'data')
METADATA_PATH = os.environ.get('AFM_METADATA_PATH', '')  # 通常留空，自动查找
PROJECT = Path(__file__).resolve().parent


def project_path(value):
    return (PROJECT / Path(value).expanduser()).resolve()


def configuration(args):
    from fluxgapfill.experiments.config import load_config
    from fluxgapfill.experiments.io import code_hash, digest, read_json
    if args.protocol == 'legacy17':
        from fluxgapfill.experiments.legacy_transfer import configuration as legacy_configuration
        overrides = {'data': {}}
        target = args.target_root or args.data_dir or os.environ.get('AFM_DATA_DIR')
        if target is None and DATA_DIR != 'data':
            target = DATA_DIR
        if target:
            overrides['data']['target_root'] = str(project_path(target))
        if args.output_root:
            overrides['data']['output_root'] = args.output_root
        if args.device:
            overrides['execution'] = {'device': args.device}
        if args.run_id:
            overrides['run_id'] = args.run_id
        config = project_path(args.config or 'configs/afm/legacy17.json')
        c = legacy_configuration(config, overrides, smoke=args.smoke, base_dir=PROJECT)
        if not Path(c['data']['target_root']).is_dir():
            raise ValueError(f'数据目录不存在：{c["data"]["target_root"]}')
        return compatible_run(c, args.run_id)
    if args.config:
        config = args.config
    elif args.smoke:
        config = 'configs/afm/gpu_smoke.json' if args.device == 'cuda' else 'configs/afm/smoke.json'
    else:
        config = 'configs/afm/main.json'
    directory = project_path(args.data_dir or os.environ.get('AFM_ARCHIVE_ROOT', 'data/FLUXNET_CH4'))
    if not directory.is_dir():
        raise ValueError(f'数据目录不存在：{directory}。请修改脚本顶部 DATA_DIR 或传入 --data-dir。')
    metadata = project_path(args.metadata_path) if args.metadata_path else find_metadata(directory)
    if not metadata.is_file():
        raise ValueError(f'元数据文件不存在：{metadata}')
    overrides = {'data': {'archive_root': str(directory), 'metadata_path': str(metadata)}}
    for name in ['target_root', 'output_root', 'source_run_id']:
        value = getattr(args, name)
        if value:
            overrides['data'][name] = value
    if args.device:
        overrides['execution'] = {'device': args.device}
    training_overrides = {}
    if args.batch_size is not None:
        training_overrides['batch_size'] = args.batch_size
    if args.accumulate is not None:
        training_overrides['accumulate'] = args.accumulate
    if training_overrides:
        overrides['training'] = training_overrides
    if args.run_id:
        overrides['run_id'] = args.run_id
    c = load_config(project_path(config), overrides, base_dir=PROJECT)
    return compatible_run(c, args.run_id)


def compatible_run(c, explicit_run_id):
    from fluxgapfill.experiments.io import code_hash, digest, read_json
    # Keep everyday reruns simple when the checked-out code/configuration changes.
    # Existing compatible runs retain their exact ID and their completed models.
    manifest_path = Path(c['data']['output_root'])/c['run_id']/'manifest.json'
    if not explicit_run_id and manifest_path.exists():
        previous = read_json(manifest_path)
        fingerprint = code_hash()
        if previous['config_sha256'] != digest(c) or previous['code_sha256'] != fingerprint:
            tag = digest({'config': c, 'code': fingerprint})[:10]
            c['run_id'] = f'{c["run_id"]}_{tag}'
            print(f'配置或代码已更新，本次使用结果目录 {c["run_id"]}；已有结果保留。', flush=True)
    return c


class Tee:
    def __init__(self, stream, logfile):
        self.stream, self.logfile = stream, logfile

    def write(self, text):
        self.stream.write(text)
        self.logfile.write(text)
        self.logfile.flush()
        return len(text)

    def flush(self):
        self.stream.flush()
        self.logfile.flush()

    def __getattr__(self, name):
        return getattr(self.stream, name)


def launch(c, check_only=False):
    from fluxgapfill.experiments import runner
    from fluxgapfill.experiments.baselines import preflight_optional
    from fluxgapfill.experiments.io import run_lock
    from fluxgapfill.experiments.network import resolve_device
    from fluxgapfill.experiments.report import report
    root = runner.root_for(c)
    with run_lock(root):
        with (root/'run.log').open('a', encoding='utf-8') as logfile:
            with redirect_stdout(Tee(sys.stdout, logfile)), redirect_stderr(Tee(sys.stderr, logfile)):
                try:
                    if c.get('protocol') == 'legacy17_loso_v1':
                        from fluxgapfill.experiments.legacy_transfer import run
                        print(f'17 站原实验复用 + 留一站迁移 | {c["execution"]["device"]}', flush=True)
                        print(f'数据：{c["data"]["target_root"]}\n结果：{root}', flush=True)
                        run(c, check_only=check_only)
                        print(f'{"核对" if check_only else "运行"}完成：{root}', flush=True)
                        return root
                    if check_only:
                        runner.prepare(c)
                        return root
                    print(f'AFM 一键运行 | {"正式实验" if c["publication"] else "小规模测试"} | {c["execution"]["device"]}', flush=True)
                    print(f'结果目录：{root}', flush=True)
                    print('[1/7] 检查环境', flush=True)
                    preflight_optional(c)
                    if any(m.startswith(('bert_', 'gpt_', 'causal_')) or m == 'saits' for m in c['models']):
                        resolve_device(c)
                    steps = [('准备数据', runner.prepare), ('自动记录实验配置', runner.freeze),
                             ('训练（复用已完成任务）', runner.train), ('预测', runner.predict),
                             ('校准与评估', runner.score), ('输出图表', report)]
                    # The configuration is recorded before training/test access; no manual
                    # pilot, approval prompt or separate freeze command is required.
                    for index, (label, action) in enumerate(steps, start=2):
                        print(f'[{index}/7] {label}', flush=True)
                        action(c)
                    print(f'完成。结果表：{root}\n图表：{root / "figures"}\n日志：{root / "run.log"}', flush=True)
                except Exception as error:
                    runner.record_failure(c, 'one_click', error)
                    print(f'失败：{error}\n详情：{root / "failures.jsonl"}', file=sys.stderr, flush=True)
                    raise
    return root


def parse_args(argv=None):
    p = argparse.ArgumentParser(description='一条命令完成 AFM 训练、评估和出图；中断后重跑原命令续跑。')
    p.add_argument('--protocol', choices=['legacy17', 'external'], default='legacy17',
                   help='默认复用原 17 站划分和模型；external 保留之前的外部 ZIP 实验')
    p.add_argument('--data-dir', help='默认 data，直接包含站点目录；external 模式下为 ZIP 目录')
    p.add_argument('--check', action='store_true', help='只核对数据、划分和已有模型，不启动训练')
    p.add_argument('--smoke', action='store_true', help='本机小数据测试；默认正式 GPU 实验')
    p.add_argument('--device', choices=['cpu', 'cuda'], help='小测试默认 CPU，正式实验默认 CUDA')
    p.add_argument('--metadata-path', default=METADATA_PATH, help='仅 external 协议使用；默认从 ZIP 目录识别')
    p.add_argument('--target-root', help='可选；默认使用仓库 data 下的目标站 raw.csv')
    p.add_argument('--output-root', help='可选；默认 data/afm_runs')
    p.add_argument('--config', help='可选；自定义实验 JSON')
    p.add_argument('--run-id', help='可选；指定已有任务目录名称')
    p.add_argument('--source-run-id', help='可选；external 模式下复用指定已有 run 的源站预训练权重')
    p.add_argument('--batch-size', type=int, help='可选；覆盖配置中的 training.batch_size（不传则用配置默认值）')
    p.add_argument('--accumulate', type=int, help='可选；覆盖配置中的 training.accumulate（不传则用配置默认值）')
    return p.parse_args(argv)


def main(argv=None):
    # Keep Chinese progress messages readable in Windows pipes and server logs.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, 'reconfigure'):
            stream.reconfigure(encoding='utf-8')
    args = parse_args(argv)
    # Paths behave consistently even when the script is launched outside the repo.
    os.chdir(PROJECT)
    try:
        c = configuration(args)
        launch(c, check_only=args.check)
    except KeyboardInterrupt:
        print('\n已中断。重新运行相同命令即可从已保存的进度继续。', file=sys.stderr)
        return 130
    except Exception as error:
        print(f'运行未完成：{error}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
