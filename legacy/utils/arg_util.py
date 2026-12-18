import argparse
import json
import os
import random
import re
import subprocess
import sys
import time
from collections import OrderedDict
from typing import Optional, Union, get_origin, get_args

import numpy as np
import torch

try:
    from tap import Tap
except ImportError:
    # fallback: minimal Tap replacement using argparse
    class Tap:
        def __init__(self, *args, explicit_bool=False, **kwargs):
            self._explicit_bool = explicit_bool
            self.extra_args = []

        @property
        def class_variables(self):
            return self.__class__.__annotations__

        def _infer_type(self, ann, default):
            if ann in (int, float, str):
                return ann
            if ann is bool or isinstance(default, bool):
                return str  # parse as string then convert
            return str

        def _str2bool(self, v):
            if isinstance(v, bool):
                return v
            if v is None:
                return False
            v = str(v).lower()
            if v in ("true", "1", "yes", "y", "t"):
                return True
            if v in ("false", "0", "no", "n", "f"):
                return False
            raise argparse.ArgumentTypeError(f"invalid bool: {v}")

        def parse_args(self, known_only=False):
            parser = argparse.ArgumentParser(add_help=True)
            for name, ann in self.__class__.__annotations__.items():
                if name.startswith("_"):
                    continue
                default = getattr(self, name, None)
                if ann is bool or isinstance(default, bool):
                    parser.add_argument(f'--{name}', type=self._str2bool, default=default)
                else:
                    arg_type = self._infer_type(ann, default)
                    parser.add_argument(f'--{name}', type=arg_type, default=default)
            if known_only:
                args, extra = parser.parse_known_args()
                self.extra_args = extra
            else:
                args = parser.parse_args()
                self.extra_args = []
            for k, v in vars(args).items():
                # convert bool-like strings
                if isinstance(getattr(self, k, None), bool):
                    v = self._str2bool(v)
                setattr(self, k, v)
            return self

import dist


class Args(Tap):
    valid_data_path: str = '/data/fjx/VARSR-master/cropped_data'
    data_root: str = None
    dem_file: str = None
    vae_model_path: str = '/mnt/data2/fjx/VARSR-master/VQVAE_mask_results4/checkpoints/checkpoint_best.pth'
    var_pretrain_path: str = "checkpoints/VARSR_C2I.pth"
    var_test_path: str = "checkpoints/VARSR.pth"
    wandb_flag: bool = 0
    exp_name: str = 'test'
    data_dir: str = None
    
    # physics
    phys_block: int = 78
    # physics (loss)
    lambda_phys: float = 0.0
    phys_warmup_iters: int = 0

    # extreme rain (optional)
    use_extreme: bool = False
    extreme_q: float = 0.99
    lambda_extreme: float = 0.0
    # VAE
    vfast: int = 0
    # VAR
    tfast: int = 0
    depth: int = 16

    # VAR initialization
    ini: float = -1
    hd: float = 0.02
    aln: float = 0.5
    alng: float = 1e-5

    # VAR optimization
    fp16: int = 1
    tblr: float = 5e-5
    tlr: float = None
    twd: float = 0.05
    twde: float = 0.05
    tclip: float = 2.
    ls: float = 0.0

    bs: int = 4
    batch_size: int = 2
    glb_batch_size: int = 0
    ac: int = 1

    ep: int = 250
    wp: float = 0.1
    wp0: float = 0.005
    wpe: float = 0.01
    sche: str = 'lin0'

    opt: str = 'adamw'
    afuse: bool = True

    # other hps
    saln: bool = False
    anorm: bool = True
    fuse: bool = False

    # data
    pn: str = '1_2_3_5_8_12_17_24_32_39'
    patch_size: int = 16
    patch_nums: tuple = None
    resos: tuple = None

    data_load_reso: int = 624
    mid_reso: float = 1.125
    hflip: bool = False
    workers: int = 0

    # progressive training
    pg: float = 0.0
    pg0: int = 4
    pgwp: float = 0

    # would be automatically set in runtime
    cmd: str = ' '.join(sys.argv[1:])
    acc_mean: float = None
    acc_tail: float = None
    L_mean: float = None
    L_tail: float = None
    vacc_mean: float = None
    vacc_tail: float = None
    vL_mean: float = None
    vL_tail: float = None
    grad_norm: float = None
    cur_lr: float = None
    cur_wd: float = None
    cur_it: str = ''
    cur_ep: str = ''
    remain_time: str = ''
    finish_time: str = ''

    # environment
    local_out_dir_path: str = "results/" + exp_name
    tb_log_dir_path: str = '...tb-...'
    log_txt_path: str = '...'
    last_ckpt_path: str = '...'

    tf32: bool = True
    device: str = 'cpu'
    seed: int = None

    def seed_everything(self, benchmark: bool):
        torch.backends.cudnn.enabled = True
        torch.backends.cudnn.benchmark = benchmark
        if self.seed is None:
            torch.backends.cudnn.deterministic = False
        else:
            torch.backends.cudnn.deterministic = True
            seed = self.seed * dist.get_world_size() + dist.get_rank()
            os.environ['PYTHONHASHSEED'] = str(seed)
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed(seed)
                torch.cuda.manual_seed_all(seed)

    same_seed_for_all_ranks: int = 0

    def get_different_generator_for_each_rank(self) -> Optional[torch.Generator]:
        if self.seed is None:
            return None
        g = torch.Generator()
        g.manual_seed(self.seed * dist.get_world_size() + dist.get_rank())
        return g

    local_debug: bool = False
    dbg_nan: bool = False

    def compile_model(self, m, fast):
        if fast == 0 or self.local_debug:
            return m
        return torch.compile(m, mode={
            1: 'reduce-overhead',
            2: 'max-autotune',
            3: 'default',
        }[fast]) if hasattr(torch, 'compile') else m

    def state_dict(self, key_ordered=True) -> Union[OrderedDict, dict]:
        d = (OrderedDict if key_ordered else dict)()
        for k in self.class_variables.keys():
            if k not in {'device'}:
                d[k] = getattr(self, k)
        return d

    def load_state_dict(self, d: Union[OrderedDict, dict, str]):
        if isinstance(d, str):
            d: dict = eval('\n'.join([l for l in d.splitlines() if '<bound' not in l and 'device(' not in l]))
        for k in d.keys():
            try:
                setattr(self, k, d[k])
            except Exception as e:
                print(f'k={k}, v={d[k]}')
                raise e

    @staticmethod
    def set_tf32(tf32: bool):
        if torch.cuda.is_available():
            torch.backends.cudnn.allow_tf32 = bool(tf32)
            torch.backends.cuda.matmul.allow_tf32 = bool(tf32)
            if hasattr(torch, 'set_float32_matmul_precision'):
                torch.set_float32_matmul_precision('high' if tf32 else 'highest')
                print(f'[tf32] [precis] torch.get_float32_matmul_precision(): {torch.get_float32_matmul_precision()}')
            print(f'[tf32] [ conv ] torch.backends.cudnn.allow_tf32: {torch.backends.cudnn.allow_tf32}')
            print(f'[tf32] [matmul] torch.backends.cuda.matmul.allow_tf32: {torch.backends.cuda.matmul.allow_tf32}')

    def dump_log(self):
        if not dist.is_local_master():
            return
        if '1/' in self.cur_ep:
            with open(self.log_txt_path, 'w') as fp:
                json.dump({'is_master': dist.is_master(), 'name': self.exp_name, 'cmd': self.cmd, 'commit': self.commit_id, 'branch': self.branch, 'tb_log_dir_path': self.tb_log_dir_path}, fp, indent=0)
                fp.write('\n')

        log_dict = {}
        for k, v in {
            'it': self.cur_it, 'ep': self.cur_ep,
            'lr': self.cur_lr, 'wd': self.cur_wd, 'grad_norm': self.grad_norm,
            'L_mean': self.L_mean, 'L_tail': self.L_tail, 'acc_mean': self.acc_mean, 'acc_tail': self.acc_tail,
            'vL_mean': self.vL_mean, 'vL_tail': self.vL_tail, 'vacc_mean': self.vacc_mean, 'vacc_tail': self.vacc_tail,
            'remain_time': self.remain_time, 'finish_time': self.finish_time,
        }.items():
            if hasattr(v, 'item'): v = v.item()
            log_dict[k] = v
        with open(self.log_txt_path, 'a') as fp:
            fp.write(f'{log_dict}\n')

    def __str__(self):
        s = []
        for k in self.class_variables.keys():
            if k not in {'device', 'dbg_ks_fp'}:
                s.append(f'  {k:20s}: {getattr(self, k)}')
        s = '\n'.join(s)
        return f'{{\n{s}\n}}\n'


def init_dist_and_get_args():
    for i in range(len(sys.argv)):
        if sys.argv[i].startswith('--local-rank=') or sys.argv[i].startswith('--local_rank='):
            del sys.argv[i]
            break
    args = Args(explicit_bool=True).parse_args(known_only=True)
    if args.local_debug:
        args.pn = '1_2_3'
        args.seed = 1
        args.aln = 1e-2
        args.alng = 1e-5
        args.saln = False
        args.afuse = False
        args.pg = 0.8
        args.pg0 = 1
    else:
        if args.valid_data_path == '/path/to/imagenet':
            raise ValueError(f'{"*"*40}  please specify --valid_data_path=/path/to/imagenet  {"*"*40}')

    if len(args.extra_args) > 0:
        print(f'======================================================================================')
        print(f'=========================== WARNING: UNEXPECTED EXTRA ARGS ===========================\n{args.extra_args}')
        print(f'=========================== WARNING: UNEXPECTED EXTRA ARGS ===========================')
        print(f'======================================================================================\n\n')

    args.local_out_dir_path = "results/" + args.exp_name
    from utils import misc
    os.makedirs(args.local_out_dir_path, exist_ok=True)
    misc.init_distributed_mode(local_out_path=args.local_out_dir_path, timeout=30)

    args.set_tf32(args.tf32)
    args.seed_everything(benchmark=args.pg == 0)

    args.device = dist.get_device()
    if args.pn == '256':
        args.pn = '1_2_3_4_5_6_8_10_13_16'
    elif args.pn == '512':
        args.pn = '1_2_3_4_6_9_12_16_20_24_28_32'
    elif args.pn == '1024':
        args.pn = '1_2_3_4_5_7_9_12_16_21_27_36_48_64'
    args.patch_nums = tuple(map(int, args.pn.replace('-', '_').split('_')))
    args.resos = tuple(pn * args.patch_size for pn in args.patch_nums)
    args.data_load_reso = max(args.resos)

    args.bs = args.glb_batch_size = args.batch_size * dist.get_world_size()
    args.workers = min(max(0, args.workers), 8)

    # args.tlr = args.ac * args.tblr
    if args.tlr is None:
        args.tlr = args.ac * args.tblr
    else:
        args.tblr = args.tlr / max(1, args.ac)

    args.twde = args.twde or args.twd

    if args.wp == 0:
        args.wp = args.ep * 1/50

    if args.pgwp == 0:
        args.pgwp = args.ep * 1/300
    if args.pg > 0:
        args.sche = f'lin{args.pg:g}'

    args.log_txt_path = os.path.join(args.local_out_dir_path, 'log.txt')
    args.last_ckpt_path = os.path.join(args.local_out_dir_path, f'ar-ckpt-last.pth')
    _reg_valid_name = re.compile(r'[^\w\-+,.]')
    tb_name = _reg_valid_name.sub(
        '_',
        f'tb-VARd{args.depth}'
        f'__pn{args.pn}'
        f'__b{args.bs}ep{args.ep}{args.opt[:4]}lr{args.tblr:g}wd{args.twd:g}'
    )
    args.tb_log_dir_path = os.path.join(args.local_out_dir_path, tb_name)

    return args
