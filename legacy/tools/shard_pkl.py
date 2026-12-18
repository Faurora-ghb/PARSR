# tools/shard_pkl.py
import os, math, pickle, argparse

def shard_pkl(src_path: str, parts: int, out_prefix: str = None):
    with open(src_path, 'rb') as f:
        data = pickle.load(f)
    n = len(data)
    per = math.ceil(n / parts)
    base = os.path.splitext(os.path.basename(src_path))[0]
    if out_prefix is None:
        out_prefix = os.path.join(os.path.dirname(src_path), base)
    os.makedirs(os.path.dirname(out_prefix) or '.', exist_ok=True)
    for r in range(parts):
        s = r * per
        e = min(n, s + per)
        shard = data[s:e]
        out_path = f"{out_prefix}.rank{r}.of{parts}.pkl"
        with open(out_path, 'wb') as f:
            pickle.dump(shard, f)
        print(f"wrote {out_path}  samples={len(shard)}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', required=True, help='source pkl')
    ap.add_argument('--parts', type=int, required=True, help='world size')
    ap.add_argument('--out_prefix', default=None, help='output prefix without suffix')
    args = ap.parse_args()
    shard_pkl(args.src, args.parts, args.out_prefix)
