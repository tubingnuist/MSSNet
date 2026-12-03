import argparse
import json
from pathlib import Path
import statistics


def main():
    parser = argparse.ArgumentParser(description='Compare two reconstruction runs on common scenes, using final outputs only.')
    parser.add_argument('baseline', type=Path)
    parser.add_argument('candidate', type=Path)
    args = parser.parse_args()
    def read(root):
        return {row['scene']:row for row in json.loads((root/'summary.json').read_text())}
    a,b=read(args.baseline),read(args.candidate)
    common=sorted(a.keys()&b.keys())
    if not common:
        raise SystemExit('No common scenes.')
    deltas=[]
    print(f'{"Scene":16} {"Base final":>12} {"New final":>12} {"Delta dB":>12} {"Base best*":>12} {"New best*":>12}')
    for name in common:
        x,y=a[name],b[name]
        p,q=x['final'].get('psnr_db'),y['final'].get('psnr_db')
        if p is None or q is None:
            print(f'{name:16} residual: {x["final"]["relative_residual"]:.6g} -> {y["final"]["relative_residual"]:.6g}')
            continue
        delta=q-p; deltas.append(delta)
        print(f'{name:16} {p:12.4f} {q:12.4f} {delta:+12.4f} {x["diagnostic_best_psnr_db"]:12.4f} {y["diagnostic_best_psnr_db"]:12.4f}')
    if deltas: print(f'Mean final PSNR difference: {statistics.mean(deltas):+.4f} dB ({len(deltas)} scenes)')
    print('* Best-stage PSNR is diagnostic only; it is not the returned reconstruction.')

if __name__=='__main__':
    main()
