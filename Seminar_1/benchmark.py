"""FFmpeg: 10 повторов ролика за один прогон, прогрев и пять измерений."""
import csv
import re
import subprocess
from pathlib import Path
import platform

def run(path, mode):
    args = ['ffmpeg','-hide_banner','-nostats','-loglevel','verbose','-benchmark']
    if mode != 'cpu':
        args += ['-hwaccel',mode]
    args += ['-stream_loop','9','-i',str(path),'-an','-fps_mode','passthrough','-f','null','-']
    log = subprocess.run(args,capture_output=True,text=True,check=True).stderr
    if re.search('Failed setup|malfunction|failed to initialise|fallback',log,re.I):
        raise RuntimeError(log)
    n = int(re.findall(r'frame=\s*(\d+)',log)[-1])
    u,s,t = map(float,re.search(r'utime=([.\d]+)s stime=([.\d]+)s rtime=([.\d]+)s',log).groups())
    return dict(decoder=mode,frames=n,wall_s=t,cpu_s=u+s,ms_frame=1000*t/n,fps=n/t),log

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--hw',default='videotoolbox' if platform.system()=='Darwin' else 'cuda')
    parser.add_argument('--video',default='demo_run/demo_vfr.mp4')
    args = parser.parse_args()
    modes = ['cpu',args.hw]
    rows = []
    for i in range(6):
        for mode in modes[::1 if i%2 else -1]:
            row,log = run(args.video,mode)
            if i:
                rows.append(dict(trial=i,**row))
                Path(f'results/{mode}.log').write_text(log)
    with open('results/decode.csv','w') as f:
        writer = csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
