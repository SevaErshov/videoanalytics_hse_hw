"""Выбор по PTS и нарезка коротких роликов. Время в CSV относительно первого PTS."""
import argparse
import csv
from pathlib import Path
import av
import numpy as np
from PIL import Image

def decode(path):
    frames, times = [], []
    with av.open(str(path)) as video:
        stream = video.streams.video[0]
        stream.codec_context.thread_count = 1
        for f in video.decode(stream):
            if f.pts is None or f.is_corrupt:
                raise ValueError(f'Нет PTS или повреждён кадр {len(times)}')
            times.append(float(f.pts * f.time_base))
            frames.append(f.to_ndarray(format='rgb24'))
        if stream.frames and stream.frames != len(times):
            raise ValueError(f'Получено {len(times)} из {stream.frames} кадров')
        if len(times)<2 or np.any(np.diff(times)<=0):
            raise ValueError('Недостаточно кадров либо нарушен порядок PTS')
        last = float(f.duration*f.time_base) if f.duration else np.median(np.diff(times))
    return np.stack(frames),np.asarray(times),times[-1]+last

def nearest(pts, targets):
    right = np.searchsorted(pts,targets).clip(1,len(pts)-1)
    left = right-1
    return np.where(targets-pts[left]<=pts[right]-targets+1e-12,left,right)

def extract_frames(path,T,mode='uniform',seed=42,return_info=False):
    if not isinstance(T,(int,np.integer)) or T<1:
        raise ValueError('T должно быть положительным целым')
    frames,pts,_ = decode(path)
    if mode=='uniform':
        targets = np.linspace(pts[0],pts[-1],T)
    elif mode=='random':
        targets = np.sort(np.random.default_rng(seed).uniform(pts[0],pts[-1],T))
    else:
        raise ValueError(mode)
    idx = nearest(pts,targets)
    if return_info:
        return frames[idx],idx,targets,pts[idx]
    return frames[idx]

def split(paths,dest):
    dest.mkdir(exist_ok=True,parents=True)
    rows,issues = [],[]
    for path in paths:
        try:
            images,pts,end = decode(path)
        except (av.error.FFmpegError,OSError,ValueError,IndexError) as err:
            issues.append([path,'decode',str(err)])
            continue
        dt = np.diff(pts)
        for k in np.flatnonzero(dt>max(.1,3*np.median(dt))):
            issues.append([path,'gap',f'{k} → {k+1}: {dt[k]:.6f} s'])
        for number in range(int((end-pts[0]+1e-8)//2)):
            start = 2*number
            targets = pts[0]+start+np.arange(60)/30
            idx = nearest(pts,targets)
            folder = dest/f'{path.stem}_clip_{number}'
            folder.mkdir(exist_ok=True)
            for i,j in enumerate(idx):
                Image.fromarray(images[j]).save(folder/f'{i:03}.png')
            assert len(list(folder.glob('*.png')))==60
            rows.append([path,folder.name,start,start+2,30,len(idx),len(set(idx)),pts[0]])
    for name,header,data in [('clips','source folder start_s end_s fps count unique first_pts_s',rows),
                             ('issues','source type details',issues)]:
        with (dest/f'{name}.csv').open('w',newline='') as f:
            w = csv.writer(f)
            w.writerow(header.split())
            w.writerows(data)
    print('Клипов',len(rows),'замечаний',len(issues))

if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('paths',nargs='+',type=Path)
    parser.add_argument('--dest',type=Path,default=Path('clips'))
    args = parser.parse_args()
    split(args.paths,args.dest)
