"""Временные метки, выборка, перекодирование и оптический поток."""
import json
from pathlib import Path
import re
import subprocess
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from clips import decode, extract_frames
from video_example import inspect_video

out = Path('results')
out.mkdir(exist_ok=True)
vfr = Path('demo_run/demo_vfr.mp4')
cfr = Path('demo_run/demo_cfr.mp4')

def ff(*args):
    return subprocess.run(['ffmpeg','-hide_banner','-y',*map(str,args)],
                          check=True,capture_output=True,text=True).stderr

ff('-f','lavfi','-i','testsrc2=size=320x180:rate=30:duration=4',
   '-c:v','libx264','-preset','ultrafast','-pix_fmt','yuv420p',
   '-x264-params','colorprim=bt709:transfer=bt709:colormatrix=bt709',cfr)
fig,ax = plt.subplots(figsize=(10,3))
streams = {}
for path,color in [(vfr,'#c45b33'),(cfr,'#116f87')]:
    stream,times = inspect_video(path)
    streams[path.stem] = dict(stream,count=len(times))
    dt = np.diff(times)*1000
    pd.DataFrame({'pts_s':times,'delta_ms':np.r_[np.nan,dt]}).to_csv(out/f'{path.stem}.csv',index=False)
    ax.plot(np.arange(1,len(times)),dt,'.-',color=color,label=path.stem,alpha=.85)
ax.set(xlabel='Номер второго кадра в паре',ylabel='Интервал PTS, мс',ylim=(28,74))
ax.legend(ncol=2,loc='upper right')
fig.tight_layout()
fig.savefig(out/'pts.png',dpi=150)
(out/'streams.json').write_text(json.dumps(streams,indent=2))
ref = json.loads((vfr.parent/'report.json').read_text())['sample']
for mode in ('uniform','random'):
    _,ids,target,actual = extract_frames(vfr,8,mode,return_info=True)
    err = np.abs(actual-target)*1000
    if mode=='uniform':
        assert ids.tolist()==ref['selected_indices']
        assert np.isclose(err.max(),ref['max_abs_error_ms'],atol=.001)
    table = pd.DataFrame(dict(index=ids,target_s=target,actual_s=actual,error_ms=err))
    table.to_csv(out/f'{mode}.csv',index=False)
    print(mode,table,sep='\n')

quality = []
for crf in (18,23,28):
    path = vfr.parent/f'out{crf}.mp4'
    ff('-i',cfr,'-c:v','libx264','-crf',crf,path)
    assert inspect_video(path)[1]==inspect_video(cfr)[1]
    row = dict(crf=crf,bytes=path.stat().st_size)
    for metric,pattern in [('psnr',r'average:([\d.]+)'),('ssim',r'All:([\d.]+)')]:
        stats = out/f'{metric}{crf}.log'
        log = ff('-i',cfr,'-i',path,'-lavfi',f'{metric}=stats_file={stats}','-f','null','-')
        assert len(stats.read_text().splitlines())==120
        row[metric] = float(re.search(pattern,log).group(1))
    quality.append(row)
q = pd.DataFrame(quality)
q.to_csv(out/'quality.csv',index=False)
fig,ax = plt.subplots(figsize=(6,3))
ax.plot(q.crf,q.psnr,'o-',color='#116f87')
ax.set(xlabel='CRF',ylabel='PSNR, дБ',xticks=q.crf)
ax.grid(alpha=.22)
fig.tight_layout()
fig.savefig(out/'quality.png',dpi=150)

images,pts,_ = decode(vfr)
rows = []
prev = None
for i,image in enumerate(images):
    gray = cv2.cvtColor(image,cv2.COLOR_RGB2GRAY)
    if prev is not None:
        flow = cv2.calcOpticalFlowFarneback(prev,gray,None,.5,3,15,3,5,1.2,0)
        mag = cv2.magnitude(flow[...,0],flow[...,1]).mean()
        dt = pts[i]-pts[i-1]
        rows.append((i-1,i,pts[i],dt*1000,mag,mag/dt))
    prev = gray
motion = pd.DataFrame(rows,columns=['from','to','pts_s','dt_ms','px','px_s'])
motion.to_csv(out/'motion.csv',index=False)
print(motion.nlargest(5,'px'),motion.nlargest(3,'px_s'))
fig,axes = plt.subplots(2,1,figsize=(10,4.6),sharex=True)
for ax,key,unit in zip(axes,['px','px_s'],['Смещение, пикс.','Скорость, пикс./с']):
    ax.plot(motion.pts_s,motion[key],color='#116f87')
    peak = motion.nlargest(3,key)
    ax.scatter(peak.pts_s,peak[key],color='#c45b33',zorder=3)
    ax.set_ylabel(unit)
axes[-1].set_xlabel('PTS второго кадра, с')
fig.tight_layout()
fig.savefig(out/'motion.png',dpi=150)
