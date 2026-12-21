"""Среднее время и jitter готовых клипов, после прогрева."""
from time import perf_counter
import warnings
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from clips import extract_frames

class Clips(Dataset):
    def __init__(self,path,T=8,count=64):
        self.path,self.T,self.count = path,T,count
    def __len__(self):
        return self.count
    def __getitem__(self,index):
        start = perf_counter()
        images = torch.from_numpy(extract_frames(self.path,self.T))
        return images, (perf_counter()-start)*1000

def benchmark(path):
    dataset = Clips(path)
    rows = []
    for workers in [0,1,2]:
        for pin in [False,True]:
            loader = DataLoader(dataset,batch_size=1,num_workers=workers,pin_memory=pin,
                                persistent_workers=workers>0)
            with warnings.catch_warnings(record=True) as notes:
                for _ in loader: pass
                start = prev = perf_counter()
                for i,(images,job) in enumerate(loader):
                    now = perf_counter()
                    rows.append(dict(workers=workers,pin=pin,pinned=images.is_pinned(),i=i,
                                     job_ms=job.item(),wait_ms=(now-prev)*1000))
                    prev = now
                elapsed = perf_counter()-start
            for note in notes: print(note.message)
            for row in rows[-len(dataset):]:
                row['elapsed_s'] = elapsed
            del loader
    df = pd.DataFrame(rows)
    df.to_csv('results/loader_raw.csv',index=False)
    summary = df.groupby(['workers','pin','pinned'],as_index=False).agg(
        seconds=('elapsed_s','first'),mean_ms=('wait_ms','mean'),jitter_ms=('wait_ms','std'),
        job_ms=('job_ms','mean'),job_std_ms=('job_ms','std'))
    summary['clips_s'] = len(dataset)/summary.seconds
    summary['sample_fps'] = summary.clips_s*dataset.T
    summary['decode_fps'] = summary.clips_s*len(decode(path)[1])
    summary.to_csv('results/loader.csv',index=False)
    print(summary.to_string(index=False))

if __name__=='__main__':
    from clips import decode
    torch.set_num_threads(1)
    benchmark('demo_run/demo_vfr.mp4')
