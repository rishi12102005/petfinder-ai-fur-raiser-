"""V10. Only original PetFinder training CSV and JPEG inputs."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from concurrent.futures import ThreadPoolExecutor
from PIL import Image,ImageOps

ROOT=Path(__file__).resolve().parents[1]/'data'
SOURCE=ROOT/'petfinder-adoption-prediction'
import os
OUT=ROOT/'review'/os.environ.get('V10_OUT','v10')
SIZE=96


def rows():
    df=pd.read_csv(SOURCE/'train/train.csv')
    ix,_=next(GroupShuffleSplit(1,test_size=.15,random_state=20270228).split(df,groups=df.RescuerID))
    return df.iloc[ix].reset_index(drop=True)


def decode(path):
    with Image.open(path) as img:
        return np.asarray(ImageOps.exif_transpose(img).convert('RGB').resize((SIZE,SIZE),Image.Resampling.BILINEAR))


if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    df=rows()
    paths=[SOURCE/'train_images'/f'{r.PetID}-{k}.jpg' for r in df.itertuples() for k in range(1,int(r.PhotoAmt)+1)]
    arr=np.lib.format.open_memmap(OUT/'pixels.tmp',mode='w+',dtype=np.uint8,shape=(len(paths),SIZE,SIZE,3))
    with ThreadPoolExecutor(5) as pool:
        for start in range(0,len(paths),256):
            for i,x in enumerate(pool.map(decode,paths[start:start+256]),start):
                arr[i]=x
    arr.flush()
    del arr
    (OUT/'pixels.tmp').replace(OUT/'pixels.npy')
    np.savez(OUT/'order.npz',ids=df.PetID.to_numpy(str),counts=df.PhotoAmt.to_numpy(int))
    print(len(df),len(paths))
