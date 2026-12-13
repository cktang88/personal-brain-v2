"""Chronological interview pool and later targets of a separate genre."""
from pathlib import Path
import numpy as np
from ..tags.data import read, library, reference, CACHE, CUT, SPLIT
import json

HERE=Path(__file__).resolve().parent


def build():
    r,_,m,begins=read()
    lib=library(r)
    ref=reference(r,lib)
    target=m.loc[lib].genres.str.contains("Comedy|Action",regex=True).to_numpy()
    old=json.loads((CACHE/"episodes.json").read_text())
    exclude=[row["who"] for rows in old for row in rows]
    def split(start,stop):
        index=begins[(begins>=start)&(begins<stop)].index.difference(exclude)
        z=r.loc[r.userId.isin(index) & r.movieId.isin(lib) & (r.timestamp<stop)].copy()
        z["item"]=lib.get_indexer(z.movieId)
        z=z.sort_values(["userId","timestamp","item"])
        t=target[z["item"]]
        source=z.loc[~t].groupby("userId").head(64)
        date=source.groupby("userId").timestamp.agg(["size","max"])
        origin=date["max"][date["size"]==64]
        future=z.loc[t & (z.timestamp>z.userId.map(origin)+86400)].groupby("userId").head(16)
        keep=future.userId.value_counts().loc[lambda n:n==16].sort_index().index
        def vals(df,k,col):
            return df.loc[df.userId.isin(keep),col].to_numpy().reshape(-1,k)
        return [vals(source,64,"item"),vals(source,64,"rating"),vals(future,16,"item"),vals(future,16,"rating")]
    print(len(lib),int(target.sum()),len(exclude),flush=True)
    data={"target":target,**ref}
    for name,start,stop in [("dev",CUT,SPLIT),("test",SPLIT,2**31-1)]:
        rows=split(start,stop)
        print(name,len(rows[0]),flush=True)
        data.update({name+str(i):a for i,a in enumerate(rows)})
    np.savez(CACHE/"interview.npz",**data)


if __name__=="__main__":
    build()
