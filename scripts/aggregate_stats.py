"""Aggregate seed-level metrics by full method/configuration name."""
import argparse
from pathlib import Path
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["truthfulqa","ultrafeedback","toxicity"], required=True)
    args=parser.parse_args()
    base=ROOT/"results"/args.dataset/"eval_results"/"stat_results"
    files=sorted(base.glob("*-seed*.csv"))
    if not files: raise FileNotFoundError(base)
    frames=[]
    for f in files:
        df=pd.read_csv(f)
        df["Seed"]=int(f.stem.rsplit("-seed",1)[1])
        frames.append(df)
    df=pd.concat(frames,ignore_index=True)
    keys=["Model","Steering Method"]
    if df.duplicated(keys+["Seed"]).any():
        raise ValueError("Duplicate model/method/seed rows")
    metrics=[c for c in df.select_dtypes("number").columns if c!="Seed"]
    out=df.groupby(keys,dropna=False)[metrics].agg(["mean","std","count"])
    out.columns=[" ".join(c) for c in out.columns]
    dest=base.parent/"summary_by_configuration.csv"
    out.reset_index().to_csv(dest,index=False)
    print(dest)
if __name__=="__main__": main()
