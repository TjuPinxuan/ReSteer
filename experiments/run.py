"""Unified serial experiment launcher; run from any working directory."""
import argparse
import os
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
LAYERS = {"Llama3.1-8B-Base":13, "Falcon-7B-Base":14,
          "Mistral-7B-Base":15, "Qwen2.5-7B-Base":13}
STRENGTHS = dict(zip(LAYERS, [(3,4,5,6),(20,21,22,23),(2,3,4,5),(13,14,15,16)]))
TASKS = {"truthfulqa":"truthfulqa", "ultrafeedback":"ultrafeedback", "toxicity":"detox"}
BASELINES = ("NoSteer","RepE","ITI","CAA","MiMiC","LinAcT","ODESteer","StepODESteer","SphericalSteer")

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["baseline","main","iteration","kernel","prepare"])
    parser.add_argument("--model", choices=LAYERS, default="Llama3.1-8B-Base")
    parser.add_argument("--datasets", default="truthfulqa,ultrafeedback,toxicity")
    parser.add_argument("--seeds", "--seed", dest="seeds")
    parser.add_argument("--rounds")
    parser.add_argument("--alpha", type=float, default=0.25)
    parser.add_argument("--kernel-alpha", type=float, default=0.25)
    parser.add_argument("--methods", default=",".join(BASELINES))
    parser.add_argument("--max-train-samples", type=int)
    parser.add_argument("--skip-eval", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    tasks = args.datasets.split(",")
    if any(t not in TASKS for t in tasks): parser.error("Unknown dataset")
    seeds = [int(s) for s in (args.seeds or ("42,43,44" if args.mode in ("baseline","main") else "42")).split(",")]
    rounds = [int(t) for t in (args.rounds or ("1,3,5,7,9" if args.mode=="iteration" else "3")).split(",")]
    if any(t<1 for t in rounds): parser.error("Rounds must be positive")
    if args.max_train_samples is not None and args.max_train_samples<1: parser.error("Sample cap must be positive")
    methods = args.methods.split(",")
    if any(m not in BASELINES for m in methods): parser.error("Unknown baseline")
    layer = LAYERS[args.model]
    def call(*parts):
        cmd = [sys.executable,"-u",*map(str,parts)]
        print(shlex.join(cmd), flush=True)
        if not args.dry_run:
            subprocess.run(cmd, cwd=ROOT, check=True)
    for task in tasks:
        stem = TASKS[task]
        if args.mode=="prepare":
            if task=="toxicity":
                call("data/toxicity/preprocess_jigsaw.py")
                call("data/toxicity/preprocess_rtp.py")
            call(f"data/{task}/format_dataset.py")
            call(f"data/{task}/extract_activations.py","-m",args.model,"-l",layer,"-b",4 if task=="ultrafeedback" else 10)
            continue
        for seed in seeds:
            if args.mode=="baseline":
                jobs = [(m,t) for m in methods for t in ([None] if m=="NoSteer" else STRENGTHS[args.model])]
            elif args.mode=="kernel":
                jobs = [("ReSteer",t) for t in rounds]+[("ReSteer-Kernel",t) for t in rounds]
            else:
                jobs = [("ReSteer",t) for t in rounds]
            # UF win rate needs matching NoSteer output.
            if task=="ultrafeedback" and not any(m=="NoSteer" for m,t in jobs):
                jobs.insert(0,("NoSteer",None))
            for method,t in jobs:
                overrides = [f"model={args.model}",f"layer_idx={layer}",f"seed={seed}",f"steer={method}"]
                if t is not None: overrides.append(f"steer.T={t}")
                if method in ("ReSteer","ReSteer-Kernel"):
                    overrides.append(f"steer.kwargs.alpha={args.kernel_alpha if method=='ReSteer-Kernel' else args.alpha}")
                    if args.max_train_samples is not None:
                        overrides.append(f"steer.kwargs.max_train_samples={args.max_train_samples}")
                call(f"scripts/{task}/{stem}_generate.py",*overrides)
            if not args.skip_eval:
                call(f"scripts/{task}/{stem}_eval.py","-m",args.model,"-l",layer,"-s",seed,"-d")

if __name__=="__main__":
    main()
