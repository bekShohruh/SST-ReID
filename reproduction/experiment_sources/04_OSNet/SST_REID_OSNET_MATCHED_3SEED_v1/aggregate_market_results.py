from pathlib import Path
import csv, json, statistics

ROOT = Path(__file__).resolve().parent
R = ROOT / "results"
rows=[]
for p in sorted(R.glob("*/seed_*/summary.json")):
    d=json.loads(p.read_text(encoding="utf-8"))
    rows.append({
        "model":d["model"],"seed":d["seed"],"rank1":d["rank1"],"rank5":d["rank5"],
        "rank10":d["rank10"],"mAP":d["mAP"],"params":d["params"],
        "checkpoint_sha256":d["checkpoint_sha256"]
    })
if not rows:
    raise SystemExit("No completed summary.json files found under results/")

with (ROOT/"market_per_seed.csv").open("w",newline="",encoding="utf-8") as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

groups={}
for r in rows:groups.setdefault(r["model"],[]).append(r)
out=[]
for model,rr in sorted(groups.items()):
    x={"model":model,"n_seeds":len(rr),"params":rr[0]["params"]}
    for key in ["rank1","rank5","rank10","mAP"]:
        vals=[float(z[key]) for z in rr]
        x[f"{key}_mean"]=statistics.mean(vals)
        x[f"{key}_sd"]=statistics.stdev(vals) if len(vals)>1 else 0.0
    out.append(x)
with (ROOT/"market_aggregate.csv").open("w",newline="",encoding="utf-8") as f:
    w=csv.DictWriter(f,fieldnames=list(out[0]));w.writeheader();w.writerows(out)
(ROOT/"market_aggregate.json").write_text(json.dumps(out,indent=2),encoding="utf-8")

print("\nMARKET REVIEWER AGGREGATE")
for x in out:
    print(f"{x['model']:18s} n={x['n_seeds']} "
          f"R1={x['rank1_mean']:.4f} ± {x['rank1_sd']:.4f} "
          f"mAP={x['mAP_mean']:.4f} ± {x['mAP_sd']:.4f}")
print(f"\nSaved: {ROOT/'market_per_seed.csv'}")
print(f"Saved: {ROOT/'market_aggregate.csv'}")
