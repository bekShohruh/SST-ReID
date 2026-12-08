"""Generate manuscript-ready tables and independent plots from archived CSV records."""
from __future__ import annotations
import csv
import math
from pathlib import Path
from importlib.resources import files

IMAGE_MODELS=["EfficientNet-B0 AvgPool","EfficientNet-B0 GeM","OSNet-x0.25","OSNet-x0.5",
              "SST-ReID, full","SST-ReID, no Transformer"]
def source_csv(filename, results_root=None):
    if results_root:
        p=Path(results_root)/filename
        if p.exists():return p
    return files("sstreid_research.data").joinpath(filename)
def records(filename, results_root=None):
    with source_csv(filename,results_root).open("r",encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))
def numeric_mu_sd(text):
    v=text.replace("±","+").split("+")
    return float(v[0].strip()),float(v[1].strip()) if len(v)>1 else 0.0
def image_rows(results_root=None):
    rows=records("CUHK03_OFFICIAL_SIX_MODELS.csv",results_root)
    # Explicit order is for a clear plot, not a ranking.
    return sorted(rows,key=lambda r:IMAGE_MODELS.index(r["Model"]) if r["Model"] in IMAGE_MODELS else 999)
def csv_write(file,header,rows):
    file.parent.mkdir(parents=True,exist_ok=True)
    with file.open("w",encoding="utf-8",newline="") as f:
        w=csv.writer(f);w.writerow(header);w.writerows(rows)
def generate(out, *, results_root=None, draw=True):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    rows=image_rows(results_root)
    result=[]
    for row in rows:
        for dataset,prefix in (("Market-1501","Market"),("CUHK03-NP detected","CUHK03-NP")):
            a,s=numeric_mu_sd(row[f"{prefix} Rank-1 (%)"])
            b,t=numeric_mu_sd(row[f"{prefix} mAP (%)"])
            result.append([dataset,row["Model"],3,a,s,b,t,row["Source/protocol"]])
    csv_write(out/"table_image_reid_3seed.csv",["dataset","model","training_seeds","rank1_mean","rank1_sample_sd","mAP_mean","mAP_sample_sd","source_note"],result)
    vid=[]
    for r in records("ilids_overall.csv",results_root):
        vid.append(["iLIDS-VID",r["model"],r["n_splits"],r["n_runs"],r["rank1_mean"],r["rank1_sd_across_splits"],r["mAP_mean"],r["mAP_sd_across_splits"],r["aggregation"]])
    csv_write(out/"table_video_reid.csv",["dataset","model","official_splits","trained_runs","rank1_mean","rank1_sd_across_split_means","mAP_mean","mAP_sd_across_split_means","aggregation"],vid)
    custom=[]
    for r in records("mot20_aggregate.csv",results_root):
        custom.append(["MOT20-derived temporal reappearance (custom)",r["model"],r["n_seeds"],r["rank1_mean"],r["rank1_sample_sd"],r["mAP_mean"],r["mAP_sample_sd"],r["query_count"],r["gallery_count"]])
    csv_write(out/"table_mot20_custom_not_official_reid.csv",["custom_protocol","model","seeds","rank1_mean","rank1_sample_sd","mAP_mean","mAP_sample_sd","queries","gallery"],custom)
    profile=[]
    for r in records("unified_profile.csv",results_root):
        profile.append([r.get(k,"") for k in ("model","params_retrieval","gflops_thop_2mac","latency_ms_mean","latency_ms_sd","gpu","batch","dtype")])
    csv_write(out/"table_controlled_complexity.csv",["model","retrieval_parameters","approx_gflops_2x_thop_mac","latency_ms","latency_ms_sd","device","batch","precision"],profile)
    md=["# SST-ReID experimental comparison tables","",
        "All values below are archived experimental results, not new training runs.",
        "Standard **image Re-ID**, official **video Re-ID**, and custom **temporal reappearance** protocols are separate; do not compare scores directly between protocols.",
        "All performance columns are Rank-1 and **mAP**, not pair-level classification accuracy.","",
        "## Image Re-ID: three seeds, mean ± sample SD (%)","",
        "| Model | Market Rank-1 | Market mAP | CUHK03-NP Rank-1 | CUHK03-NP mAP |",
        "|---|---:|---:|---:|---:|"]
    for r in rows:
        md.append("| "+" | ".join([r["Model"],r["Market Rank-1 (%)"],r["Market mAP (%)"],r["CUHK03-NP Rank-1 (%)"],r["CUHK03-NP mAP (%)"]])+" |")
    md.extend(["","Notes: CUHK03-NP uses the detected official protocol. OSNet source code and pretrained weights are not bundled. Some baseline training implementations differ; consult the provenance notes.","",
               "## iLIDS-VID: official 10 splits, three seeds per split","",
               "| Model | Rank-1, mean ± SD | mAP, mean ± SD |", "|---|---:|---:|"])
    for r in records("ilids_overall.csv",results_root):
        md.append(f"| {r['model']} | {float(r['rank1_mean']):.2f} ± {float(r['rank1_sd_across_splits']):.2f} | {float(r['mAP_mean']):.2f} ± {float(r['mAP_sd_across_splits']):.2f} |")
    md.extend(["", "SD for iLIDS is computed across equal-weight split means, **not across all 30 runs**.","",
               "## MOT20-derived custom temporal reappearance protocol","",
               "| Model | Rank-1, mean ± SD | mAP, mean ± SD |", "|---|---:|---:|"])
    for r in records("mot20_aggregate.csv",results_root):
        md.append(f"| {r['model']} | {float(r['rank1_mean']):.2f} ± {float(r['rank1_sample_sd']):.2f} | {float(r['mAP_mean']):.2f} ± {float(r['mAP_sample_sd']):.2f} |")
    md.extend(["","Custom MOT20 temporal reappearance is **not** the official cross-camera person Re-ID protocol and **not** an MOT tracking metric.","",
               "## Computational profiling","",
               "Profiling was on GTX 1080, FP32, batch size 1, 256x128 input; approximate GFLOPs use 2 × THOP-counted MACs (unsupported ops can be omitted).",
               "Do not generalize hardware-dependent latency/FPS comparisons to other devices.","",
               "## Data provenance","",
               "Image table: `results/official_summaries/CUHK03_OFFICIAL_SIX_MODELS.csv`.",
               "Video: `results/official_summaries/ilids_overall.csv`; custom MOT20: `results/official_summaries/mot20_aggregate.csv`.",
               "Profiles: `results/official_summaries/unified_profile.csv`.",
               "The generated figures use the CSV inputs at runtime; no interpolated CMC curves are fabricated."])
    (out/"COMPARISON_REPORT.md").write_text("\n".join(md)+"\n",encoding="utf-8")
    generated=["table_image_reid_3seed.csv","table_video_reid.csv","table_mot20_custom_not_official_reid.csv","table_controlled_complexity.csv","COMPARISON_REPORT.md"]
    if draw:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
        names=[r["Model"].replace("EfficientNet-B0 ","Eff-B0 ").replace("SST-ReID, ","SST ") for r in rows]
        for dataset,prefix in (("Market-1501","Market"),("CUHK03-NP detected","CUHK03-NP")):
            for metric,label in (("Rank-1","Rank-1 (%)"),("mAP","mAP (%)")):
                means=[numeric_mu_sd(r[f"{prefix} {metric} (%)"])[0] for r in rows]
                sds=[numeric_mu_sd(r[f"{prefix} {metric} (%)"])[1] for r in rows]
                fig,ax=plt.subplots(figsize=(9.3,4.8),constrained_layout=True)
                yy=np.arange(len(names))
                ax.barh(yy,means,xerr=sds,capsize=3,alpha=0.85)
                ax.set_yticks(yy,names);ax.invert_yaxis();ax.set_xlim(0,100)
                ax.set_xlabel(label);ax.set_title(f"{dataset}: {label} across three training seeds")
                ax.grid(axis="x",alpha=.20)
                for i,v in enumerate(means):ax.text(min(v+1.2,96),i,f"{v:.2f}",va="center",fontsize=8)
                stem=f"image_{prefix.lower().replace('03-np','03np').replace('-','_')}_{metric.lower().replace('-','')}_3seeds"
                for ext in ("png","pdf"):
                    fig.savefig(out/f"{stem}.{ext}",dpi=250)
                    generated.append(f"{stem}.{ext}")
                plt.close(fig)
        for source,stem,title,sdkey in (("ilids_overall.csv","ilids_vid","iLIDS-VID — video Re-ID / 10 splits","rank1_sd_across_splits"),
                                           ("mot20_aggregate.csv","mot20_custom","MOT20 — custom temporal reappearance / 3 seeds","rank1_sample_sd")):
            rr=records(source,results_root)
            fig,axes=plt.subplots(1,2,figsize=(10.5,4.2),constrained_layout=True)
            labels=[r["model"].replace("no_transformer","SST no Transformer").replace("sst_full","SST full") for r in rr]
            for ax,metric in zip(axes,("rank1","mAP")):
                key=f"{metric}_mean"; sd=f"{metric}_sd_across_splits" if source=="ilids_overall.csv" else f"{metric}_sample_sd"
                vals=[float(r[key]) for r in rr]; dev=[float(r[sd]) for r in rr]
                ax.bar(range(len(rr)),vals,yerr=dev,capsize=4)
                ax.set_xticks(range(len(rr)),labels,rotation=18,ha="right")
                ax.set_ylim(0,100);ax.set_ylabel(f"{metric} (%)");ax.grid(axis="y",alpha=.18)
                for i,v in enumerate(vals):ax.text(i,v+max(dev[i],0)+2,f"{v:.2f}",ha="center",fontsize=8)
            fig.suptitle(title)
            for ext in ("png","pdf"):
                fig.savefig(out/f"{stem}_rank1_map.{ext}",dpi=250)
                generated.append(f"{stem}_rank1_map.{ext}")
            plt.close(fig)
        # Complexity diagram uses approximate THOP figure (no claim of end-to-end FLOP equivalence).
        rrr=[r for r in records("unified_profile.csv",results_root) if r["model"] in ("eff_avg","sst_full","no_transformer","osnet_x0_25","osnet_x0_5")]
        fig,ax=plt.subplots(figsize=(7.4,4.8),constrained_layout=True)
        for r in rrr:
            x=float(r["gflops_thop_2mac"]); y=float(r["params_retrieval"])/1e6
            ax.scatter(x,y,s=90);ax.annotate(r["model"],(x,y),xytext=(5,4),textcoords="offset points",fontsize=8)
        ax.set_xlabel("Approximate GFLOPs (2 × THOP-counted MACs)")
        ax.set_ylabel("Retrieval-model parameters (millions)")
        ax.set_title("Complexity comparison (same input and profiling convention)")
        ax.grid(alpha=.2)
        for ext in ("png","pdf"):
            fig.savefig(out/f"complexity_gflops_params.{ext}",dpi=250)
            generated.append(f"complexity_gflops_params.{ext}")
        plt.close(fig)
    return generated
