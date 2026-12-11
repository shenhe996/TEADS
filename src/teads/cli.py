"""Command interface; legacy algorithms remain in legacy.py."""
import argparse
import csv
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed

DEFAULT_MODEL = Path(__file__).parent / "models/best_anomaly_model.pth"
COMMANDS = {"annotate", "detect", "train", "run", "check"}

def fingerprint(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024*1024), b""):
            h.update(block)
    return h.hexdigest()

def atomic_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2))
    tmp.replace(path)

def files_at(path):
    p = Path(path).resolve()
    files = sorted(p.glob("*.txt")) if p.is_dir() else [p]
    if not files or any(not f.is_file() for f in files):
        raise ValueError("Input TXT files not found")
    return [str(f) for f in files]

def detect(args):
    if os.environ.get("TEADS_RUN_LOG"):
        return detect_inner(args)
    from contextlib import redirect_stdout,redirect_stderr
    out=Path(args.outdir).resolve()
    out.mkdir(parents=True,exist_ok=True)
    logfile=out/(Path(args.input).name+".log")
    class ConclusionOnly:
        def __init__(self,terminal,log): self.terminal,self.log=terminal,log
        def write(self,data):
            self.log.write(data); self.log.flush()
            if data.lstrip().startswith("Conclusion:"):
                self.terminal.write(data+"\n" if not data.endswith("\n") else data)
                self.terminal.flush()
        def flush(self): self.log.flush(); self.terminal.flush()
    with open(logfile,"a",buffering=1) as log:
        try:
            with redirect_stdout(ConclusionOnly(sys.stdout,log)),redirect_stderr(log):
                detect_inner(args)
        except Exception as e:
            raise RuntimeError(str(e)+"; see "+str(logfile)) from e


def detect_inner(args):
    from . import legacy as m
    if getattr(args,"threads",None): m.torch.set_num_threads(args.threads)
    import pandas as pd
    files = files_at(args.input)
    model = Path(args.model).resolve()
    if not model.is_file():
        raise ValueError("Model not found: " + str(model))
    out = Path(args.outdir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    df = m.read_multiple_files(files, "testing")
    # Keep source identity reversible, avoiding collisions from abbreviated prefixes.
    original = df["Chr"].astype(str)
    df = df[df["Chr"] != "whole_genome"].copy()
    original = df["Chr"].astype(str)
    df["Chr"] = df["Source_Index"].astype(str) + "::" + original
    sources = dict(zip(df["Chr"], df["Source_File"]))
    df = df.drop(columns=["Source_File"])
    scaffolds = m.preprocess_data(df, 15, args.min_length, "testing")
    if not scaffolds:
        raise ValueError("No scaffolds pass minimum length/window filters")
    mapping = {}
    if not getattr(args,"id_map",None) and len(files)==1:
        candidate=Path(files[0]).parent/"id_mapping.tsv"
        if candidate.is_file(): args.id_map=str(candidate)
    if getattr(args, "id_map", None):
        with open(args.id_map) as f:
            mapping = {r["short_id"]: r["original_id"] for r in csv.DictReader(f, delimiter="\t")}
    for name, data in scaffolds.items():
        data["source_file"] = sources[name]
    previous = Path.cwd()
    try:
        os.chdir(out)
        results = m.combine_anomaly_detection_fixed(scaffolds, df, cnn_model_path=str(model), device=m.device, z_threshold=args.z_threshold)
        # Restore labels before producing both report and figures.
        renamed = {}
        labels = {}
        for name, data in scaffolds.items():
            short = name.split("::", 1)[1]
            label = mapping.get(short, short)
            if len(files) > 1:
                label = data["source_file"] + "::" + label
            labels[name] = label
            renamed[label] = data
        results["scaffold_names"] = [labels[n] for n in results["scaffold_names"]]
        if "outlier_results" in results:
            results["outlier_results"] = {labels.get(k,k):v for k,v in results["outlier_results"].items()}
        m.save_results(results, renamed, ".")
        m.visualize_classification_results(renamed, results)
        report = pd.read_csv("te_anomaly_results.csv")
        urgent = report[(report["Pattern_Score"] == 1) | (report["Reason"] == "Both pattern and CNN detected anomaly")]
        other_flagged = report[report["Final_Status"].isin(["anomaly", "doubt", "abnormal"]) & ~report.index.isin(urgent.index)]
        if len(urgent):
            conclusion = "Chromosomes requiring urgent inspection: " + ", ".join(urgent["Scaffold"].astype(str)) + "."
            if len(other_flagged):
                conclusion += " Additionally, reviewing chromosome metrics is recommended."
        elif len(other_flagged):
            conclusion = "No chromosomes currently require urgent inspection. However, reviewing chromosome metrics is recommended."
        else:
            conclusion = "Congratulations! The genome passed the TEADS checks."
        if getattr(args, "is_batch", False):
            conclusion = "Genome " + Path(args.genome).name + ": " + conclusion
        print("\nConclusion: " + conclusion, flush=True)
        Path("conclusion.txt").write_text(conclusion + "\n")
    finally:
        os.chdir(previous)
    atomic_json(out/"detection.json", {"model_sha256": fingerprint(model), "inputs": files})

def train(args):
    from . import legacy as m
    from sklearn.model_selection import train_test_split
    out = Path(args.outdir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    df = m.read_multiple_files(files_at(args.input), "training")
    # Use full sample identity rather than the legacy abbreviated filename prefix.
    df = df[df["Chr"] != "whole_genome"].copy()
    df["Chr"] = df["Source_Index"].astype(str) + "::" + df["Chr"].astype(str)
    df = df.drop(columns=["Source_File"])
    scaffolds = m.preprocess_data(df, 15, args.min_length, "training")
    if len(scaffolds) < 2:
        raise ValueError("Training requires at least two eligible scaffolds")
    a, b = train_test_split(list(scaffolds), test_size=0.4, random_state=42)
    previous = Path.cwd()
    try:
        os.chdir(out)
        m.train_anomaly_detection_model({k:scaffolds[k] for k in a}, {k:scaffolds[k] for k in b}, num_epochs=args.epochs, batch_size=args.batch_size, learning_rate=args.lr, device=m.device, cnn_doubt_percentile=args.cnn_doubt_percentile, cnn_anomaly_percentile=args.cnn_anomaly_percentile)
    finally:
        os.chdir(previous)

def normalize(genome, target, mapping):
    seen = set()
    count = 0
    with open(genome) as src, open(target, "w") as dst, open(mapping, "w") as mp:
        writer = csv.writer(mp, delimiter="\t")
        writer.writerow(["short_id", "original_id"])
        for line in src:
            if line.startswith(">"):
                header = line[1:].strip()
                original = header.split()[0] if header else ""
                if not original or original in seen:
                    raise ValueError("Empty or duplicate FASTA ID: " + original)
                seen.add(original)
                count += 1
                short = "s" + str(count)
                writer.writerow([short, original])
                dst.write(">" + short + "\n")
            else:
                if not count and line.strip():
                    raise ValueError("Invalid FASTA: sequence precedes first header")
                dst.write(line)
    if not count:
        raise ValueError("Empty FASTA")

def pipeline(args):
    from contextlib import redirect_stdout, redirect_stderr
    out = Path(args.outdir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    genome_name = Path(args.genome).name
    logpath = out/(genome_name+".log")
    class Tee:
        def __init__(self, terminal, logfile): self.terminal,self.logfile=terminal,logfile
        def write(self, data):
            if data.lstrip().startswith("Conclusion:"):
                self.terminal.write(data+"\n" if not data.endswith("\n") else data)
            self.logfile.write(data); self.logfile.flush()
        def flush(self): self.terminal.flush(); self.logfile.flush()
    with open(logpath,"a",buffering=1) as log:
        previous = os.environ.get("TEADS_RUN_LOG")
        os.environ["TEADS_RUN_LOG"] = str(logpath)
        try:
            with redirect_stdout(Tee(sys.stdout,log)), redirect_stderr(Tee(sys.stderr,log)):
                pipeline_inner(args)
        finally:
            if previous is None: os.environ.pop("TEADS_RUN_LOG",None)
            else: os.environ["TEADS_RUN_LOG"]=previous


def pipeline_inner(args):
    out = Path(args.outdir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    # Linux flock prevents concurrent writes to one sample directory.
    import fcntl
    with open(out/".lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return pipeline_locked(args, out)

def pipeline_locked(args, out):
    from . import profile
    genome = Path(args.genome).resolve()
    signature = {"genome": str(genome), "sha256": fingerprint(genome), "profile_version": 1}
    statefile = out/"state.json"
    state = json.loads(statefile.read_text()) if statefile.exists() else {"signature": signature, "done": {}}
    if statefile.exists() and not args.resume:
        raise ValueError("Existing run: use --resume or choose a new output directory")
    if state["signature"] != signature:
        raise ValueError("Input changed: choose a new output directory")
    def stage(name, outputs, action, key=None):
        entry = state["done"].get(name)
        if entry and entry.get("key") == key and all(p.is_file() and fingerprint(p) == entry["outputs"].get(str(p)) for p in outputs):
            print("Resume: skipping " + name, flush=True)
            if name == "detect":
                print("Conclusion: " + (out/"detection/conclusion.txt").read_text().strip(), flush=True)
            return
        # A rerun invalidates all downstream completion records.
        order = ["normalize", "finder", "retriever", "profile", "plot", "detect"]
        for later in order[order.index(name):]:
            state["done"].pop(later, None)
        atomic_json(statefile, state)
        action()
        if any(not p.is_file() for p in outputs):
            raise RuntimeError("Missing stage output: " + name)
        state["done"][name] = {"key":key, "outputs":{str(p):fingerprint(p) for p in outputs}}
        atomic_json(statefile, state)
    fasta = out/"normalized.fa"
    mapping = out/"id_mapping.tsv"
    stage("normalize", [fasta, mapping], lambda: normalize(genome, fasta, mapping))
    annotation = out/"annotation"
    annotation.mkdir(exist_ok=True)
    logpath = Path(os.environ["TEADS_RUN_LOG"])
    def execute(cmd, name):
        with open(logpath, "a", buffering=1) as log:
            log.write("Command: " + " ".join(cmd) + "\n")
            log.flush()
            try:
                process = subprocess.Popen(cmd, cwd=annotation, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
                for line in process.stdout:
                    print(line, end="", flush=True)
                if process.wait(): raise subprocess.CalledProcessError(process.returncode,cmd)
            except subprocess.CalledProcessError as e:
                raise RuntimeError(f"{name} failed (exit {e.returncode}); see {logpath}") from e
    # Keep the tool's working FASTA next to its generated intermediates.
    working = annotation/"normalized.fa"
    if not working.exists() or fingerprint(working) != fingerprint(fasta):
        shutil.copyfile(fasta, working)
    finder = annotation/"normalized.fa.finder.combine.scn"
    gff = annotation/"normalized.fa.out.gff3"
    stage("finder", [finder], lambda: execute(["LTR_FINDER_parallel", "-seq", str(working), "-threads", str(args.threads), "-harvest_out"], "finder"))
    stage("retriever", [gff], lambda: execute(["LTR_retriever", "-genome", str(working), "-inharvest", str(finder), "-threads", str(args.threads)], "retriever"))
    # Write final outputs directly, without a profile/ copy.
    txt = out/"distribution.txt"
    plot = out/"distribution.png"
    sample = Path(args.genome).name
    def build_profile():
        if not profile.process_single_gff(sample, str(out), gff_path=str(gff), output_path=str(txt)):
            raise RuntimeError("GFF statistics failed; see classification attributes")
    stage("profile", [txt], build_profile)
    def build_plot():
        if not profile.generate_scatter_plot(sample, str(out), txt_path=str(txt), plot_path=str(plot)):
            raise RuntimeError("Distribution plotting failed")
    stage("plot", [plot], build_plot)
    if args.command == "run":
        opts = argparse.Namespace(**vars(args))
        opts.input, opts.id_map, opts.outdir = str(txt), str(mapping), str(out/"detection")
        key = [fingerprint(args.model), args.min_length, args.z_threshold, "conclusion-v3", bool(getattr(args,"is_batch",False))]
        stage("detect", [out/"detection/te_anomaly_results.csv", out/"detection/detection.json", out/"detection/conclusion.txt"], lambda: detect(opts), key)

def process_genomes(args):
    source = Path(args.genome).resolve() if args.genome else None
    manifest = Path(args.outdir).resolve()/"samples.tsv"
    if source and source.is_dir():
        args.input_dir = str(source)
        return batch(args)
    if source and source.is_file():
        if manifest.exists():
            raise ValueError("This output directory belongs to a multi-genome run; pass its genome directory")
        return pipeline(args)
    if source is None and args.resume and manifest.is_file():
        args.input_dir = None
        return batch(args)
    raise ValueError("--genome must name an existing FASTA file or genome directory; directory resume may omit it")


def batch(args):
    import fcntl
    out = Path(args.outdir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    with open(out/".batch.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return batch_locked(args)

def batch_locked(args):
    out = Path(args.outdir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    manifest = out/"samples.tsv"
    if manifest.exists():
        if not args.resume:
            raise ValueError("Batch exists: use --resume")
        with open(manifest) as f:
            rows = list(csv.DictReader(f, delimiter="\t"))
    else:
        if args.resume or not args.input_dir:
            raise ValueError("First directory run requires --genome DIRECTORY and no --resume")
        root = Path(args.input_dir).resolve()
        genomes = sorted(p for p in root.iterdir() if p.is_file() and p.suffix.lower() in {".fa", ".fasta", ".fna", ".fsa_nt"})
        if not genomes:
            raise ValueError("No FASTA files found")
        rows = [{"sample_id": f"{i:03d}", "genome":str(p)} for i,p in enumerate(genomes, 1)]
        with open(manifest, "w") as f:
            w = csv.DictWriter(f, fieldnames=["sample_id", "genome"], delimiter="\t")
            w.writeheader(); w.writerows(rows)
    statuses = []
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        futures = {}
        for row in rows:
            opts = argparse.Namespace(**vars(args))
            opts.genome, opts.outdir = row["genome"], str(out/row["sample_id"])
            opts.is_batch = True
            futures[pool.submit(batch_worker, opts)] = row["sample_id"]
        for future in as_completed(futures):
            sample = futures[future]
            try:
                future.result()
                statuses.append([sample, "success", ""])
            except Exception as e:
                statuses.append([sample, "failed", str(e)])
            with open(out/"batch_status.tsv", "w") as f:
                w = csv.writer(f, delimiter="\t")
                w.writerow(["sample_id", "status", "message"])
                w.writerows(sorted(statuses))
    if any(s[1] == "failed" for s in statuses):
        raise RuntimeError("Some samples failed; see batch_status.tsv; rerun with --resume")

def batch_worker(args):
    pipeline(args)


def check(args):
    missing = []
    for name in ["numpy", "pandas", "matplotlib", "sklearn", "torch"]:
        ok = importlib.util.find_spec(name) is not None
        print(name, "OK" if ok else "MISSING")
        if not ok: missing.append(name)
    for name in ["LTR_FINDER_parallel", "LTR_retriever"]:
        value = shutil.which(name)
        print(name, value or "MISSING")
        if not value: missing.append(name)
    print("model:", args.model)
    if not Path(args.model).is_file(): missing.append("model")
    if missing: raise RuntimeError("Missing: " + ", ".join(missing))
    import tempfile
    with tempfile.TemporaryDirectory(prefix="teads-check-") as folder:
        fasta = Path(folder)/"dummy.fa"
        fasta.write_text(">dummy\n" + "ACGT"*100 + "\n")
        result = subprocess.run(["RepeatMasker", "-e", "ncbi", "-q", "-pa", "1", "-no_is", "-norna", "-nolow", "-lib", str(fasta), str(fasta)], cwd=folder, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=90)
        if result.returncode:
            raise RuntimeError("RepeatMasker functional test failed:\n" + result.stdout[-4000:])
    print("Entry dependencies and RepeatMasker functional test passed.")

def main():
    if len(sys.argv)>1 and sys.argv[1]=="-help": sys.argv[1]="--help"
    fmt=argparse.ArgumentDefaultsHelpFormatter
    parser=argparse.ArgumentParser(prog="teads",description="TEADS: Transposable Element Anomaly Detection System",formatter_class=fmt)
    parser.add_argument("--version",action="version",version="TEADS 0.1.0")
    specs={
        "min_length":(int,10000000,"Minimum scaffold length included in training/detection (bp)"),
        "batch_size":(int,16,"Number of scaffolds per training batch"),
        "epochs":(int,100,"Number of training epochs; interrupted training restarts"),
        "lr":(float,0.0001,"Training learning rate"),
        "z_threshold":(float,4.5,"Detection outlier Z-score threshold"),
        "cnn_doubt_percentile":(float,85,"Training validation percentile used to save CNN doubt threshold"),
        "cnn_anomaly_percentile":(float,90,"Training validation percentile used to save CNN anomaly threshold")}
    def add_options(target,names,suppress=False):
        for key in names:
            kind,default,helptext=specs[key]
            flags=["--"+key.replace("_","-")]
            if key=="lr": flags.append("--learning-rate")
            target.add_argument(*flags,dest=key,type=kind,default=argparse.SUPPRESS if suppress else default,help=helptext)
    add_options(parser,specs)
    parser.add_argument("--outdir", default="teads_output", help="Output directory")
    parser.add_argument("--threads", type=int, default=20, help="Annotation threads per genome or detection CPU threads")
    parser.add_argument("--resume",action="store_true",help="Resume completed workflow stages (annotate/run only; not training)")
    descriptions={"annotate":"Annotate LTR elements from a FASTA file or directory and generate distribution profiles and plots.",
                  "detect":"Detect chromosome anomalies from a TXT file or directory using a trained model.",
                  "train":"Train a new model using a directory of distribution TXT files.",
                  "run":"Run the complete workflow from a FASTA file or directory to chromosome anomaly detection.",
                  "check":"Check dependencies, model path and masking configuration"}
    sub=parser.add_subparsers(dest="command",required=True,title="commands",metavar="COMMAND")
    command_group=parser._action_groups[-1]
    parser._action_groups.remove(command_group)
    parser._action_groups.insert(0,command_group)
    parser.usage="teads COMMAND [arguments] [options]"
    training={"min_length","batch_size","epochs","lr","cnn_doubt_percentile","cnn_anomaly_percentile"}
    detection={"min_length","z_threshold"}
    for name,description in descriptions.items():
        q=sub.add_parser(name,help=description,description=description,formatter_class=fmt)
        q.add_argument("--outdir",default=argparse.SUPPRESS,help="Output directory (default: teads_output)")
        if name in {"detect","run","check"}:
            q.add_argument("--model",default=str(DEFAULT_MODEL),help="Trusted model checkpoint; defaults to bundled pretrained model")
        add_options(q,sorted(training) if name=="train" else sorted(detection) if name in {"detect","run"} else [],True)
        if name in {"annotate","run","detect"}:
            q.add_argument("--threads",type=int,default=argparse.SUPPRESS,help="Annotation threads per genome or detection CPU threads (default: 20)")
        if name in {"annotate","run"}:
            q.add_argument("--resume",action="store_true",default=argparse.SUPPRESS,help="Resume completed workflow stages; never resumes training")
        if name in {"annotate","run"}:
            q.add_argument("--genome",help="Input FASTA file or directory containing genome FASTA files")
            q.add_argument("--jobs",type=int,default=1,help="Concurrent genomes for directory input")
        if name in {"detect","train"}:
            q.add_argument("input",metavar="TXT",help="Directory containing training TXT files" if name=="train" else "TXT file or directory containing TXT files")
    def unified_help():
        import textwrap
        rows=list(descriptions.items())
        rows.extend([
            ("--genome FASTA_OR_DIR", "Input FASTA file or directory for annotate/run; directories use fixed numbered sample folders."),
            ("--model MODEL", "Trusted checkpoint for detect/run/check (default: bundled pretrained model)."),
            ("--jobs JOBS", "Concurrent genomes for directory input (default: 1). Total planned CPU threads: jobs x threads."),
        ])
        for action in parser._actions:
            if not action.option_strings:
                continue
            label=", ".join(action.option_strings)
            if action.nargs!=0:
                label+=" "+(action.metavar or action.dest.upper())
            detail=action.help or ""
            if action.default is not argparse.SUPPRESS and action.dest not in {"help","version"}:
                detail+=" (default: "+str(action.default)+")"
            rows.append((label,detail))
        lines=["usage: teads COMMAND [arguments] [options]", "", parser.description, "", "Arguments:"]
        width=38
        for label,detail in rows:
            wrapped=textwrap.wrap(detail,width=76) or [""]
            if len(label)>width-3:
                lines.append("  "+label)
                lines.append(" "*width+wrapped[0])
            else:
                lines.append(("  "+label).ljust(width)+wrapped[0])
            lines.extend(" "*width+t for t in wrapped[1:])
        lines.extend(["", "Examples:",
            "  teads run --genome genome.fa --outdir results --threads 20",
            "  teads check", ""])
        return "\n".join(lines)
    parser.format_help=unified_help
    args=parser.parse_args()
    if args.command not in {"annotate","run","detect"} and any(a=="--threads" or a.startswith("--threads=") for a in sys.argv[1:]):
        parser.error("--threads applies only to annotate, run and detect")
    if args.resume and args.command not in {"annotate","run"}:
        parser.error("--resume applies only to annotate and run; training always restarts")
    if args.command in {"annotate","run"} and not args.genome and not args.resume:
        parser.error("--genome FASTA_OR_DIR is required")
    # Reject irrelevant global parameters rather than silently ignoring them.
    allowed=training if args.command=="train" else detection if args.command in {"detect","run"} else set()
    for key in specs:
        flag="--"+key.replace("_","-")
        explicit=any(a==flag or a.startswith(flag+"=") for a in sys.argv[1:])
        if key=="lr": explicit=explicit or any(a=="--learning-rate" or a.startswith("--learning-rate=") for a in sys.argv[1:])
        if explicit and key not in allowed: parser.error(flag+" is not applicable to "+args.command)
    for field in ["threads","jobs","epochs","batch_size"]:
        if hasattr(args,field) and getattr(args,field)<=0: parser.error(field+" must be positive")
    if args.min_length<0 or args.z_threshold<=0: parser.error("Invalid length or Z threshold")
    if args.command=="train":
        if not Path(args.input).is_dir(): parser.error("train TXT must be a directory containing TXT files")
        if not (0<args.lr<1 and 0<args.cnn_doubt_percentile<args.cnn_anomaly_percentile<100): parser.error("Invalid learning rate or percentile thresholds")
    try:
        {"annotate":process_genomes,"run":process_genomes,"detect":detect,"train":train,"check":check}[args.command](args)
    except Exception as e:
        print("TEADS error: "+str(e),file=sys.stderr)
        raise SystemExit(1)

if __name__=="__main__": main()
