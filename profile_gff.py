import argparse
from pathlib import Path
from teads import profile
p=argparse.ArgumentParser(description="GFF to fixed-format TXT and distribution plot")
p.add_argument("--gff",required=True)
p.add_argument("--outdir",required=True)
a=p.parse_args()
out=Path(a.outdir).resolve(); out.mkdir(parents=True,exist_ok=True)
if not profile.process_single_gff(Path(a.gff).name,str(out),gff_path=a.gff,output_path=str(out/"distribution.txt")): raise SystemExit(1)
if not profile.generate_scatter_plot(Path(a.gff).name,str(out),txt_path=str(out/"distribution.txt"),plot_path=str(out/"distribution.png")): raise SystemExit(1)
