## TEADS — TE Anomaly Detection System
# Introduction
The Transposable Element Anomaly Distribution Detection System (TEADS) proposes a novel genome assembly error detection pipeline. It is grounded in biological principles—specifically, the fact that LTR retrotransposons in plants tend to be enriched near chromosome centromeres—to identify severe assembly errors that are otherwise difficult to detect through manual curation or standard sequencing QC. The method targets large-scale structural assembly errors and is particularly suited for assembly error detection in the absence of a reference genome. It also supports batch detection of assembly errors across multiple genomes.

This program provides intuitive visualization of results. Users can also train their own models using custom-annotated training sets by adjusting training parameters, enabling fully self-supervised training and detection.

# Overview
TEADS employs a hybrid detection strategy that integrates deep learning-based reconstruction error analysis with statistical pattern recognition. The system classifies results into three tiers: normal, suspicious, and anomalous. Through built-in visualization tools, it generates TE density distribution plots and detailed statistical reports.

<!-- 这是一张图片，ocr 内容为： -->
![](https://cdn.nlark.com/yuque/0/2026/png/54929366/1782720796303-45948eaa-2bba-449d-acf3-eba0428184f0.png)


# Usage
## 1. Installation

TEADS **0.1.0** is available for **Linux** from the author's Conda channel.
The package includes a pretrained model. 

```bash
conda create -n teads --override-channels -c conda-forge -c bioconda -c shenhe123 teads=0.1.0 -y
conda activate teads
teads check
```

For development or installation from source:

```bash
git clone https://github.com/shenhe996/TEADS.git
cd TEADS
conda env create -f environment.yml
conda activate teads
python -m pip install . --no-deps --no-build-isolation
```


## 2. Running TEADS

TEADS uses five commands; the previous `--mode`, `--train-dir`, and `--test-dir`
interface has been replaced.

| Command | Function |
| --- | --- |
| `annotate` | Annotate LTR elements from a FASTA file or directory and generate distribution profiles and plots. |
| `detect` | Detect chromosome anomalies from a TXT file or directory using a trained model. |
| `train` | Train a new model using a directory of distribution TXT files. |
| `run` | Run the complete workflow from a FASTA file or directory to chromosome anomaly detection. |
| `check` | Check dependencies, the model path, and masking configuration. |

For `detect`, place the TXT file/directory directly after the command. For `train`,
place the directory containing training TXT files directly after the command.
These paths do not require an `--input` flag. `detect`, `run` use the bundled model
unless `--model` is specified.

### Parameters

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `--genome` | path | required for a new annotation run | FASTA file or directory for `annotate`/`run`. |
| `--outdir` | path | `teads_output` | Output directory. |
| `--threads` | int | `20` | Annotation threads per genome or PyTorch CPU threads for detection. |
| `--jobs` | int | `1` | Concurrent genomes for directory input to `annotate`/`run`. |
| `--resume` | flag | off | Resume verified workflow stages for `annotate`/`run`; not model training. |
| `--model` | path | bundled model | Trusted checkpoint for `detect`/`run`/`check`. |
| `--min-length` | int | `10000000` | Minimum scaffold length in bp for training/detection. |
| `--batch-size` | int | `16` | Scaffolds per training batch (`train`). |
| `--epochs` | int | `100` | Training epochs (`train`). |
| `--lr` | float | `0.0001` | Learning rate (`train`). |
| `--z-threshold` | float | `4.5` | Outlier detection Z-score threshold (`detect`/`run`). |
| `--cnn-doubt-percentile` | float | `85` | Validation-error percentile used to save the doubt threshold (`train` only). |
| `--cnn-anomaly-percentile` | float | `90` | Validation-error percentile used to save the anomaly threshold (`train` only). |

Detection uses the CNN thresholds saved in the model; CNN percentile arguments
are not detection-time overrides. See `teads COMMAND --help` for applicable options.

### Directory Input and Resume

Directory input scans immediate FASTA files (`.fa`, `.fasta`, `.fna`, `.fsa_nt`),
sorts them by filename and creates a fixed `samples.tsv` with numbered folders.
Subsequent runs use the same manifest and do not append newly added genomes.
`--jobs` controls sample concurrency and `--threads` controls annotation threads
per sample; plan CPU resources using `jobs x threads`, with sufficient memory.

`annotate` ends after annotation, TXT and plotting; `run` additionally performs
detection for each sample. `--resume` checks input/output hashes and skips completed
stages. Failed external stages restart; internal tool checkpoints are not guaranteed.
A directory resume can omit `--genome` and use the existing output manifest.
Interrupted training always starts over. Do not delete an output directory while
its processes are running.

### Examples

```bash
teads run --genome genome.fa --outdir results --threads 20
teads check
```

## 3. Output Files

For a single genome, annotation outputs are written directly under `--outdir`.
Directory input places the same layout inside each numbered sample folder.

```text
samples.tsv                      # Directory-input runs only, at batch root
batch_status.tsv                 # Per-sample success/failure, at batch root
001/                             # Numbered sample folder for directory input
  normalized.fa                  # FASTA with short sequence IDs
  id_mapping.tsv                 # short_id and original_id
  annotation/                    # GFF and annotation-tool intermediates
  distribution.txt               # Fixed-format TE density profile
  distribution.png               # TE distribution plot
  ORIGINAL_GENOME_FILENAME.log    # Detailed workflow log
  state.json                     # Stage completion and hash records
  detection/                     # run command only
    te_anomaly_results.csv
    anomalous_scaffolds.csv       # Created when anomalous scaffolds exist
    anomaly_plots/
      anomaly_all_scaffolds.pdf   # Created when non-normal scaffolds are plotted
    detection.json
    conclusion.txt
```

There is no duplicate `profile/` output directory. Original FASTA files are not
modified. Detection tables and plots restore original sequence IDs; for standalone
single-TXT detection, an adjacent `id_mapping.tsv` is detected automatically.

Standalone `detect` writes detection outputs directly to its `--outdir`, with a
TXT-named log. Training writes `best_anomaly_model.pth` and `training_curve.png`
to its output directory. Detailed annotation and detection output is logged;
the terminal prints the conclusion or a brief error. `check` prints dependency checks.

### Conclusion

A chromosome requires urgent inspection if `Pattern_Score == 1` or its `Reason`
is `Both pattern and CNN detected anomaly`. If other chromosomes have an
`anomaly` or `doubt` classification, the conclusion additionally recommends
reviewing chromosome metrics. If there are flagged but no urgent chromosomes,
the conclusion reports that distinction. If none are flagged, it reports:
`Congratulations! The genome passed the TEADS checks.` This statement refers to
TEADS criteria, not a guarantee that the assembly is error-free. Directory-run
conclusions include the original genome filename.

### Result Columns
**te_anomaly_results.csv:**

| Column | Description | Values |
| --- | --- | --- |
| `Scaffold` | Scaffold name | scaffold_1 |
| `CNN_Score` | Reconstruction error from autoencoder | 0.0 - 1.0+ |
| `Pattern_Score` | Distribution pattern anomaly score | 0.0 - 1.0 |
| `Pattern_Type` | Detected pattern type | valley_pattern_anomaly, normal_peak_pattern, etc. |
| `Pattern_Status` | Pattern-based classification | normal, doubt, anomaly |
| `CNN_Status` | CNN-based classification | normal, doubt, anomaly |
| `Has_Outliers` | Whether scaffold has outlier windows | True/False |
| `Final_Status` | Combined final classification | **normal**, **doubt**, **anomaly** |
| `Reason` | Explanation for classification | Contains 3 delta-TE outliers |
| `Source_File` | Original input file | species1_TE_distribution.txt |


### Interpreting the Results
In principle, both "anomaly" and "doubt" classifications warrant closer attention from the user. If a scaffold is flagged with the reason "Both pattern and CNN detected anomaly," it generally corresponds to what we consider a true LTR misdistribution pattern—indicating the presence of a large-scale assembly error on that chromosome, unless the underlying distribution genuinely conforms to such a pattern by nature. Because LTR distributions are inherently diverse, a high CNN score alone or a high pattern score alone does not rule out the possibility of a false positive. However, if manual inspection confirms that the LTR distribution pattern matches a known error type, this strongly indicates that the chromosome does contain an assembly error. Remaining ambiguous cases should be evaluated by integrating alignment against a reference genome and Hi-C signal. The presence of discrete outlier points strongly suggests a breakpoint or an anomalously distributed segment; users may also adjust the detection threshold themselves (default: 4.5).

# License

Copyright (c) 2026 Xu XiaoMeng, Huazhong Agricultural University (华中农业大学).

TEADS is distributed under **TEADS Noncommercial License 1.0**. Noncommercial
use, modification and redistribution are permitted with the copyright and license
notices retained; commercial use requires separate prior written permission.
See [LICENSE](LICENSE) for the complete terms. Third-party dependencies retain
their respective licenses.

# Contact
If you have any questions, please feel free to reach out: 2024302010202@webmail.hzau.edu.cn

