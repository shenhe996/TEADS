import argparse
import io
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from contextlib import redirect_stdout
from teads import cli

class CliTests(unittest.TestCase):
    def call(self,argv,target):
        with patch.object(sys,"argv",["teads"]+argv),patch.object(cli,target) as run:
            cli.main()
            return run.call_args.args[0]
    def test_single_and_directory_syntax(self):
        for command in ["annotate","run"]:
            for path in ["genome.fa","genomes/"]:
                args=self.call([command,"--genome",path,"--jobs","3","--threads","10"],"process_genomes")
                self.assertEqual(args.jobs,3)
                self.assertEqual(args.genome,path)
    def test_detect_threads(self):
        args=self.call(["detect","sample.txt","--threads","20","--z-threshold","3.5"],"detect")
        self.assertEqual(args.threads,20)
        self.assertEqual(args.z_threshold,3.5)
    def test_help_and_removed_command(self):
        output=io.StringIO()
        with patch.object(sys,"argv",["teads","--help"]),redirect_stdout(output):
            with self.assertRaises(SystemExit):cli.main()
        text=output.getvalue()
        self.assertNotIn("  batch ",text)
        self.assertNotIn("--stage",text)
        for flag in ["--genome","--jobs","--resume"]:self.assertIn(flag,text)
        with patch.object(sys,"argv",["teads","batch"]),redirect_stdout(io.StringIO()):
            with self.assertRaises(SystemExit):cli.main()
    def test_real_path_dispatch(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); genome=root/"a.fa"; genome.write_text(">chr1\nACGT\n")
            args=argparse.Namespace(genome=str(genome),outdir=str(root/"out"),resume=False)
            with patch.object(cli,"pipeline") as run:
                cli.process_genomes(args); run.assert_called_once()
            args.genome=str(root)
            with patch.object(cli,"batch") as run:
                cli.process_genomes(args); run.assert_called_once()
            args.genome=None; args.resume=True
            (root/"out").mkdir(); (root/"out/samples.tsv").write_text("sample_id\tgenome\n")
            with patch.object(cli,"batch") as run:
                cli.process_genomes(args); run.assert_called_once()

if __name__=="__main__":unittest.main()
