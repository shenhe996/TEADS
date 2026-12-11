import argparse
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from teads.cli import pipeline

class ResumeTests(unittest.TestCase):
    def test_stage_resume_and_changed_input(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d); genome=p/"a.fa"; genome.write_text(">long_original_id\nACGT\n")
            out=p/"out"
            args=argparse.Namespace(genome=str(genome),outdir=str(out),resume=False,threads=1,command="annotate")
            calls=[]
            def fake(cmd, cwd, **kwargs):
                calls.append(cmd[0]); root=Path(cwd)
                if cmd[0]=="LTR_FINDER_parallel":
                    (root/"normalized.fa.finder.combine.scn").write_text("scan")
                else:
                    (root/"normalized.fa.out.gff3").write_text("s1\tx\tLTR_retrotransposon\t1\t4\t.\t+\t.\tClassification=LTR/unknown\n")
            class Process:
                def __init__(self,cmd,**kwargs):
                    fake(cmd,**kwargs)
                    self.stdout=[]
                    self.returncode=0
                def wait(self): return 0
            with patch("teads.cli.subprocess.Popen",side_effect=Process):
                pipeline(args)
                self.assertEqual(len(calls),2)
                args.resume=True; pipeline(args)
                self.assertEqual(len(calls),2)
                genome.write_text(">changed\nAAAA\n")
                with self.assertRaises(ValueError): pipeline(args)
            self.assertTrue((out/"distribution.txt").exists())
            self.assertFalse((out/"profile").exists())

if __name__=="__main__": unittest.main()
