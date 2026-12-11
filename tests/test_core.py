import argparse
import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from teads.cli import normalize, fingerprint, batch

class CoreTests(unittest.TestCase):
    def test_normalize_preserves_source_and_map(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d); source=p/"source.fa"
            source.write_text(">very_long_original_id description\nACGT\n>other\nAC\n")
            before=fingerprint(source)
            normalize(source,p/"out.fa",p/"map.tsv")
            self.assertEqual(before,fingerprint(source))
            self.assertEqual((p/"out.fa").read_text(),">s1\nACGT\n>s2\nAC\n")
            with open(p/"map.tsv") as f:
                rows=list(csv.DictReader(f,delimiter="\t"))
            self.assertEqual(rows[0]["original_id"],"very_long_original_id")
    def test_duplicate_ids_fail(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d); (p/"a.fa").write_text(">a\nAC\n>a\nTT\n")
            with self.assertRaises(ValueError): normalize(p/"a.fa",p/"b.fa",p/"m.tsv")

if __name__ == "__main__": unittest.main()
