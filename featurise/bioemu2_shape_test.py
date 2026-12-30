"""CPU BioEmu2 job-shape regressions; LOCALFOLD_TEST_NATIVE names the common binary.

Each case compares the whole last stderr line rather than a substring: the two guards below answer
jobs that differ only in shape, so a substring of one is satisfied by another and the case would pass
with its own guard deleted.
"""
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

BINARY = Path(os.environ.get('LOCALFOLD_TEST_NATIVE', Path(__file__).with_name('featurise'))).absolute()
CHAIN = 'MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQ'
CONTACT = {'contact': {'token1': ['A', 3], 'token2': ['B', 4], 'maxDistance': 8}}
NOT_READ = ("Error: BioEmu2: a job's constraints are not read"
            ' - remove them and give the contacts with --contacts')
TWO_RESIDUES = 'Error: bondedAtomPairs[0]: A bond joins two different residues'
NO_ENCODER = 'Error: BioEmu2 has no encoder for supplied RNA MSA'
RNA = 'AGCUUAGCUAGC'


def request():
    return dict(name='t', dialect='alphafold3', version=1,
                sequences=[{'protein': dict(id='A', sequence=CHAIN)},
                           {'protein': dict(id='B', sequence=CHAIN)}])


class BioEmu2ShapeTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.binary = self.root / 'bioemu2-featurise'
        self.binary.symlink_to(BINARY)
        self.serial = 0

    def export(self, job, error=None):
        self.serial += 1
        path = self.root / str(self.serial)
        path.mkdir()
        source = path / 'job.json'
        source.write_text(json.dumps(job))
        result = subprocess.run([str(self.binary), str(path), f'--job={source}'],
                                capture_output=True, text=True)
        if error is None:
            self.assertEqual(result.returncode, 0, result.stderr)
            return sorted((f.name, f.read_bytes()) for f in path.iterdir() if f.name != 'job.json')
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(result.stderr.strip().splitlines()[-1], error)
        return None

    def test_constraints_shape(self):
        # (an object is not an array, so .a is empty: written {...} rather than [{...}] the block walked past
        #  the guard and the job was folded without the contacts it asked for)
        self.export(dict(request(), constraints=CONTACT), error=NOT_READ)
        self.export(dict(request(), constraints=[CONTACT]), error=NOT_READ)

    def test_bond_within_one_residue(self):
        # (this set tokenBonds[t*T+t], a token bonded to itself, and the fold went on. The crosslink reader
        #  refuses the same thing, as the shared job reader does for every other family)
        self.export(dict(request(), bondedAtomPairs=[[['A', 3, 'CA'], ['A', 3, 'CB']]]), error=TWO_RESIDUES)

    def test_an_alignment_on_an_rna_chain_is_refused(self):
        # (the MSA stack walks the protein chains alone: the job folded at exit 0 as if the rows were not there)
        def beside(**fields):
            return dict(request(), sequences=request()['sequences'] + [{'rna': dict(id='R', sequence=RNA, **fields)}])
        self.export(beside(unpairedMsa='>q\n' + RNA + '\n'), error=NO_ENCODER)
        self.export(beside(unpairedMsaPath='hits.a3m'), error=NO_ENCODER)
        self.assertEqual(self.export(beside()), self.export(beside(unpairedMsa='')))

    def test_a_job_without_them_is_unchanged(self):
        self.assertEqual(self.export(request()), self.export(request()))


if __name__ == '__main__':
    unittest.main()
