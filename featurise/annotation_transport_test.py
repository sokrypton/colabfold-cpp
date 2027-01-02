"""Native preparation/publication tests with reordered predicted atom rows."""
import json
from pathlib import Path
import shlex
import subprocess
import tempfile
import unittest

from folding_input_test import BINARY, CIF


def fields(text):
    tokens = shlex.split(text, comments=True)
    result, i = {}, 1
    while i < len(tokens):
        assert tokens[i] == 'loop_'
        i += 1
        columns = []
        while i < len(tokens) and tokens[i].startswith('_'):
            columns.append(tokens[i]); result[tokens[i]] = []; i += 1
        while i < len(tokens) and tokens[i] != 'loop_':
            for key in columns:
                result[key].append(tokens[i]); i += 1
    return result


def text(data):
    categories = {}
    for key, values in data.items():
        categories.setdefault(key.split('.')[0], {})[key] = values
    result = 'data_test\n'
    for category in categories.values():
        result += 'loop_\n' + '\n'.join(category) + '\n'
        result += ''.join(' '.join(shlex.quote(str(v)) for v in row) + '\n' for row in zip(*category.values()))
    return result


class AnnotationTransportTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.source = self.root / 'input.cif'
        self.native = self.root / 'native'
        self.output = self.root / 'prediction.cif'

    def run_native(self, *args, error=None):
        result = subprocess.run([str(BINARY), *map(str, args)], capture_output=True, text=True)
        if error:
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(error, result.stderr)
        else:
            self.assertEqual(result.returncode, 0, result.stderr)

    def prepare(self, data, error=None):
        self.source.write_text(text(data))
        self.run_native('prepare-input', f'--input={self.source}', f'--out={self.native}', '--family=alphafold3', error=error)

    def annotated(self):
        data = fields(CIF)
        for name, values in {
            'condition_hotspot_1_atom': ['1'] + ['0'] * 8,
            'condition_rasa-binned_1_atom': ['3'] * 9,
            'condition_hbond_1_atom': ['1', '0', '0', '2', '0', '1', '0', '0', '2'],
            'condition_index-group_1_token': ['17'] * 9,
            'condition_cath-label_1_residue': ['2.60.40.x'] * 9,
            'condition_sequence-probability-ALA_1_residue': ['0.25'] * 5 + ['nan'] * 4,
            'condition_sequence-probability-GLY_1_residue': ['0.75'] * 5 + ['nan'] * 4,
        }.items():
            data['_atom_site.' + name] = values
        data.update({'_condition_distance_2_atom.idx0': ['0'],
                     '_condition_distance_2_atom.idx1': ['8'], '_condition_distance_2_atom.val0': ['16.25']})
        return data

    def prediction(self, missing=False):
        raw = {k: list(reversed(v)) for k, v in fields(CIF).items() if k.startswith('_atom_site.')}
        raw['_atom_site.label_asym_id'] = ['A'] * 9
        for axis in 'xyz':
            key = '_atom_site.Cartn_' + axis
            raw[key] = [str(float(v) + 10) for v in raw[key]]
        if missing:
            raw = {k: v[:-1] for k, v in raw.items()}
        self.output.write_text(text(raw))
        (self.root / 'prediction_confidences.json').write_text(json.dumps(dict(
            token_chain_ids=['A', 'A'], token_res_ids=[1, 2], pae=[[1, 2], [2, 1]], atom_plddts=[50] * len(raw['_atom_site.id']))))
        (self.root / 'prediction_summary_confidences.json').write_text('{}')
        return raw

    def test_passive_annotations_do_not_change_job_and_survive_reordering(self):
        self.prepare(fields(CIF))
        plain = json.loads((self.native / 'job.json').read_text())
        source = self.annotated()
        self.prepare(source)
        self.assertEqual(json.loads((self.native / 'job.json').read_text()), plain)
        raw = self.prediction()
        self.run_native('finalize-output', f'--input={self.native / "job.json"}', f'--out={self.output}')
        actual = fields(self.output.read_text())
        for key, values in source.items():
            if key.startswith('_atom_site.condition_'):
                self.assertEqual(actual[key], list(reversed(values)), key)
        self.assertEqual(actual['_condition_distance_2_atom.idx0'], ['8'])
        self.assertEqual(actual['_condition_distance_2_atom.idx1'], ['0'])
        self.assertEqual(actual['_condition_distance_2_atom.val0'], ['16.25'])
        for axis in 'xyz':
            self.assertEqual(actual['_atom_site.Cartn_' + axis], raw['_atom_site.Cartn_' + axis])

    def test_sparse_missing_endpoint_refuses_before_writes(self):
        source = fields(CIF)
        source.update({k: v for k, v in self.annotated().items() if k.startswith('_condition_distance')})
        self.prepare(source)
        self.prediction(missing=True)
        before = self.output.read_bytes()
        self.run_native('finalize-output', f'--input={self.native / "job.json"}', f'--out={self.output}', error='Sparse annotation endpoint is absent')
        self.assertEqual(self.output.read_bytes(), before)

    def test_unknown_condition_is_still_refused(self):
        source = fields(CIF)
        source['_atom_site.condition_unknown_1_atom'] = ['1'] * 9
        self.prepare(source, error='has no encoder')

    def test_terminal_oxt_remains_unresolved_without_changing_confidence(self):
        for last, family in [('102', 'af2_multimer'), ('7', 'af2_ptm'), ('902', 'af2_multimer'),
                             ('102', 'alphafold3'), ('102', 'boltz2'), ('102', 'chai1')]:
            with self.subTest(authored_terminal=last, family=family):
                source = self.annotated()
                source['_atom_site.auth_seq_id'][5:] = [last] * 4
                if last == '902':
                    for key in ('_entity_poly.entity_id', '_struct_asym.entity_id', '_entity_poly_seq.entity_id'):
                        source[key] = ['7'] * len(source[key])
                    source['_entity_poly_seq.num'] = ['100', '200']
                    source['_atom_site.label_seq_id'] = ['100'] * 5 + ['200'] * 4
                    source['_atom_site.label_entity_id'] = ['7'] * 9
                self.prepare(source)
                raw = self.prediction()
                raw['_atom_site.auth_seq_id'][:4] = [last] * 4
                self.output.write_text(text(raw))
                args = ('finalize-output', f'--input={self.native / "job.json"}', f'--out={self.output}', f'--family={family}')
                self.run_native(*args)
                published = fields(self.output.read_text())
                confidence = {p.name: p.read_bytes() for p in self.root.glob('*confidences.json')}
                # Append an authored OXT; the predictor still emits only the nine real atoms.
                for key, values in source.items():
                    if key.startswith('_atom_site.'):
                        values.append(values[-1])
                source['_atom_site.id'][-1] = '10'
                source['_atom_site.label_atom_id'][-1] = 'OXT'
                source['_condition_distance_2_atom.idx1'] = ['9']
                self.prepare(source)
                self.prediction()
                self.output.write_text(text(raw))
                self.run_native(*args)
                actual = fields(self.output.read_text())
                oxt = actual['_atom_site.label_atom_id'].index('OXT')
                for field, expected in [('label_seq_id', '2'), ('label_entity_id', '1'),
                                        ('auth_seq_id', last), ('occupancy', '0')]:
                    self.assertEqual(actual['_atom_site.' + field][oxt], expected)
                for field in ('Cartn_x', 'Cartn_y', 'Cartn_z', 'B_iso_or_equiv'):
                    self.assertEqual(actual['_atom_site.' + field][oxt], '?')
                for key in raw:
                    self.assertEqual(actual[key][:oxt] + actual[key][oxt+1:], published[key], key)
                for key, values in source.items():
                    if key.startswith('_atom_site.condition_'):
                        expected = list(reversed(values[:9])); expected.insert(oxt, values[9])
                        self.assertEqual(actual[key], expected, key)
                self.assertEqual(actual['_condition_distance_2_atom.idx0'], ['9'])
                self.assertEqual(actual['_condition_distance_2_atom.idx1'], [str(oxt)])
                self.assertEqual(actual['_condition_distance_2_atom.val0'], ['16.25'])
                self.assertEqual({p.name: p.read_bytes() for p in self.root.glob('*confidences.json')}, confidence)

    def test_two_chain_oxt_endpoints_stay_with_their_residues(self):
        source = self.annotated()
        for key, values in source.items():
            if key.startswith('_atom_site.'):
                values.append(values[-1])
        source['_atom_site.label_atom_id'][-1] = 'OXT'
        for key, values in source.items():
            if key.startswith('_atom_site.'):
                values.extend(values[:])
        source['_atom_site.id'] = list(map(str, range(1, 21)))
        source['_atom_site.label_asym_id'][10:] = ['Y'] * 10
        source['_struct_asym.id'].append('Y')
        source['_struct_asym.entity_id'].append('1')
        source['_condition_distance_2_atom.idx0'] = ['9', '19']
        source['_condition_distance_2_atom.idx1'] = ['19', '9']
        source['_condition_distance_2_atom.val0'] = ['16.25', '16.25']
        self.prepare(source)
        raw = self.prediction()
        for values in raw.values():
            values.extend(values[:])
        raw['_atom_site.id'] = list(map(str, range(1, 19)))
        raw['_atom_site.label_asym_id'][9:] = ['B'] * 9
        self.output.write_text(text(raw))
        (self.root / 'prediction_confidences.json').write_text(json.dumps(dict(
            token_chain_ids=['A', 'A', 'B', 'B'], token_res_ids=[101, 102, 101, 102],
            pae=[[1] * 4 for _ in range(4)], atom_plddts=[50] * 18)))
        self.run_native('finalize-output', f'--input={self.native / "job.json"}',
                        f'--out={self.output}', '--family=af2_multimer')
        actual = fields(self.output.read_text())
        oxts = [i for i, name in enumerate(actual['_atom_site.label_atom_id']) if name == 'OXT']
        self.assertEqual(len(oxts), 2)
        for i in oxts:
            self.assertEqual(actual['_atom_site.label_atom_id'][i-1], 'C')
            for field in ('label_asym_id', 'label_seq_id', 'auth_seq_id', 'label_entity_id'):
                self.assertEqual(actual['_atom_site.' + field][i], actual['_atom_site.' + field][i-1])
        for key in raw:
            expected = raw[key] if key != '_atom_site.label_asym_id' else ['X'] * 9 + ['Y'] * 9
            self.assertEqual([v for i, v in enumerate(actual[key]) if i not in oxts], expected)
        self.assertEqual(actual['_condition_distance_2_atom.idx0'], list(map(str, oxts)))
        self.assertEqual(actual['_condition_distance_2_atom.idx1'], list(map(str, reversed(oxts))))
        self.assertEqual(actual['_condition_distance_2_atom.val0'], ['16.25', '16.25'])

    def test_bioemu_oxt_does_not_change_physicality_or_confidence(self):
        source = self.annotated()
        self.prepare(source)
        self.run_native('bioemu2-featurise', self.native, f'--job={self.native / "job.json"}',
                        '--physicality', *json.loads((self.native / 'featurise-flags.json').read_text()))
        raw = self.prediction()
        raw['_atom_site.label_asym_id'] = ['X'] * 9
        args = ('finalize-output', f'--input={self.native / "job.json"}',
                f'--out={self.output}', '--family=bioemu2')

        def publish():
            self.prediction()
            self.output.write_text(text(raw))
            path = self.root / 'prediction_confidences.json'
            full = json.loads(path.read_text())
            full.update(token_chain_ids=['X', 'X'], token_res_ids=[101, 102])
            path.write_text(json.dumps(full))
            self.run_native(*args)

        publish()
        sidecars = {p.name: p.read_bytes() for p in self.root.glob('prediction_*.json')}
        predicted = fields(self.output.read_text())
        for key, values in source.items():
            if key.startswith('_atom_site.'):
                values.append(values[-1])
        source['_atom_site.id'][-1] = '10'
        source['_atom_site.label_atom_id'][-1] = 'OXT'
        source['_condition_distance_2_atom.idx1'] = ['9']
        self.prepare(source)
        self.run_native('bioemu2-featurise', self.native, f'--job={self.native / "job.json"}',
                        '--physicality', *json.loads((self.native / 'featurise-flags.json').read_text()))
        publish()
        actual = fields(self.output.read_text())
        oxt = actual['_atom_site.label_atom_id'].index('OXT')
        self.assertEqual(actual['_atom_site.Cartn_x'][oxt], '?')
        self.assertEqual(actual['_condition_distance_2_atom.idx1'], [str(oxt)])
        for key in raw:
            self.assertEqual(actual[key][:oxt] + actual[key][oxt+1:], predicted[key], key)
        self.assertEqual({p.name: p.read_bytes() for p in self.root.glob('prediction_*.json')}, sidecars)

    def test_nonterminal_or_linked_oxt_still_refuses_before_writes(self):
        for kind in ('nonterminal', 'covale', 'metalc', 'shadow_single', 'shadow_double'):
            with self.subTest(kind=kind):
                source = self.annotated()
                row = 3 if kind == 'nonterminal' else 8
                added = 5 if kind == 'nonterminal' else 9
                for key, values in source.items():
                    if key.startswith('_atom_site.'):
                        values.insert(added, values[row])
                source['_atom_site.id'][added] = '10'
                source['_atom_site.label_atom_id'][added] = 'OXT'
                source['_condition_distance_2_atom.idx1'] = [str(added)]
                self.prepare(source)
                if kind in ('covale', 'metalc'):
                    path = self.native / 'job.json'
                    job = json.loads(path.read_text())
                    job['bondedAtomPairs'].append([['X', 2, 'OXT'], ['X', 1, 'N']])
                    job['bondedAtomTypes'].append(kind)
                    job['bondedAtomOrders'].append('sing')
                    path.write_text(json.dumps(job))
                if kind.startswith('shadow_'):
                    source.update({'_chem_comp_bond.comp_id': ['GLY'],
                                   '_chem_comp_bond.atom_id_1': ['OXT'],
                                   '_chem_comp_bond.atom_id_2': ['CA' if kind == 'shadow_single' else 'C'],
                                   '_chem_comp_bond.value_order': ['SING' if kind == 'shadow_single' else 'DOUB']})
                    (self.native / 'annotation_source.cif').write_text(text(source))
                self.prediction()
                before = {p.name: p.read_bytes() for p in self.root.glob('prediction*')}
                self.run_native('finalize-output', f'--input={self.native / "job.json"}',
                                f'--out={self.output}', '--family=af2_ptm',
                                error='Annotated source atom is absent')
                self.assertEqual({p.name: p.read_bytes() for p in self.root.glob('prediction*')}, before)

    def test_esmfold2_preserves_authored_token_res_ids(self):
        # cf-ef2 writes authored residueNumbering directly into token_res_ids (colabfold-cuda #1111).
        # Finalization must preserve them without re-indexing through modelResidueNumbering.
        for family in ('esmfold2', 'esmfold2_fast', 'esmfold2_1', 'esmfold2_1_fast',
                       'esmfold2_lm600m', 'esmfold2_lm300m'):
            for authored in ([101, 102], [2, 1]):
                with self.subTest(family=family, authored=authored):
                    source = fields(CIF)
                    source['_atom_site.auth_seq_id'] = [str(authored[0])] * 5 + [str(authored[1])] * 4
                    self.source.write_text(text(source))
                    self.run_native('prepare-input', f'--input={self.source}',
                                    f'--out={self.native}', f'--family={family}')
                    raw = self.prediction()
                    raw['_atom_site.auth_seq_id'] = [str(authored[1])] * 4 + [str(authored[0])] * 5
                    self.output.write_text(text(raw))
                    conf_path = self.root / 'prediction_confidences.json'
                    conf = json.loads(conf_path.read_text())
                    conf['token_res_ids'] = authored
                    conf_path.write_text(json.dumps(conf))
                    self.run_native('finalize-output', f'--input={self.native / "job.json"}',
                                    f'--out={self.output}', f'--family={family}')
                    published = json.loads(conf_path.read_text())
                    self.assertEqual(published['token_chain_ids'], ['X', 'X'])
                    self.assertEqual(published['token_res_ids'], authored)


if __name__ == '__main__':
    unittest.main()
