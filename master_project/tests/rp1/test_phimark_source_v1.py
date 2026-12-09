"""Synthetic protocol tests against the pinned Java source, not K1 trials."""
import copy
import hashlib
import inspect
import json
from pathlib import Path
import sys
import unittest
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'scripts/rp1')]
from src.watermark.benchmark import phimark_source_v1 as phi
import k1_phimark_adapter_v1 as adapter
from benchmark_contract_v1 import score_information_bits, require_admission


class PhiMarkSource(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.x=np.array([[i/8-2,(-1)**i*(i+.125),i%4] for i in range(19)],dtype=np.float64)
        cls.columns=['negative_decimal','signed','repeated']
        cls.params=[dict(column=c,m=m,e=e) for c,m,e in zip(cls.columns,[3,7,2],[1,2,3])]
        cls.payload=b'\xa5\x19\x00\xfe';cls.bits=np.unpackbits(np.frombuffer(cls.payload,np.uint8))
        cls.k1='fixed-synthetic-key1';cls.k2='fixed-synthetic-key2'
        cls.side,cls.diag=phi.register(cls.x,cls.columns,cls.k1,cls.k2,cls.bits,cls.params)

    def oracle(self,x,columns,side,operation='extract'):
        attrs=[a for a in side['attributes'] if a['column'] in columns]
        ordered=[a['column'] for a in attrs]
        strings=phi.canonical_table(x,columns,allow_empty=True)
        request=dict(operation=operation,columns=[strings[columns.index(c)] for c in ordered],
                     parameters=[[a['m'],a['e']] for a in attrs],key1=self.k1,key2=self.k2,length=len(self.bits))
        if operation=='register':request['message']=''.join(map(str,self.bits))
        else:request['codes']=[''.join(map(str,np.unpackbits(np.frombuffer(bytes.fromhex(c),np.uint8))))
                               for a in attrs for c in a['codes_hex']]
        return phi.java_bridge(request)

    def test_native_hash_including_unicode_and_unpadded_bytes(self):
        strings=['abc','0','-0.125','数据-key','PhiMark-test']
        native=phi.java_bridge(dict(operation='hash',values=strings))['hashes']
        self.assertEqual([str(phi.source_hash(s)) for s in strings],native)
        self.assertNotEqual(phi.source_hash('abc'),int(hashlib.md5(b'abc').hexdigest(),16))

    def test_partition_registration_matches_unmodified_java(self):
        result=self.oracle(self.x,self.columns,self.side,'register')
        actual=[''.join(map(str,np.unpackbits(np.frombuffer(bytes.fromhex(c),np.uint8)))) for a in self.side['attributes'] for c in a['codes_hex']]
        self.assertEqual(actual,result['codes'])
        self.assertEqual([[len(g) for g in groups] for groups in result['groups']],
                         [d['partition_counts'] for d in self.diag['attributes']])

    def test_saved_certificate_and_independent_extraction(self):
        side=json.loads(json.dumps(self.side))
        out=phi.extract(self.x,self.columns,self.k1,self.k2,side)
        self.assertEqual(''.join(map(str,out['bits'])),self.oracle(self.x,self.columns,side)['bits'])
        self.assertEqual(score_information_bits(out['bits'],self.payload)['ber'],0)
        self.assertEqual(list(inspect.signature(phi.extract).parameters),['values','columns','key1','key2','certificate'])
        self.assertNotEqual(score_information_bits(out['bits'],b'\x00'*4)['ber'],0)
        self.assertEqual(set(side),{'method','source_commit','encoding','information_bits','attributes'})

    def test_changed_input_matches_java_without_truth(self):
        received=self.x.copy();received[::3,0]+=.5;received[1::4,1]*=-1
        out=phi.extract(received,self.columns,self.k1,self.k2,self.side)
        self.assertEqual(''.join(map(str,out['bits'])),self.oracle(received,self.columns,self.side)['bits'])

    def test_row_and_column_order(self):
        out=phi.extract(self.x[::-1,::-1],self.columns[::-1],self.k1,self.k2,self.side)
        self.assertEqual(out['bits'],self.bits.tolist())

    def test_missing_column_preserves_remaining_mapping(self):
        original=copy.deepcopy(self.side)
        out=phi.extract(self.x[:,[0,2]],['negative_decimal','repeated'],self.k1,self.k2,self.side)
        self.assertEqual(''.join(map(str,out['bits'])),self.oracle(self.x[:,[0,2]],['negative_decimal','repeated'],self.side)['bits'])
        self.assertEqual(self.side,original)
        self.assertEqual(out['diagnostics']['missing_columns'],['signed'])

    def test_all_columns_missing_keeps_native_tie_result(self):
        x=np.empty((len(self.x),0));out=phi.extract(x,[],self.k1,self.k2,self.side)
        self.assertEqual(out['bits'],[1]*32)
        self.assertEqual(''.join(map(str,out['bits'])),self.oracle(x,[],self.side)['bits'])

    def test_empty_partition_is_retained_and_diagnosed(self):
        side,diag=phi.register(np.array([[1.]]),['A'],self.k1,self.k2,self.bits,[dict(column='A',m=9,e=1)])
        counts=diag['attributes'][0]['partition_counts']
        self.assertEqual(sum(c==0 for c in counts),8)
        for c,code in zip(counts,side['attributes'][0]['codes_hex']):
            if c==0:self.assertEqual(code,self.payload.hex())

    def test_numeric_format_and_input_rejection(self):
        self.assertEqual(phi.canonical_table(np.array([[-0.,1.],[-1.25,1.]]),['A','B']),[['0','-1.25'],['1','1']])
        for x in (np.array([[np.nan]]),np.array([[np.inf]]),np.array([[2**53+1]],dtype=np.int64)):
            with self.assertRaises(ValueError):phi.canonical_table(x,['A'])
        with self.assertRaises(ValueError):phi.canonical_table(self.x,['A','A','B'])

    def test_truth_field_and_bad_certificate_rejected(self):
        side=copy.deepcopy(self.side);side['Watermark']=self.bits.tolist()
        with self.assertRaises(ValueError):phi.extract(self.x,self.columns,self.k1,self.k2,side)
        side=copy.deepcopy(self.side);side['attributes'][0]['codes_hex'][0]='01'
        with self.assertRaises(ValueError):phi.extract(self.x,self.columns,self.k1,self.k2,side)

    def test_native_ranges_and_no_message_padding(self):
        for m,e in [(1000,1),(1,100),(0,1),(1,0)]:
            with self.assertRaises(ValueError):phi.partition_masks(['1'],m,e,32,self.k1,self.k2)
        with self.assertRaises(ValueError):phi.register(self.x,self.columns,self.k1,self.k2,[1]*31,self.params)

    def test_k1_input_unchanged_and_32_bit_contract(self):
        key=hashlib.sha256(b'unit-fixture').digest();before=self.x.tobytes()
        out,side,diag=adapter.register(self.x,self.columns,key,self.payload,self.params)
        self.assertEqual(before,self.x.tobytes());self.assertEqual(before,out.tobytes())
        self.assertEqual(adapter.extract(out,self.columns,key,side)['bits'],self.bits.tolist())
        self.assertEqual(diag['modified_cells'],0)
        with self.assertRaises(ValueError):adapter.register(self.x,self.columns,key,b'x'*8,self.params)

    def test_existing_ber_contract_counts_erasures(self):
        bits=self.bits.astype(int);bits[0]=-1;bits[1]=1-bits[1]
        score=score_information_bits(bits,self.payload)
        self.assertEqual((score['errors'],score['information_bits'],score['ber']),(2,32,2/32))

    def test_dataset_entry_remains_blocked(self):
        with self.assertRaises(ValueError):require_admission(phi.METHOD,'dry_bean','S1')


if __name__=='__main__':unittest.main()
