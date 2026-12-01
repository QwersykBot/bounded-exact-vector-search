"""Focused API-risk checks only; no timing benchmarks. SPDX-License-Identifier: MIT"""
import ctypes
from pathlib import Path
import subprocess
import sys
import threading
import unittest
from unittest import mock
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import exact_vector
import platform_support
from exact_vector import ExactIndex

def fixture():
    rng=np.random.default_rng(123)
    x=(rng.normal(size=(31,17))*0.1).astype(np.float32)
    x[3]=x[2];x[0]=0
    return x,x[[0,2,7]].copy()

def canonical(x,q,k):
    ids=[];dist=[]
    for query in q:
        pairs=[]
        for i,row in enumerate(x):
            total=0.0
            for a,b in zip(row,query):
                v=float(a)-float(b);total+=v*v
            pairs.append((total,i))
        selected=sorted(pairs)[:k]
        dist.append([d for d,i in selected]);ids.append([i for d,i in selected])
    return np.array(dist),np.array(ids)

class RuntimeChecks(unittest.TestCase):
    def test_canonical_output_and_caller_mutation(self):
        x,q=fixture();expected=canonical(x,q,5)
        with ExactIndex(x) as index:
            x[:]=np.nan  # caller no longer owns the memory used by native bounds
            distances,ids,_=index.search(q,5)
            np.testing.assert_array_equal(distances,expected[0]);np.testing.assert_array_equal(ids,expected[1])
            self.assertEqual(index.storage['constructor_copy_bytes'],31*17*4)
        self.assertTrue(index.closed)

    def test_noncontiguous_inputs_and_queries(self):
        x,q=fixture();x=x[:,::-1];q=q[:,::-1]
        self.assertFalse(x.flags.c_contiguous)
        with ExactIndex(x) as index:
            actual=index.search(q,4);expected=canonical(x,q,4)
            np.testing.assert_array_equal(actual[0],expected[0]);np.testing.assert_array_equal(actual[1],expected[1])

    def test_invalid_database_shape_and_type(self):
        for value in ([],np.zeros((2,3),dtype=np.float64),np.zeros((2,3),dtype=np.int32)):
            with self.subTest(value_type=type(value)),self.assertRaises(TypeError):ExactIndex(value)
        for value in (np.zeros(3,dtype=np.float32),np.zeros((0,3),dtype=np.float32),np.zeros((2,0),dtype=np.float32),np.zeros((1,4097),dtype=np.float32)):
            with self.subTest(shape=value.shape),self.assertRaises(ValueError):ExactIndex(value)

    def test_query_shape_type_k_and_domain(self):
        x,q=fixture()
        with ExactIndex(x) as index:
            for bad in (q[0],q[:,:-1],q[:0],q.reshape(1,3,17)):
                with self.subTest(shape=bad.shape),self.assertRaises(ValueError):index.search(bad,3)
            with self.assertRaises(TypeError):index.search(q.astype(np.float64),3)
            for k in (True,False,1.5,'3'):
                with self.subTest(k=k),self.assertRaises(TypeError):index.search(q,k)
            for k in (0,-1,len(x)+1):
                with self.subTest(k=k),self.assertRaises(ValueError):index.search(q,k)
            for value in (np.nan,np.inf,3.0):
                bad=q.copy();bad[0,0]=value
                with self.subTest(value=value),self.assertRaises(RuntimeError):index.search(bad,3)
            self.assertEqual(index.search(q,np.int64(3))[1].shape,(3,3))

    def test_close_context_and_after_close(self):
        x,q=fixture();index=ExactIndex(x);index.close();index.close()
        with self.assertRaises(RuntimeError):index.search(q,3)
        with self.assertRaises(RuntimeError):index.__enter__()
        with self.assertRaises(RuntimeError):_ = index.storage
        other=None
        with self.assertRaisesRegex(ValueError,'body error'):
            with ExactIndex(x) as other:raise ValueError('body error')
        self.assertTrue(other.closed)

    def test_arithmetic_environment_rechecked_after_construction(self):
        x,q=fixture();system=ctypes.CDLL(None)
        system.fegetround.argtypes=[];system.fegetround.restype=ctypes.c_int
        system.fesetround.argtypes=[ctypes.c_int];system.fesetround.restype=ctypes.c_int
        previous=system.fegetround()
        with ExactIndex(x) as index:
            try:
                self.assertEqual(system.fesetround(0x800),0)  # FE_UPWARD on supported Linux x86-64
                with self.assertRaisesRegex(RuntimeError,'arithmetic environment'):index.search(q,3)
                with self.assertRaisesRegex(RuntimeError,'arithmetic environment'):ExactIndex(x)
            finally:system.fesetround(previous)
            self.assertEqual(index.search(q,3)[1].shape,(3,3))

    def test_unsupported_isa_fails_before_native(self):
        with mock.patch.object(platform_support,'_cached_affinity',None),mock.patch.object(platform_support.os,'sched_getaffinity',return_value={0}),mock.patch.object(platform_support,'_read_cpu_flags',return_value={0:frozenset()}):
            with self.assertRaisesRegex(RuntimeError,'AVX512'):platform_support.check_platform()

    def test_close_is_serialized_with_search(self):
        x,q=fixture();index=ExactIndex(x);entered=threading.Event();release=threading.Event();closed=threading.Event();errors=[]
        real_scan=index._lib.scan_search
        def held_scan(*args):
            entered.set()
            if not release.wait(5):raise RuntimeError('test synchronization timeout')
            return real_scan(*args)
        def run_search():
            try:index.search(q,3)
            except BaseException as exc:errors.append(exc)
        with mock.patch.object(index._lib,'scan_search',side_effect=held_scan):
            searcher=threading.Thread(target=run_search);searcher.start();self.assertTrue(entered.wait(5))
            closer=threading.Thread(target=lambda:(index.close(),closed.set()));closer.start()
            self.assertFalse(closed.wait(0.02));release.set();searcher.join(5);closer.join(5)
        self.assertFalse(searcher.is_alive());self.assertFalse(closer.is_alive());self.assertEqual(errors,[]);self.assertTrue(index.closed)

    def test_failed_build_releases_native_allocations(self):
        subprocess.run([sys.executable,'build.py','--failure-test-only'],cwd=ROOT,check=True)
        subprocess.run(['build/test_failed_build'],cwd=ROOT,check=True)

if __name__=='__main__':unittest.main()
