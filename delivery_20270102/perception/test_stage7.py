import unittest,time,socket
from stage7 import *
class TransportTest(unittest.TestCase):
 def setUp(self):
  self.now=time.time_ns(); self.s,self.t,self.h,_=step(EvidenceGrid(),Tracker(),0,self.now)
 def test_roundtrip(self):
  s,t,h=decode(encode(self.s,self.t,self.h)[4:],self.now); np.testing.assert_array_equal(s['occupancy'],self.s['occupancy']); self.assertFalse(s['valid'])
 def test_stale(self):
  with self.assertRaises(AssertionError): decode(encode(self.s,self.t,self.h)[4:],self.now+301000000)
 def test_mixed(self):
  self.t['sequence']+=1
  with self.assertRaises(ValueError): encode(self.s,self.t,self.h)
 def test_truncated(self):
  with self.assertRaises(ValueError): decode(encode(self.s,self.t,self.h)[4:-1],self.now)
 def test_disconnect(self):
  a,b=socket.socketpair(); b.close()
  with a,self.assertRaises(EOFError): exact(a,4)
