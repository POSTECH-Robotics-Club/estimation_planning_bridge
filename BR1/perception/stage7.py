"""Local TCP diagnostic transport, one atomic binary snapshot per frame."""
import argparse,json,socket,struct,time
import numpy as np
from stage3 import step,validate
from tracking_demo import EvidenceGrid,Tracker
FIELDS={'occupancy':'i1','age_ms':'<u2','observation_mask':'u1','dynamic_id':'<i4'}
SIZE=320000
LIMIT=1024*1024

def encode(s,t,h):
    validate(s,t,h,s['stamp_ns'])
    if any(a['sequence']!=s['sequence'] or a['stamp_ns']!=s['stamp_ns'] for a in (t,h)): raise ValueError('mixed snapshot')
    meta=json.dumps([{k:v for k,v in s.items() if k not in FIELDS},t,h],allow_nan=False).encode()
    body=struct.pack('!I',len(meta))+meta+b''.join(np.asarray(s[k],dtype=d).tobytes(order='C') for k,d in FIELDS.items())
    if len(body)>LIMIT: raise ValueError('oversize')
    return struct.pack('!I',len(body))+body

def decode(body,now):
    if len(body)<4: raise ValueError('short frame')
    n=struct.unpack('!I',body[:4])[0]
    if len(body)!=4+n+SIZE: raise ValueError('bad size')
    s,t,h=json.loads(body[4:4+n]); pos=4+n
    for k,d in FIELDS.items():
        count=40000*np.dtype(d).itemsize; s[k]=np.frombuffer(body[pos:pos+count],dtype=d).reshape(200,200).copy(); pos+=count
    validate(s,t,h,now)
    if any(a['sequence']!=s['sequence'] or a['stamp_ns']!=s['stamp_ns'] for a in (t,h)): raise ValueError('mixed snapshot')
    return s,t,h

def exact(sock,n):
    out=bytearray()
    while len(out)<n:
        b=sock.recv(n-len(out))
        if not b: raise EOFError('disconnected')
        out.extend(b)
    return bytes(out)

def receive(sock):
    n=struct.unpack('!I',exact(sock,4))[0]
    if not 4+SIZE<=n<=LIMIT: raise ValueError('bad frame length')
    return decode(exact(sock,n),time.time_ns())

def main():
    p=argparse.ArgumentParser(); p.add_argument('mode',choices=['send','receive']); p.add_argument('--port',type=int,default=8767); p.add_argument('--frames',type=int,default=100); p.add_argument('--hz',type=float,default=10,choices=[10,20]); a=p.parse_args()
    if a.mode=='send':
        g=EvidenceGrid(); tr=Tracker()
        with socket.socket() as server:
            server.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1); server.bind(('127.0.0.1',a.port)); server.listen(1); print('Waiting for local receiver',flush=True)
            conn,_=server.accept()
            with conn:
                conn.settimeout(.3); start=time.monotonic(); sent=0
                for k in range(a.frames):
                    stamp=time.time_ns(); s,t,h,_=step(g,tr,k,stamp-k*100000000); conn.sendall(encode(s,t,h)); sent+=1
                    time.sleep(max(0,start+(k+1)/a.hz-time.monotonic()))
                print('sent',sent,'Hz',sent/(time.monotonic()-start))
    else:
        ages=[]; last=None
        try:
            with socket.create_connection(('127.0.0.1',a.port),timeout=3) as sock:
                sock.settimeout(.3)
                for _ in range(a.frames):
                    s,t,h=receive(sock); seq=s['sequence']; epoch=s['frame_epoch']
                    if last is not None and (epoch<last[0] or (epoch==last[0] and seq<=last[1])): raise ValueError('out of order')
                    last=(epoch,seq); ages.append((time.time_ns()-s['stamp_ns'])/1e6)
        except (OSError,EOFError,ValueError,AssertionError) as e: print('REJECT / disconnected:',e)
        finally:
            print('received',len(ages),'age median/p95 ms',np.percentile(ages,[50,95]).tolist() if ages else None,'navigation valid: False')
if __name__=='__main__': main()
