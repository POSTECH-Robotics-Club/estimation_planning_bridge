"""Example receiver and command sender. Default is STOP, not an MPPI implementation."""
import argparse, json, socket, math

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--v',type=float,default=0.)
    p.add_argument('--omega',type=float,default=0.)
    args=p.parse_args()
    if not (math.isfinite(args.v) and math.isfinite(args.omega)):
        p.error('finite commands required')
    with socket.socket(socket.AF_INET,socket.SOCK_DGRAM) as sock:
        sock.bind(('127.0.0.1',15001)); sock.settimeout(.3)
        epoch=None; last=-1; next_cmd=0; seq=0
        while True:
            try: raw,_=sock.recvfrom(65535)
            except socket.timeout: continue
            m=json.loads(raw)
            if m.get('schema_version')!=1 or m.get('frame_id')!='odom' or m.get('clock')!='mujoco_sim': continue
            if epoch!=m['frame_epoch']:
                epoch=m['frame_epoch']; last=-1; next_cmd=0; seq=0
            if m['sequence']<=last: continue
            last=m['sequence']
            if not m['valid']: continue
            stamp=m['stamp_ns']
            if stamp<next_cmd: continue
            x=m['mppi_state']
            if len(x)!=5 or not all(math.isfinite(a) for a in x): continue
            # Replace these two values with your MPPI planner output, after grid/track safety checks.
            v,w=args.v,args.omega
            cmd=dict(schema_version=1,frame_epoch=epoch,sequence=seq,stamp_ns=stamp,v_cmd=v,omega_cmd=w)
            sock.sendto(json.dumps(cmd).encode(),('127.0.0.1',15002))
            print('state:',x,'command:',v,w,flush=True)
            seq+=1; next_cmd=(stamp//50_000_000+1)*50_000_000
if __name__=='__main__':
    try: main()
    except KeyboardInterrupt: pass
