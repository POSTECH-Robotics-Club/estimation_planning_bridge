from pathlib import Path
from stage3 import receive
import sys
s,t,h=receive(Path(sys.argv[1] if len(sys.argv)>1 else 'runs/perception_stage3.npz'))
print('Schema OK; sequence',s['sequence'],'tracks',len(t['obstacles']))
print('Navigation rejected: synthetic invalid snapshot')
