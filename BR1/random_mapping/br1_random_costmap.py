import argparse
from types import SimpleNamespace
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, Button
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Circle
from br1_mapping_replay import frame

def simulate(obstacles,pitch):
    angles=np.linspace(-np.pi,np.pi,610,endpoint=False)
    c,s=np.cos(pitch),np.sin(pitch)
    origin=np.array([c*.0009+s*.265,-.0016,-s*.0009+c*.265+.05855])
    dirs=np.column_stack([c*np.cos(angles),np.sin(angles),-s*np.cos(angles)])
    ranges=np.full(len(angles),np.inf)
    # Vertical cylinders, finite height; intersect side and top surfaces.
    for x,y,r,h in obstacles:
        delta=origin[:2]-[x,y]; a=np.sum(dirs[:,:2]**2,axis=1); b=2*(dirs[:,:2]@delta); d=b*b-4*a*(delta@delta-r*r)
        for sign in [-1,1]:
            u=(-b+sign*np.sqrt(np.maximum(d,0)))/(2*a)
            z=origin[2]+u*dirs[:,2]; ok=(d>=0)&(u>=.1)&(z>=0)&(z<=h)
            ranges=np.minimum(ranges,np.where(ok,u,np.inf))
        with np.errstate(divide='ignore',invalid='ignore'):
            u=(h-origin[2])/dirs[:,2]; xy=origin[:2]+u[:,None]*dirs[:,:2]
        ok=(u>=.1)&(np.sum((xy-[x,y])**2,axis=1)<=r*r)
        ranges=np.minimum(ranges,np.where(ok,u,np.inf))
    with np.errstate(divide='ignore'):
        ground=-origin[2]/dirs[:,2]
    ranges=np.minimum(ranges,np.where((dirs[:,2]<0)&(ground>=.1),ground,np.inf))
    scan=SimpleNamespace(angle_min=angles[0],angle_increment=angles[1]-angles[0],stamp_ns=0,time_increment=0.,range_min=.1,range_max=5.)
    return frame(scan,ranges,np.array([-1.,1.]),np.array([[0.,pitch],[0.,pitch]]),0)

def main():
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,default=42);p.add_argument('--save');args=p.parse_args();rng=np.random.default_rng(args.seed); obstacles=[]
    fig,ax=plt.subplots(1,4,figsize=(15,5));fig.subplots_adjust(bottom=.25)
    pitch=Slider(fig.add_axes([.18,.12,.55,.035]),'Pitch [deg]',-25,25,valinit=0);count=Slider(fig.add_axes([.18,.06,.55,.035]),'Count',1,15,valinit=6,valstep=1)
    def draw(_=None):
        raw,pts,hit,occ,cost=simulate(obstacles,np.deg2rad(pitch.val))
        for a in ax:a.clear();a.set_aspect('equal');a.set(xlim=(-2,2),ylim=(-2,2),xlabel='x [m]',ylabel='y [m]');a.plot(0,0,'b+')
        for x,y,r,h in obstacles:ax[0].add_patch(Circle((x,y),r,color='black',alpha=.65))
        ax[0].set_title('Ground truth');ax[1].scatter(*raw.T,s=3);ax[1].set_title('Raw scan');ax[2].scatter(*pts[:,:2].T,s=2,c='gray');ax[2].scatter(*hit[:,:2].T,s=3,c='red');ax[2].set_title('Tilt corrected')
        ax[3].imshow(cost,origin='lower',extent=(-2,2,-2,2),cmap=ListedColormap(['gold','red','gray']),norm=BoundaryNorm([0,254,255,256],3));ax[3].set_title('Costmap / unknown gray');fig.canvas.draw_idle()
    def generate(_=None):
        obstacles.clear()
        for _ in range(int(count.val)):
            for attempt in range(500):
                x,y=rng.uniform(-1.7,1.7,2);r=rng.uniform(.08,.22);h=rng.uniform(.25,.65)
                if np.hypot(x,y)>r+.35 and all(np.hypot(x-a,y-b)>r+c+.04 for a,b,c,d in obstacles):obstacles.append((x,y,r,h));break
        draw()
    button=Button(fig.add_axes([.78,.06,.17,.08]),'Randomize');button.on_clicked(generate);count.on_changed(generate);pitch.on_changed(draw);generate()
    if args.save:fig.savefig(args.save,dpi=130)
    else:plt.show()
if __name__=='__main__':main()
