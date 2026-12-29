import argparse
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from matplotlib.widgets import Slider, Button
from matplotlib.colors import ListedColormap, BoundaryNorm
from scipy.ndimage import distance_transform_edt
from br1_random_costmap import simulate

RES=.02; N=600; HALF=6.; R=.2465
class World:
    def __init__(self,seed=42,count=15):
        self.rng=np.random.default_rng(seed); self.reset(count)
    def reset(self,count=15):
        self.pose=np.zeros(3); self.path=[self.pose[:2].copy()]; self.grid=np.full((N,N),-1,np.int8); self.obstacles=[]
        for _ in range(count):
            for _ in range(500):
                x,y=self.rng.uniform(-4.5,4.5,2); r=self.rng.uniform(.1,.35); h=self.rng.uniform(.25,.65)
                if np.hypot(x,y)>r+.6 and all(np.hypot(x-a,y-b)>r+c+.1 for a,b,c,d in self.obstacles):
                    self.obstacles.append((x,y,r,h));break
    def move(self,v,w,dt):
        x,y,a=self.pose; b=a+w*dt; q=np.array([x+v*dt*np.cos((a+b)/2),y+v*dt*np.sin((a+b)/2)])
        blocked=np.any(np.abs(q)>4.7) or any(np.linalg.norm(q-[i,j])<r+R for i,j,r,h in self.obstacles)
        if not blocked:self.pose[:2]=q
        self.pose[2]=(b+np.pi)%(2*np.pi)-np.pi; self.path.append(self.pose[:2].copy());return blocked
    def scan(self,pitch):
        x,y,a=self.pose;c,s=np.cos(a),np.sin(a); rot=np.array([[c,-s],[s,c]])
        obs=[(*((np.array([i,j])-[x,y])@rot),r,h) for i,j,r,h in self.obstacles]
        raw,pts,hit,_,_=simulate(obs,pitch)
        origin=np.array([np.cos(pitch)*.0009+np.sin(pitch)*.265,-.0016])@rot.T+[x,y]
        ends=pts[:,:2]@rot.T+[x,y]; hits=(pts[:,2]>=.04)&(pts[:,2]<=.4)
        # Only clear along observed rays within the obstacle-height band.
        oz=-np.sin(pitch)*.0009+np.cos(pitch)*.265+.05855
        occupied=[]
        for end,z,is_hit in zip(ends,pts[:,2],hits):
            d=end-origin; n=max(1,int(np.ceil(np.linalg.norm(d)/(.5*RES)))); t=np.arange(n)/n
            xy=origin+t[:,None]*d; heights=oz+t*(z-oz); ij=np.floor((xy+HALF)/RES).astype(int)
            ok=((ij>=0)&(ij<N)).all(axis=1)&(heights>=.04)&(heights<=.4)
            ij=ij[ok]; self.grid[ij[:,1],ij[:,0]]=0
            if is_hit:
                ij=np.floor((end+HALF)/RES).astype(int)
                if ((ij>=0)&(ij<N)).all():occupied.append(ij)
        if occupied:
            ij=np.array(occupied);self.grid[ij[:,1],ij[:,0]]=100
        # Grid-aligned rolling crop; halo preserves inflation from outside crop.
        ix,iy=np.floor((self.pose[:2]+HALF)/RES).astype(int); pad=21; size=200+2*pad
        padded=np.pad(self.grid,pad+100,constant_values=-1); off=pad+100
        g=padded[iy-100-pad+off:iy-100-pad+off+size,ix-100-pad+off:ix-100-pad+off+size]
        cost=np.where(g==0,0,255).astype(np.uint8)
        if np.any(g==100):
            dist=distance_transform_edt(g!=100)*RES; cost[dist<=R]=254; m=(dist>R)&(dist<=.4);cost[m]=np.maximum(1,np.rint(253*np.exp(-10*(dist[m]-R)))).astype(np.uint8)
        extent=(ix*RES-HALF-2,ix*RES-HALF+2,iy*RES-HALF-2,iy*RES-HALF+2)
        return raw,pts,hit,g[pad:-pad,pad:-pad],cost[pad:-pad,pad:-pad],extent

def main():
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,default=42);p.add_argument('--save');args=p.parse_args();world=World(args.seed)
    fig,ax=plt.subplots(2,3,figsize=(15,9));fig.subplots_adjust(bottom=.16,hspace=.35);ax=ax.ravel();keys=set()
    pitch=Slider(fig.add_axes([.17,.08,.45,.03]),'Pitch [deg]',-25,25,valinit=0); speed=Slider(fig.add_axes([.17,.035,.45,.03]),'Speed [m/s]',.05,.6,valinit=.25)
    def draw(blocked=False):
        raw,pts,hit,occ,cost,extent=world.scan(np.deg2rad(pitch.val));x,y,a=world.pose
        for b in ax:b.clear();b.set_aspect('equal');b.set_xlabel('x [m]');b.set_ylabel('y [m]')
        ax[0].set(xlim=(-5,5),ylim=(-5,5),title='World / ground truth');
        for i,j,r,h in world.obstacles:ax[0].add_patch(Circle((i,j),r,color='black'))
        path=np.array(world.path);ax[0].plot(*path.T,color='blue');ax[0].add_patch(Circle((x,y),R,fill=False,color='blue'));ax[0].arrow(x,y,.35*np.cos(a),.35*np.sin(a),color='blue',head_width=.12)
        for b,title in [(ax[1],'Raw scan'),(ax[2],'Tilt corrected')]:b.set(xlim=(-2,2),ylim=(-2,2),title=title);b.plot(0,0,'b+')
        ax[1].scatter(*raw.T,s=2);ax[2].scatter(*pts[:,:2].T,s=2,c='gray');ax[2].scatter(*hit[:,:2].T,s=3,c='red')
        cmap=ListedColormap(['gray','white','black']);norm=BoundaryNorm([-1.5,-.5,50,101],3)
        ax[3].imshow(world.grid,origin='lower',extent=(-6,6,-6,6),cmap=cmap,norm=norm);ax[3].set_title('Accumulated occupancy');ax[3].plot(*path.T,c='blue')
        ax[4].imshow(occ,origin='lower',extent=extent,cmap=cmap,norm=norm);ax[4].set_title('Rolling occupancy')
        from matplotlib import colormaps
        colors=colormaps['YlOrRd'](np.linspace(0,1,256));colors[0]=[1,1,1,1];colors[254]=[.5,0,0,1];colors[255]=[.55,.55,.55,1]
        ax[5].imshow(cost,origin='lower',extent=extent,cmap=ListedColormap(colors),vmin=0,vmax=255);ax[5].set_title('Rolling costmap')
        for b in ax[4:]:b.add_patch(Circle((x,y),R,fill=False,color='blue'));b.plot(x,y,'b+')
        fig.suptitle(f'WASD move | Space stop | x={x:.2f} y={y:.2f} yaw={np.rad2deg(a):.1f} | '+('BLOCKED' if blocked else 'simulation only'));fig.canvas.draw_idle()
    def tick():
        v=speed.val*(int('w' in keys)-int('s' in keys));w=.8*(int('a' in keys)-int('d' in keys));draw(world.move(v,w,.15))
    def press(e):
        if e.key in ('w','a','s','d'):keys.add(e.key)
        elif e.key in (' ','escape'):keys.clear()
    fig.canvas.mpl_connect('key_press_event',press);fig.canvas.mpl_connect('key_release_event',lambda e:keys.discard(e.key));fig.canvas.mpl_connect('figure_leave_event',lambda e:keys.clear())
    btn=Button(fig.add_axes([.72,.04,.17,.06]),'Randomize / reset');btn.on_clicked(lambda e:(keys.clear(),world.reset(),draw()));pitch.on_changed(lambda e:draw());draw()
    if args.save:fig.savefig(args.save,dpi=120)
    else:
        timer=fig.canvas.new_timer(interval=150);timer.add_callback(tick);timer.start();plt.show()
if __name__=='__main__':main()
