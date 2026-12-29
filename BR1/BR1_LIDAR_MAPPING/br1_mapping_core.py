"""BR1, flat-ground, single-scan, attitude-corrected obstacle map. No actuator I/O."""
from dataclasses import dataclass
import numpy as np
from scipy.ndimage import distance_transform_edt

@dataclass(frozen=True)
class Config:
    lidar_xyz: tuple = (0.0009, -0.0016, 0.265)
    wheel_radius_m: float = 0.05855
    yaw_deg: float = 0.
    direction: int = 1
    min_height: float = .04
    max_height: float = .40
    max_range: float = 5.
    resolution: float = .02
    width: int = 200
    height: int = 200
    robot_length: float = .30
    robot_width: float = .30
    margin: float = .05
    inflation_radius: float = .50
    decay: float = 8.
    max_imu_gap_s: float = .08
    max_tilt_deg: float = 25.
    @property
    def collision_radius(self):
        return np.hypot(self.robot_length, self.robot_width)/2+self.margin

@dataclass
class Scan:
    stamp_ns: int
    angle_min: float
    angle_increment: float
    time_increment: float
    range_min: float
    range_max: float
    ranges: np.ndarray

def rotation(roll,pitch,xyz):
    """Ry(pitch) Rx(roll): +Y rotation is forward pitch; angles in radians."""
    x,y,z=np.asarray(xyz).T
    c,s=np.cos(roll),np.sin(roll)
    y1,z1=c*y-s*z,s*y+c*z
    c,s=np.cos(pitch),np.sin(pitch)
    return np.column_stack((c*x+s*z1,y1,-s*x+c*z1))

class Attitudes:
    def __init__(self, stamp_ns, pitch, roll, valid=None):
        self.t=np.asarray(stamp_ns,dtype=np.int64)
        self.p=np.asarray(pitch,float);self.r=np.asarray(roll,float)
        self.valid=(np.ones(len(self.t),bool) if valid is None else np.asarray(valid,bool))
        if len(self.t)<2 or np.any(np.diff(self.t)<=0):
            raise ValueError('IMU timestamps must be strictly increasing')
    def at(self,t,limit):
        t=np.asarray(t,dtype=np.int64)
        k=np.clip(np.searchsorted(self.t,t,side='right')-1,0,len(self.t)-2)
        dt=self.t[k+1]-self.t[k]
        a=(t-self.t[k])/dt
        valid=(a>=0)&(a<=1)&(dt<=limit*1e9)&self.valid[k]&self.valid[k+1]
        p=self.p[k]+a*(self.p[k+1]-self.p[k])
        r=self.r[k]+a*(self.r[k+1]-self.r[k])
        return p,r,valid&np.isfinite(p)&np.isfinite(r)

def empty(c):
    sh=(c.height,c.width)
    return dict(occupancy=np.full(sh,-1,np.int8),age_ms=np.full(sh,65535,np.uint16),
                observation_mask=np.zeros(sh,np.uint8),costmap=np.full(sh,255,np.uint8),
                obstacle_cost=np.zeros(sh,np.uint8))

def process(scan, attitude, c=Config()):
    """Returns raw and corrected points, diagnostic local map only, no free carving.
    No translational/yaw deskew: use for stationary/slow bench diagnostics, not driving.
    """
    a=np.asarray(scan.ranges,float)
    idx=np.arange(len(a))
    sensor_angle=scan.angle_min+idx*scan.angle_increment
    angle=c.direction*sensor_angle+np.deg2rad(c.yaw_deg)
    mask=np.isfinite(a)&(a>=max(scan.range_min,.05))&(a<=min(scan.range_max,c.max_range))
    sensor_xy=np.column_stack((a[mask]*np.cos(sensor_angle[mask]),a[mask]*np.sin(sensor_angle[mask])))
    xyz=np.column_stack((a[mask]*np.cos(angle[mask]),a[mask]*np.sin(angle[mask]),np.zeros(mask.sum())))
    body=xyz+np.asarray(c.lidar_xyz)
    raw=body[:,:2]
    if not np.isfinite(scan.time_increment) or scan.time_increment<0 or scan.time_increment*max(0,len(a)-1)>1:
        raise ValueError('invalid scan time increment')
    times=scan.stamp_ns+np.rint(idx[mask]*scan.time_increment*1e9).astype(np.int64)
    pitch,roll,valid=attitude.at(times,c.max_imu_gap_s)
    valid &= (np.abs(pitch)<=np.deg2rad(c.max_tilt_deg)) & (np.abs(roll)<=np.deg2rad(c.max_tilt_deg))
    # Do not turn a scan with missing IMU into a seemingly complete map.
    ok=bool(len(raw)>0 and valid.all())
    pts=rotation(roll[valid],pitch[valid],body[valid])
    pts[:,2]+=c.wheel_radius_m
    band=(pts[:,2]>=c.min_height)&(pts[:,2]<=c.max_height)
    obstacle=pts[band,:2]
    ox=-c.width*c.resolution/2; oy=-c.height*c.resolution/2
    layers=empty(c)
    if ok:
        ij=np.floor((obstacle-[ox,oy])/c.resolution).astype(np.int64)
        inside=(ij[:,0]>=0)&(ij[:,0]<c.width)&(ij[:,1]>=0)&(ij[:,1]<c.height)
        i,j=ij[inside].T
        layers['occupancy'][j,i]=100
        layers['observation_mask'][j,i]=1
        layers['age_ms'][j,i]=0
        occupied=layers['occupancy']==100
        if occupied.any():
            d=np.maximum(distance_transform_edt(~occupied,sampling=c.resolution)-np.sqrt(2)*c.resolution,0)
            border=(d>c.collision_radius)&(d<c.inflation_radius)
            layers['obstacle_cost'][d<=c.collision_radius]=254
            layers['obstacle_cost'][border]=np.clip(np.ceil(253*np.exp(-c.decay*(d[border]-c.collision_radius))),1,253).astype(np.uint8)
            # unknown stays unknown; overlay can show inflation on an unknown cell.
            layers['costmap'][occupied]=254
    nearest=obstacle[np.argmin(np.linalg.norm(obstacle,axis=1))] if ok and len(obstacle) else None
    return dict(**layers,sensor_xy=sensor_xy,raw_xy=raw,corrected_xyz=pts,obstacle_xy=obstacle if ok else np.empty((0,2)),
                valid=ok,reason='OK' if ok else 'No valid ranges or missing/stale/out-of-range attitude',
                pitch_deg=float(np.rad2deg(np.median(pitch[valid]))) if valid.any() else None,
                roll_deg=float(np.rad2deg(np.median(roll[valid]))) if valid.any() else None,
                raw_count=len(raw),corrected_count=len(pts),obstacle_count=len(obstacle) if ok else 0,
                occupied_count=int((layers['occupancy']==100).sum()),
                nearest_m=float(np.linalg.norm(nearest)) if nearest is not None else None,
                nearest_xy=nearest.tolist() if nearest is not None else None,
                nearest_bearing_deg=float(np.rad2deg(np.arctan2(nearest[1],nearest[0]))) if nearest is not None else None,
                stamp_ns=scan.stamp_ns,origin_x=ox,origin_y=oy,resolution=c.resolution,
                width=c.width,height=c.height)

class FixedAttitude:
    def __init__(self,pitch,roll):
        self.p=np.deg2rad(pitch);self.r=np.deg2rad(roll)
    def at(self,t,limit):
        return np.full(len(t),self.p),np.full(len(t),self.r),np.ones(len(t),bool)

class ImuFilter:
    """Roll from gyro+gravity; pitch uses firmware corrected pitch if provided."""
    def __init__(self):
        self.t=None
    def step(self,t,ax,ay,az,gx,gy,firmware_pitch=None):
        ar=np.arctan2(ay,az);ap=np.arctan2(-ax,np.hypot(ay,az))
        norm=np.linalg.norm([ax,ay,az])
        dt=0 if self.t is None else (t-self.t)*1e-9
        if not np.isfinite([ax,ay,az,gx,gy]).all() or norm<.2:
            self.t=None
            return np.nan,np.nan,False
        if not 0<dt<=.08:
            self.p,self.r=ap,ar
            good=.8<norm<1.2
        else:
            self.p+=np.deg2rad(gy)*dt;self.r+=np.deg2rad(gx)*dt
            if .8<norm<1.2:
                w=1-np.exp(-dt/.5)
                self.p+=(ap-self.p)*w;self.r+=(ar-self.r)*w
            good=True
        if firmware_pitch is not None: self.p=np.deg2rad(firmware_pitch)
        self.t=t
        return self.p,self.r,good and np.isfinite([self.p,self.r]).all()
