"""Seeded references and ordered spatial gates for the single-actor course."""
from math import ceil, dist, hypot, pi, radians

import numpy as np

from . import weave, route_timing
from .motion import RandomRoute, _progress
from .trajectory import TrackingEpisode, quintic
from .unified_course import STAGES, TRACKS


def _turns(yaw, n, seed, dt, rate, acceleration, jerk=None):
    """Quintic turns in time, independent of spatial phase. End each turn at rest."""
    rng = np.random.default_rng([seed, 735])
    out, rates = np.full(n+1, yaw), np.zeros(n+1)
    start = 0
    sign = rng.choice([-1., 1.])
    while start < n:
        delta = sign*rng.uniform(.35, pi)
        duration = max(1.875*abs(delta)/rate, (6*abs(delta)/acceleration)**.5, 1.)*rng.uniform(1., 1.7)
        if jerk is not None:
            duration = max(duration, (60*abs(delta)/jerk)**(1/3))
        count = ceil(duration/dt)
        if start+count > n:
            break
        t, deriv = quintic(np.arange(count+1)/count)
        out[start:start+count+1] = yaw+delta*t
        rates[start:start+count+1] = delta*deriv/(dt*count)
        yaw += delta
        start += count
        stop = start+int(rng.uniform(.2,1.6)/dt)
        out[start:stop+1] = yaw
        start = stop
        sign *= -1.
    out[start:] = yaw
    return out, rates


def _clock(distance, limit, dt, ramp):
    seconds = max(2*ramp, distance/limit+ramp)
    n = ceil(seconds/dt)
    x,v = _progress(np.arange(n+1)*dt, n*dt, ramp)
    return distance*x, distance*v


def _smooth(values, points):
    return np.convolve(np.pad(values,points,mode="edge"), np.ones(2*points+1)/(2*points+1), "valid")


class UnifiedRoute(RandomRoute):
    """The reference, observation and acceptance clock use the same integer indices."""
    def __init__(self, sample, cfg, dt):
        stage = sample["course_stage"]
        self.spec = dict(cfg["stages"][STAGES.index(stage)])
        self.origin = tuple(sample["target_position_m"])
        self.kind = sample["task_kind"]
        self.mode = sample["reference_mode"]
        self.seed = sample["sample_seeds"]["target_position"]
        self.dt = dt
        self.settle = cfg["settle_steps"]
        self.yaw0 = sample["target_yaw_rad"]
        self.angle = self.yaw0 if self.mode=="tangent" else np.random.default_rng([self.seed,1]).uniform(-pi,pi)
        self.speed_limit = sample["speed_limit_m_s"]
        self.stop = None
        self.curvature = 0.
        self._markers = []
        rng = np.random.default_rng([self.seed, 95])
        if self.kind in ("hover", "yaw"):
            self.settle = 0
            self.xy = self.velocity = np.zeros(1,dtype=complex)
            self.height = self.vz = self.distance = np.zeros(1)
            self.heading = np.array([self.angle])
        elif self.kind=="transfer":
            dz = float(rng.uniform(-.35,.35))
            vec = rng.uniform(.35,1.8)*np.exp(1j*self.angle)
            length = hypot(abs(vec), dz)
            seconds = max(3., 1.875*length/self.speed_limit)
            m = cfg["motion"]
            if "timing" in m:
                # Analytic bounds on the second and third quintic derivatives.
                seconds = max(seconds, (6*length/m["max_acceleration_m_s2"])**.5,
                              (60*length/m["max_jerk_m_s3"])**(1/3))
            n = ceil(seconds/dt)
            x, v = quintic(np.arange(n+1)/n)
            self.xy, self.velocity = x*vec, v*vec/(n*dt)
            self.height, self.vz = x*dz, v*dz/(n*dt)
            self.heading = np.full(n+1,self.angle)
            self.distance = x*length
            self._markers = [self.settle+n]
            self.spec.update(repeats=1,span_m=length)
        else:
            self._weave(rng, cfg, sample)
        self.duration = len(self.xy)-1
        self.end = self.settle+self.duration
        self.spec["duration_steps"] = self.duration
        m = cfg["motion"]
        timing = m.get("timing")
        if self.mode=="independent":
            alpha = m["max_yaw_acceleration_rad_s2"]
            jerk = None
            if timing:
                vel = np.column_stack((self.velocity.real,self.velocity.imag,self.vz))
                acc = np.diff(vel,axis=0,prepend=vel[:1])/dt
                total = np.linalg.norm(acc+[0.,0.,timing["gravity"]],axis=1)
                alpha = min(timing["yaw_acceleration_rad_s2"], float(route_timing.authority(timing,total).min()))
                if alpha <= 0:
                    raise ValueError("独立航向缺少推力余量。")
                jerk = timing["yaw_jerk_rad_s3"]
            yaw, self.rates = _turns(self.yaw0,self.duration,sample["sample_seeds"]["target_yaw"],dt,
                                    m["turn_rates"][stage], alpha, jerk)
        elif self.mode=="tangent":
            yaw = self.heading
            self.rates = np.gradient(yaw,dt)
            self.rates[0] = self.rates[-1] = 0.
        else:
            yaw = np.full(self.duration+1,self.yaw0)
            self.rates = np.zeros_like(yaw)
        self.yaw = (yaw+pi)%(2*pi)-pi
        if self.duration:
            velocities = np.column_stack((self.velocity.real,self.velocity.imag,self.vz))
            acc = np.diff(np.pad(velocities,((1,1),(0,0))),axis=0)/dt
            if (np.linalg.norm(velocities,axis=1).max() > self.speed_limit+1.e-7
                    or np.linalg.norm(acc,axis=1).max() > m["max_acceleration_m_s2"]
                    or np.linalg.norm(np.diff(acc, axis=0)/dt,axis=1).max() > m["max_jerk_m_s3"]
                    or np.abs(self.rates).max() > m["max_yaw_rate_rad_s"]
                    or np.abs(np.diff(self.rates)/dt).max() > m["max_yaw_acceleration_rad_s2"]):
                raise ValueError("统一航线超出速度、加速度、加加速度或转向限制。")
            if timing:
                ratio = route_timing.ratios(self.velocity, self.vz, self.rates, dt, m, yaw)
                if not np.isfinite(ratio).all() or ratio.max() > 1.:
                    raise ValueError("航向计划超出机体推力余量或角加加速度限制。")

    def _weave(self, rng, cfg, sample):
        # Draw geometry once. Retime by arc length so changing the gear keeps the same course.
        m = cfg["motion"]
        length = self.spec["span_m"]*self.spec["repeats"]*rng.uniform(.82,1.)
        self.spec["span_m"] = length/self.spec["repeats"]
        grid = np.linspace(0., length, ceil(length/.01)+1)
        ds = grid[1]
        design_speed = .4
        if "timing" in m:
            # Geometry must not be rejected just because the user's acceleration
            # limit needs a slower traversal than the nominal sampling clock.
            design_speed = min(design_speed, (m["max_acceleration_m_s2"]/3)**.5,
                               (m["max_jerk_m_s3"]/20)**(1/3))
        p,theta,z,v,vz = weave.spatial_curve(self.spec,self.seed,grid,np.full_like(grid,design_speed),
                                            ds/design_speed,self.angle,m)
        self._schedule(rng, m, sample, grid, design_speed, p, theta, z, v, vz)

    def _schedule(self, rng, m, sample, grid, design_speed, p, theta, z, v, vz):
        """Use the same timing, dynamic constraints and gates for any arc-length geometry."""
        ds, length = grid[1], grid[-1]
        curvature = np.abs(np.gradient(theta,ds))
        self.curvature = float(curvature.max())
        slow = 1.+.32*_smooth(curvature, max(1,round(.32/ds)))
        def schedule(density):
            return np.r_[0., np.cumsum(density[:-1]+density[1:])*ds/2]

        timing = m.get("timing")
        clock = schedule(slow)
        # Draw the stop point only once. Retiming changes its timestamp, not its location.
        cut = clock[-1]*rng.uniform(.37,.63) if sample["stop_steps"] else None
        stop_s = np.interp(cut,clock,grid) if cut is not None else None
        slopes = np.gradient(theta,ds) if timing and self.mode=="tangent" else None

        def timed(density, limit=self.speed_limit):
            timeline = schedule(density)
            ramp = 2.5
            if cut is not None:
                split = np.interp(stop_s,grid,timeline) if timing else cut
                if slopes is not None:
                    j = min(int(stop_s/ds), len(grid)-2)
                    split = timeline[j]+.5*(stop_s-grid[j])*(density[j]+np.interp(stop_s,grid,density))
                a,b = _clock(split,limit,self.dt,ramp)
                c,d = _clock(timeline[-1]-split,limit,self.dt,ramp)
                count = sample["stop_steps"]
                self.stop = (self.settle+len(a)-1,self.settle+len(a)-1+count)
                x = np.r_[a, np.full(count,split), c[1:]+split]
                speed = np.r_[b,np.zeros(count),d[1:]]
            else:
                x,speed = _clock(timeline[-1],limit,self.dt,ramp)
            if slopes is not None:
                s, scale = route_timing.inverse_clock(grid, timeline, density, x)
                if cut is not None:
                    s[len(a)-1:len(a)+count] = stop_s
                speed = speed/scale
            else:
                s = np.interp(x,timeline,grid)
                speed = speed/np.interp(s,grid,density)
            velocity = np.interp(s,grid,v)*speed/design_speed
            vertical = np.interp(s,grid,vz)*speed/design_speed
            if slopes is not None:
                # Cubic interpolation keeps curvature continuous at spatial grid knots.
                i = np.minimum((s/ds).astype(int),len(grid)-2)
                u = (s-grid[i])/ds
                heading = (theta[i]+(theta[i+1]-theta[i])*u**2*(3-2*u)
                           + ds*u*(1-u)*((1-u)*slopes[i]-u*slopes[i+1]))
                rates = np.gradient(heading,self.dt)
                rates[0] = rates[-1] = 0.
            else:
                heading = np.interp(s,grid,theta)
                rates = np.zeros_like(s)
            result = s, velocity, vertical, heading
            return result, (route_timing.ratios(velocity, vertical, rates, self.dt, m,
                                               heading if slopes is not None else None) if timing else None)

        if slopes is not None:
            # Plan curve slowdowns at the top speed of this task family. Lower
            # gears add cruise time on the same geometry, then recheck the plan.
            top = timing["maxima"][self.kind][sample["course_stage"]]
            slow = 1 + .5*(slow-1)
            if self.speed_limit < top:
                high = route_timing.retime(grid, slow, lambda d: timed(d, top), return_density=True)
                slow = 1 + (high - 1) * (self.speed_limit/top)
        values = route_timing.retime(grid, slow, timed) if timing else timed(slow)[0]
        self.distance, self.velocity, self.vz, self.heading = values
        s = self.distance
        self.xy = np.interp(s,grid,p)
        self.height = np.interp(s,grid,z)
        # Non-uniform ordered passage targets, with a timed final endpoint.
        gaps = rng.uniform(.7,1.3,self.spec["repeats"]).cumsum()
        self._markers = [self.settle+int(i) for i in np.searchsorted(s,length*gaps[:-1]/gaps[-1])]
        self._markers.append(self.settle+len(s)-1)

    def markers(self):
        return list(self._markers)


class UnifiedTracking(TrackingEpisode):
    def __init__(self, route, cfg, radius):
        super().__init__(route,cfg)
        self.radius = radius
        self.gates = []
        self.crossings = []
        self.previous = None
        self.windows = {}
        self.first_breach = None
        if route.kind in TRACKS:
            # The final stationary endpoint has no crossing plane. Time it separately.
            for t in route.markers()[:-1]:
                center, velocity = route.at(t)
                norm = hypot(*velocity)
                if norm <= 1e-9:
                    raise ValueError("空间门须位于移动段。")
                self.gates.append((center,tuple(x/norm for x in velocity),route.distance[route.index(t)]))

    def _passage(self,k,now):
        if self.previous is None or len(self.crossings)==len(self.gates):
            return
        center,normal,_ = self.gates[len(self.crossings)]
        def signed(point):
            return sum((x-y)*v for x,y,v in zip(point,center,normal,strict=True))
        a,b = signed(self.previous),signed(now)
        if a < 0 <= b:
            fraction = -a/(b-a)
            crossing = [x+(y-x)*fraction for x,y in zip(self.previous,now)]
            if dist(crossing,center) <= self.radius:
                self.crossings.append((k-1+fraction-self.route.settle)*self.route.dt)

    def record(self,k,state,command,error,yaw_error):
        super().record(k,state,command,error,yaw_error)
        categories = [self.phase]
        if k==1:
            categories.append("initial")
        if k == self.route.settle and self.route.duration:
            categories.append("settle_end")
        if self.phase=="track":
            self._passage(k,state.position_world)
            route = self.route
            elapsed = self.n*route.dt
            if self.n==1:
                categories.append("first_scored")
            for seconds in (1,5):
                if elapsed <= seconds:
                    categories.append(f"first_{seconds}s")
            j = route.index(k)
            turn = route.heading[j]-route.heading[j-1]
            if abs(turn)>1.e-6:
                categories.append("left" if turn>0 else "right")
            if abs(self.velocity[2])>1.e-5:
                categories.append("up" if self.velocity[2]>0 else "down")
            if route.stop:
                start,end = route.stop
                if start <= k <= end:
                    categories.append("stop")
                elif end < k <= end+round(1/route.dt):
                    categories.append("restart")
            if self.first_breach is None and (error>self.cfg["peak_m"] or abs(yaw_error)>radians(self.cfg["yaw_peak_deg"])):
                self.first_breach = k
        self.previous = state.position_world
        for key in categories:
            row = self.windows.setdefault(key,[0,0.,0.,0.])
            row[0] += 1
            row[1] += error*error
            row[2] += yaw_error*yaw_error
            row[3] = max(error,row[3])

    def metrics(self,truncated,hover):
        if self.route.duration:
            result = super().metrics(truncated,hover)
        else:
            result = dict(task_success=hover, hover_success=hover,
                          tracking_precision_success=None, route_completed=None, tracking_rmse_m=None)
        passed = bool(self.gates and len(self.gates)==len(self.crossings))
        if self.gates:
            result["task_success"] = result["task_success"] and passed
        result.update(space_gates=len(self.gates),passed_space_gates=len(self.crossings),
                      effective_speed_m_s=float(self.gates[-1][2]/self.crossings[-1]) if passed else None,
                      first_peak_breach_step=self.first_breach,
                      segment_metrics={key:dict(samples=n,rmse_m=(e/n)**.5,peak_m=p,yaw_rmse_rad=(y/n)**.5)
                                       for key,(n,e,y,p) in self.windows.items()})
        return result
