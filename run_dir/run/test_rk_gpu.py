"""
GPU checks for the Runge-Kutta steps and the random-forcing fix.
Run from run_dir/run:   python test_rk_gpu.py
Writes nothing to disk. Takes about a minute.

The time steps are written out in the main*.py scripts, so step_main and
step_phase below are COPIES of those blocks (from main.py and
main_phase_only.py, without the iflow==2 lines). If you change a block in a
main script, change its copy here too.

 1. Convergence order of the RK2/RK3 step with the real CUDA kernels
    (small grid, constant forcing). Expect ~2 and ~3.
 2. Time per step of RK2 and RK3 at the n, Nens in parameter.py.
 3. Random forcing (iflow=3 set-up from main.py): every draw now forces a mode,
    and the injected energy per step matches 2*fp0*dt.
 4. Convergence order of the phase-only RK2/RK3 step. Expect ~2 and ~3.
"""
import time
import numpy
import cupy as np
import subroutines as S
from subroutines import nonlinear_rhs, lincomb, lincomb_real, dphi_dt, polar_2_complex, Tf, Tc

def step_main(ps,fp,dt,ka2,KX,KY,Dvisc,ord,k,C1,C2):
    """Copy of the Runge-Kutta block in main.py (iflow==2 lines left out). Updates ps in place."""
    kmax = S.kmax
    E1 = np.exp(-Dvisc*dt)[None,:,:]                                 # exp(-D*dt)
    if ord==2:
        nonlinear_rhs(ps,fp,ka2,KX,KY,out=k)                         # k = k1 = F(ps)
        lincomb(E1,ps,dt*E1,k,ka2[None,:,:],kmax,C1)                 # C1 = E1*(ps + dt*k1)
        nonlinear_rhs(C1,fp,ka2,KX,KY,out=k)                         # k = k2 = F(C1)
        lincomb(1.0,C1,dt,k,ka2[None,:,:],kmax,C1)                   # C1 = C1 + dt*k2
        lincomb(0.5*E1,ps,0.5,C1,ka2[None,:,:],kmax,ps)              # ps = E1*(ps + dt/2*k1) + dt/2*k2
    else:
        E13 = np.exp(-Dvisc*dt/Tf(3))[None,:,:]                      # exp(-D*dt/3)
        E23 = np.exp(-Tf(2)*Dvisc*dt/Tf(3))[None,:,:]                # exp(-2*D*dt/3)
        nonlinear_rhs(ps,fp,ka2,KX,KY,out=k)                         # k = k1 = F(ps)
        lincomb(E13,ps,dt/Tf(3)*E13,k,ka2[None,:,:],kmax,C1)         # C1 = E13*(ps + dt/3*k1)
        lincomb(E1,ps,dt/Tf(4)*E1,k,ka2[None,:,:],kmax,C2)           # C2 = E1*(ps + dt/4*k1)
        nonlinear_rhs(C1,fp,ka2,KX,KY,out=k)                         # k = k2 = F(C1)
        lincomb(E23,ps,Tf(2)*dt/Tf(3)*E13,k,ka2[None,:,:],kmax,C1)   # C1 = E23*ps + 2dt/3*E13*k2
        nonlinear_rhs(C1,fp,ka2,KX,KY,out=k)                         # k = k3 = F(C1)
        lincomb(1.0,C2,Tf(3)*dt/Tf(4)*E13,k,ka2[None,:,:],kmax,ps)   # ps = C2 + 3dt/4*E13*k3
    return ps

def step_phase(ps,dt,ka2,KX,KY,I,ord,k,C1,dphi,phi_s,phi_acc):
    """Copy of the Runge-Kutta block in main_phase_only.py. Updates ps in place."""
    kmax = S.kmax
    rho = np.abs(ps)
    phi = np.angle(ps)
    if ord==2:
        polar_2_complex(rho,phi,I[None,:,:],C1)                      # C1 = rho*exp(i*phi)
        nonlinear_rhs(C1,Tc(0),ka2,KX,KY,out=k)                      # k = F(C1)
        dphi_dt(C1,k,ka2[None,:,:],kmax,I[None,:,:],dphi)            # dphi = k1
        lincomb_real(1.0,phi,dt,dphi,phi_s)                          # phi_s = phi + dt*k1
        lincomb_real(1.0,phi,0.5*dt,dphi,phi)                        # phi = phi + dt/2*k1
        polar_2_complex(rho,phi_s,I[None,:,:],C1)
        nonlinear_rhs(C1,Tc(0),ka2,KX,KY,out=k)
        dphi_dt(C1,k,ka2[None,:,:],kmax,I[None,:,:],dphi)            # dphi = k2
        lincomb_real(1.0,phi,0.5*dt,dphi,phi)                        # phi = phi + dt/2*k2
    else:
        polar_2_complex(rho,phi,I[None,:,:],C1)
        nonlinear_rhs(C1,Tc(0),ka2,KX,KY,out=k)
        dphi_dt(C1,k,ka2[None,:,:],kmax,I[None,:,:],dphi)            # dphi = k1
        lincomb_real(1.0,phi,dt/Tf(3),dphi,phi_s)                    # phi_s = phi + dt/3*k1
        lincomb_real(1.0,phi,dt/Tf(4),dphi,phi_acc)                  # phi_acc = phi + dt/4*k1
        polar_2_complex(rho,phi_s,I[None,:,:],C1)
        nonlinear_rhs(C1,Tc(0),ka2,KX,KY,out=k)
        dphi_dt(C1,k,ka2[None,:,:],kmax,I[None,:,:],dphi)            # dphi = k2
        lincomb_real(1.0,phi,Tf(2)*dt/Tf(3),dphi,phi_s)              # phi_s = phi + 2dt/3*k2
        polar_2_complex(rho,phi_s,I[None,:,:],C1)
        nonlinear_rhs(C1,Tc(0),ka2,KX,KY,out=k)
        dphi_dt(C1,k,ka2[None,:,:],kmax,I[None,:,:],dphi)            # dphi = k3
        lincomb_real(1.0,phi_acc,Tf(3)*dt/Tf(4),dphi,phi)            # phi = phi_acc + 3dt/4*k3
    polar_2_complex(rho,phi,I[None,:,:],ps)                          # ps = rho*exp(i*phi)
    return ps

def work(ps):
    """The work arrays the main scripts allocate before their loop."""
    return dict(k=np.empty_like(ps),C1=np.empty_like(ps),C2=np.empty_like(ps))

def sync():
    np.cuda.Device().synchronize()

def grids(n):
    ka = np.asarray(np.fft.fftfreq(n,d=(1/n)),dtype=S.Tf)
    kh = np.asarray(np.fft.rfftfreq(n,d=(1/n)),dtype=S.Tf)
    KX,KY = np.meshgrid(ka,kh,indexing='ij')
    return ka,kh,KX,KY,KX**2+KY**2

rng = numpy.random.default_rng(1)

###########################################################
### 2. Timing at the parameter.py size (done first, while
###    the module globals still match parameter.py)
###########################################################
n, Nens = S.n, S.Nens
ka,kh,KX,KY,ka2 = grids(n)
D = S.damping_rate(ka2)
cond = (ka2<=S.kup**2)&(ka2>=S.kdn**2)
ps = np.fft.rfftn(np.asarray(rng.standard_normal((Nens,n,n))),axes=(1,2))*(ka2<=S.kup**2)[None]
ps *= 1e-3
fp = np.asarray(cond[None]*(1.0+0j)*np.ones((Nens,1,1)),dtype=S.Tc)
dt = 1e-4
print('--- Timing: n = %i, Nens = %i, %s ---' % (n,Nens,S.Tf.__name__))
W = work(ps)
for name,o in (('rk2',2),('rk3',3)):
    p = ps.copy()
    for _ in range(5): step_main(p,fp,dt,ka2,KX,KY,D,o,**W)   # warm-up / compile
    sync(); t0 = time.perf_counter(); N = 50
    for _ in range(N): step_main(p,fp,dt,ka2,KX,KY,D,o,**W)
    sync(); tt = (time.perf_counter()-t0)/N
    print('%s: %.2f ms/step   finite: %s' % (name,1e3*tt,bool(np.isfinite(p).all())))
mem = np.get_default_memory_pool()
print('GPU memory pool in use: %.1f MB (peak held: %.1f MB)' % (mem.used_bytes()/1e6,mem.total_bytes()/1e6))

###########################################################
### 3. Random forcing (iflow=3), same set-up as main.py
###########################################################
print('--- Random forcing (iflow=3) ---')
crf = ka2[None,:,:]*np.ones((Nens,n,S.n_half),dtype=S.Tf)
crf = ((crf<S.kup**2)&(crf>S.kdn**2))
n_before = int(crf[0].sum())
crf &= ~((KY==0)&(KX<0))[None,:,:]
print('valid modes per member: %i (was %i before excluding kx<0, ky=0)' % (int(crf[0].sum()),n_before))
crf = crf.reshape(Nens,n*S.n_half)
counts = crf.sum(axis=1)
crf = np.cumsum(crf,axis=1)
ndraw, nzero, dE = 2000, 0, []
for _ in range(ndraw):
    f = S.rand_force(dt,ka2,ka,kh,rng,crf,counts)
    nzero += int((np.abs(f).reshape(Nens,-1).max(axis=1)==0).sum())
    dE.append(S.energy(f*dt,1,ka2))           # energy() of the increment fp*dt
dE = np.stack(dE)
print('draws with zero forcing: %i of %i (expect 0)' % (nzero,ndraw*Nens))
print('energy() of increment / (2*fp0*dt): mean %.4f, min %.4f, max %.4f (expect 1)'
      % tuple(float(v) for v in (dE.mean()/(2*S.fp0*dt),dE.min()/(2*S.fp0*dt),dE.max()/(2*S.fp0*dt))))

###########################################################
### 1. Convergence order on a small grid
###########################################################
# Same set-up and seed as the CPU (numpy) check, which gave
#   rk2 errors 6.75e-04, 1.70e-04, 4.28e-05 and rk3 errors 1.17e-06, 1.45e-07, 1.81e-08
# so the GPU numbers should agree with these to several digits.
n, Nens = 32, 2
S.n, S.n_half, S.Nens = n, n//2+1, Nens
S.kmax = S.Tf((n/3.0)**2)
S.iflow = 1
S.nu, S.hnu, S.nn, S.mm = S.Tf(0.02), S.Tf(0.1), 1, 0
rng = numpy.random.default_rng(1)
ka,kh,KX,KY,ka2 = grids(n)
D = S.damping_rate(ka2)
ps0 = np.fft.rfftn(np.asarray(rng.standard_normal((Nens,n,n))),axes=(1,2))*(ka2<=36)[None]*np.exp(-ka2/8)[None]
ps0 *= 40/np.abs(ps0).max()
fp = np.fft.rfftn(np.asarray(rng.standard_normal((Nens,n,n))),axes=(1,2))*((ka2>=16)&(ka2<=25))[None]

W = work(ps0)
def run(o,dt,T=0.5):
    p = ps0.copy()
    for _ in range(int(round(T/dt))): step_main(p,fp,dt,ka2,KX,KY,D,o,**W)
    return p

print('--- Convergence (n = %i, T = 0.5, nu = %g) ---' % (n,S.nu))
ref = run(3,0.5/2048)
for name,o in (('rk2',2),('rk3',3)):
    errs = [float(np.abs(run(o,0.5/m)-ref).max()) for m in (32,64,128)]
    print(name,['%.2e' % e for e in errs],'observed order:',
          ['%.2f' % numpy.log2(errs[i]/errs[i+1]) for i in range(2)])

###########################################################
### 4. Phase-only steppers: convergence order on the same
###    grid, amplitudes fixed at |ps0|. Expect ~2 and ~3.
###    CPU (numpy) check gave phase_rk2 errors 7.80e-06, 1.93e-06,
###    4.80e-07 and phase_rk3 errors 1.48e-07, 1.73e-08, 2.09e-09.
###########################################################
Iarr = 1j*np.ones((n,n//2+1),dtype=Tc)
Wp = dict(k=np.empty_like(ps0),C1=np.empty_like(ps0),dphi=np.empty(ps0.shape,dtype=Tf),
          phi_s=np.empty(ps0.shape,dtype=Tf),phi_acc=np.empty(ps0.shape,dtype=Tf))
def run_phase(o,dt,T=0.5):
    p = ps0.copy()
    for _ in range(int(round(T/dt))): step_phase(p,dt,ka2,KX,KY,Iarr,o,**Wp)
    return p

print('--- Phase-only convergence (n = %i, T = 0.5) ---' % n)
ref = run_phase(3,0.5/2048)
for name,o in (('phase_rk2',2),('phase_rk3',3)):
    # compare psi rather than phi, so 2*pi wraps cannot show up as errors
    errs = [float(np.abs(run_phase(o,0.5/m)-ref).max()) for m in (32,64,128)]
    print(name,['%.2e' % e for e in errs],'observed order:',
          ['%.2f' % numpy.log2(errs[i]/errs[i+1]) for i in range(2)])
