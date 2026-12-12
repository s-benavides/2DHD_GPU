"""
GPU checks for rk2_step / rk3_step and the random-forcing fix.
Run from run_dir/run:   python test_rk_gpu.py
Writes nothing to disk. Takes about a minute.

 1. Convergence order of rk2_step and rk3_step with the real CUDA kernels
    (small grid, constant forcing). Expect ~2 and ~3.
 2. Time per step of rk2_step and rk3_step at the n, Nens in parameter.py.
 3. Random forcing (iflow=3 set-up from main.py): every draw now forces a mode,
    and the injected energy per step matches 2*fp0*dt.
 4. Convergence order of phase_rk2_step and phase_rk3_step. Expect ~2 and ~3.
"""
import time
import numpy
import cupy as np
import subroutines as S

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
for name,step in (('rk2',S.rk2_step),('rk3',S.rk3_step)):
    p = ps.copy()
    for _ in range(5): p = step(p,fp,dt,ka2,KX,KY,D,rng)   # warm-up / compile
    sync(); t0 = time.perf_counter(); N = 50
    for _ in range(N): p = step(p,fp,dt,ka2,KX,KY,D,rng)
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

def run(step,dt,T=0.5):
    p = ps0.copy()
    for _ in range(int(round(T/dt))): p = step(p,fp,dt,ka2,KX,KY,D,rng)
    return p

print('--- Convergence (n = %i, T = 0.5, nu = %g) ---' % (n,S.nu))
ref = run(S.rk3_step,0.5/2048)
for name,step in (('rk2',S.rk2_step),('rk3',S.rk3_step)):
    errs = [float(np.abs(run(step,0.5/m)-ref).max()) for m in (32,64,128)]
    print(name,['%.2e' % e for e in errs],'observed order:',
          ['%.2f' % numpy.log2(errs[i]/errs[i+1]) for i in range(2)])

###########################################################
### 4. Phase-only steppers: convergence order on the same
###    grid, amplitudes fixed at |ps0|. Expect ~2 and ~3.
###    CPU (numpy) check gave phase_rk2 errors 7.80e-06, 1.93e-06,
###    4.80e-07 and phase_rk3 errors 1.48e-07, 1.73e-08, 2.09e-09.
###########################################################
rho0 = np.abs(ps0)
phi0 = np.angle(ps0)

def run_phase(step,dt,T=0.5):
    phi = phi0.copy()
    for _ in range(int(round(T/dt))): phi = step(rho0,phi,dt,ka2,KX,KY)
    return phi

print('--- Phase-only convergence (n = %i, T = 0.5) ---' % n)
ref = run_phase(S.phase_rk3_step,0.5/2048)
for name,step in (('phase_rk2',S.phase_rk2_step),('phase_rk3',S.phase_rk3_step)):
    # compare psi rather than phi, so 2*pi wraps cannot show up as errors
    errs = [float(np.abs(rho0*(np.exp(1j*run_phase(step,0.5/m))-np.exp(1j*ref))).max()) for m in (32,64,128)]
    print(name,['%.2e' % e for e in errs],'observed order:',
          ['%.2f' % numpy.log2(errs[i]/errs[i+1]) for i in range(2)])
