# BEFORE importing cupy 
import os

## In case one needs to choose among multiple GPUs available
#GPU_IDs = [0] # IDs of GPUs that are available (cross-check with gpustat in a terminal)
#IDs_txt = ",".join(map(str, GPU_IDs)) # "ID[0],ID[1],ID[2],..."
#os.environ["CUDA_VISIBLE_DEVICES"] = IDs_txt # Only these GPUS will be seen by the program after this line 

import numpy 
import cupy as np
import sys
from pathlib import Path
import time as time_wall
# Import subroutines
from subroutines import *

# Read input parameters
from parameter import *

######################
### INITIALIZATION ###
######################
# Set up log
log = open('./log.txt','a')
sys.stdout = log

# Create a 'RUNNING.txt' file
with open('./RUNNING.txt', 'w') as creating_new_txt_file:
    pass
print("Empty RUNNING File Created Successfully",flush=True)

# If the seed is fed through an argument, it supersedes the one provided by parameter.py
num_args = len(sys.argv)
if num_args>1:
    seed = int(sys.argv[1])
    print('Using new seed = %s' % seed, flush = True)

# Initialize random number generator (using numpy because it's faster)
rng = numpy.random.default_rng(seed)

#########################
### PRECOMPUTE ARRAYS ###
#########################
# Builds the wave number and the square wave number matrixes
# In spectral space, index 0 is the kx axis, index 1 is the ky axis
# In real space, index 0 is the x axis, index 1 is the y axis
ka = np.asarray(np.fft.fftfreq(n,d=(1/n)),dtype=Tf) # kx
ka_half = np.asarray(np.fft.rfftfreq(n,d=(1/n)),dtype=Tf) # ky
KX,KY = np.meshgrid(ka,ka_half,indexing='ij')
ka2 = KX**2+KY**2
# Diagonal linear operator L (currently viscosity + drag), for the integrating-factor update (constant in time)
L = linear_terms(ka2)
#### For shell integrating
inds_polar = []
for ii in range(n_half):
    kk = ii+1
    inds_polar.append(np.where(np.round(np.sqrt(ka2)).astype(Ti)==kk))
if shell_transf:   
    # For shell-to-shell transfers
    shell_ind,inds_shell = shell_index(ka2,nshell=nshell,binning=binning)
    # Build Klist for shell-to-shell transfers
    if (binning=='round') or (binning=='floor'):
        if nshell==None: # Go through all linear shells
            nshell_tmp = int(numpy.ceil(float(kcut)))
            Klist = [int(K) for K in range(nshell_tmp)]
        else:
            nshell_tmp = numpy.copy(nshell) # Here nshell determines Klist size
            # Construction of Klist is now logarithmic in wavenumber:
            Klist = np.logspace(0,numpy.log10(kcut),nshell_tmp,dtype=Ti)
    elif binning=='octave':
       # Here the nshells are already set
        nshell_tmp = len(inds_shell)
        Klist = [int(K) for K in range(nshell_tmp)]
    else:
        raise ValueError("binning must be 'round', 'floor' or 'octave'")
if shell_transf_AE:
    ### Aluie and Eyink PoF 2009 style binning:
    if nP is None:
        nP = int(numpy.ceil(float(kcut)))
    Pvals = numpy.linspace(1.0,float(kcut),nP)

#### For energy spectrum calculation
# Round sqrt(ka2) to define radial bins
radial_bins = np.round(np.sqrt(ka2)).astype(Ti) - 1 # Want to add kk to index kk-1
radial_bins = np.clip(radial_bins,0,n//3) # Include kk=0 in the sum for index 0, add 'invalid' parts to index n//3+1 (to be ignored) 
valid_mask = radial_bins>=0
# Flattened valid bins and their positions
flat_bins = radial_bins[valid_mask].ravel()
two = np.ones((n_half),dtype=Tf)
two[1:] *= 2
KE_goal = u0*ka_half[1:n//3+2]**(-alpha)

# Before doing triad phase statistics, check that triads.txt exists; otherwise set triad_phase_hist to False
if triad_phase_hist and not Path(idir+'/triads.txt').is_file():
    print('triad_phase_hist = True but %s/triads.txt does not exist: setting triad_phase_hist = False.' % idir, flush=True)
    triad_phase_hist = False

# If recording triad statistics, load relevant information
if triad_phase_hist:
    # Load triads for histogram
    triads = np.loadtxt(idir+'/triads.txt',dtype=Ti)
    Ntriads = triads.shape[0]
    print("Gathering histogram statistics for %s triads." % Ntriads, flush = True)
    # Define histogram
    thetauuu = np.zeros((Nbins,Ntriads),dtype=Ti)

    # Check to see if triad_pair_list.txt file exists:
    my_file = Path(idir+'/triad_pair_list.txt')
    triad_pairs = my_file.is_file()
    if triad_pairs:
        # Loads info on triad pairs for joint histogram
        triad_pair_list = np.loadtxt(idir+'/triad_pair_list.txt',dtype=Ti)
        Npairs= triad_pair_list.shape[0]
        print("Gathering joint histogram statistics for %s triad pairs." % Npairs, flush = True)
        # Define joint histogram
        thetauuu_joint = np.zeros((Nbins,Nbins,Npairs),dtype=Ti)
    else:
        # Create empty thetauuu_joint because thetauuu_calc will output that anyways
        triad_pair_list = np.nan
        Npairs = np.nan
        thetauuu_joint = np.zeros((1,1,1),dtype=Ti)
    
    # Define scriptK and other averaged quantities
    scriptK = np.zeros((2,Ntriads),dtype=Tf)
    rhok = np.zeros((2,Ntriads),dtype=Tf)
    rhop = np.zeros((2,Ntriads),dtype=Tf)
    rhoq = np.zeros((2,Ntriads),dtype=Tf)
    Rkpq = np.zeros((2,Ntriads),dtype=Tf)
    Tkpq = np.zeros((2,Ntriads),dtype=Tf)
    # Set count to zero for averages
    i_count = 0

    # # Now process time-series triads
    # triads_ts = np.loadtxt(idir+'/triads_ts.txt',dtype=Ti)
    # Ntriads_ts = triads_ts.shape[0]
    # print("Gathering temporal statistics for %s triads." % Ntriads_ts, flush = True)
    
    # Compute index arrays, indKX,indKY,indPX, etc. X arrays have shape (Ntriads,n), Y arrays have shape (n,Ntriads)
    # To be used in thetauuu_calc
    indKX = np.zeros((Ntriads,n),dtype=Tf)
    indKY = np.zeros((n_half,Ntriads),dtype=Tf)
    indPX = np.zeros((Ntriads,n),dtype=Tf)
    indPY = np.zeros((n_half,Ntriads),dtype=Tf)
    indQX = np.zeros((Ntriads,n),dtype=Tf)
    indQY = np.zeros((n_half,Ntriads),dtype=Tf)
    kmag = np.zeros((Ntriads),dtype=Tf)
    pmag = np.zeros((Ntriads),dtype=Tf)
    qmag = np.zeros((Ntriads),dtype=Tf)
    for Ntr,triad in enumerate(triads):
        kx,ky,px,py = triad 
        qx = -kx-px
        qy = -ky-py
        # Magnitudes
        kmag[Ntr] = np.sqrt(kx**2+ky**2)
        pmag[Ntr] = np.sqrt(px**2+py**2)
        qmag[Ntr] = np.sqrt(qx**2+qy**2)
    
        # k
        if (ky>=0): # phi(kx,ky)
            sgn=1
        else: # -phi(-kx,-ky)
            ky=-ky
            kx=-kx
            sgn=-1
        indKX[Ntr,ka==kx] = sgn
        indKY[ka_half==ky,Ntr] = 1
    
        # p
        if (py>=0): # phi(px,py)
            sgn=1
        else: # -phi(-px,-py)
            py=-py
            px=-px
            sgn=-1
        indPX[Ntr,ka==px] = sgn
        indPY[ka_half==py,Ntr] = 1
        
        # q
        if (qy>=0): # phi(qx,qy)
            sgn=1
        else: # -phi(-qx,-qy)
            qy=-qy
            qx=-qx
            sgn=-1
        indQX[Ntr,ka==qx] = sgn
        indQY[ka_half==qy,Ntr] = 1
        
    # # To be used in corr_check (time-series of theta statistics)
    # indKX_ts = np.zeros((Ntriads_ts,n),dtype=Tf)
    # indKY_ts = np.zeros((n_half,Ntriads_ts),dtype=Tf)
    # indPX_ts = np.zeros((Ntriads_ts,n),dtype=Tf)
    # indPY_ts = np.zeros((n_half,Ntriads_ts),dtype=Tf)
    # indQX_ts = np.zeros((Ntriads_ts,n),dtype=Tf)
    # indQY_ts = np.zeros((n_half,Ntriads_ts),dtype=Tf)
    # kmag_ts = np.zeros((Ntriads_ts),dtype=Tf)
    # pmag_ts = np.zeros((Ntriads_ts),dtype=Tf)
    # qmag_ts = np.zeros((Ntriads_ts),dtype=Tf)
    # qxp_ts = np.zeros((Ntriads_ts),dtype=Tf)
    # for Ntr,triad in enumerate(triads_ts):
    #     kx,ky,px,py = triad 
    #     qx = -kx-px
    #     qy = -ky-py
        
    #     # qxp
    #     qxp_ts[Ntr] = qx*py-px*qy
        
    #     # Magnitudes
    #     kmag_ts[Ntr] = np.sqrt(kx**2+ky**2)
    #     pmag_ts[Ntr] = np.sqrt(px**2+py**2)
    #     qmag_ts[Ntr] = np.sqrt(qx**2+qy**2)
    
    #     # k
    #     if (ky>=0): # phi(kx,ky)
    #         sgn=1
    #     else: # -phi(-kx,-ky)
    #         ky=-ky
    #         kx=-kx
    #         sgn=-1
    #     indKX_ts[Ntr,ka==kx] = sgn
    #     indKY_ts[ka_half==ky,Ntr] = 1
    
    #     # p
    #     if (py>=0): # phi(px,py)
    #         sgn=1
    #     else: # -phi(-px,-py)
    #         py=-py
    #         px=-px
    #         sgn=-1
    #     indPX_ts[Ntr,ka==px] = sgn
    #     indPY_ts[ka_half==py,Ntr] = 1
        
    #     # q
    #     if (qy>=0): # phi(qx,qy)
    #         sgn=1
    #     else: # -phi(-qx,-qy)
    #         qy=-qy
    #         qx=-qx
    #         sgn=-1
    #     indQX_ts[Ntr,ka==qx] = sgn
    #     indQY_ts[ka_half==qy,Ntr] = 1

##########################
### INITIAL CONDITIONS ###
##########################
# Read status.py
stat,t,time = np.loadtxt('./status.py') # stat is the output number
stat = int(stat)
t = int(t)
ini = t

if stat==0:
    dump = 0 # For use in spectra and transfers
    t = 1 # Initial time-step
    timet = tstep
    timec = cstep
    times = sstep
    timeth = thstep
    timethts = thtsstep

    # Stream function IC (random phase up to kup)
    ps = np.zeros((Nens,n,n_half),dtype=Tc)
    phase = rng.uniform(low=-np.pi,high=np.pi,size=ps.shape)
    phase = np.asarray(phase,dtype=Tf)
    cond = (ka2<=kmax)&(ka2>=tiny)
    ps = (np.sqrt(ka2[None,:,:]))**((-alpha-3.0)/2.0) * (np.cos(phase) + 1j*np.sin(phase)) * cond[None,:,:]
    # Ensure 'realness' in the ky = 0 axis:
    ps[:,n_half:,0] = np.flip(np.conj(ps[:,1:n_half-1,0]),axis=1)
    ps[:,0,0] = ps[:,n_half-1,0] = 0.0

    # Renormalize
    ps *= u0*n**2
else:
    dump = Ti(np.float64(t)/np.float64(sstep))
    times = t%sstep
    timet = t%tstep
    timec = t%cstep
    timeth = t%thstep
    timethts = t%thtsstep

    # Load the saved output file
    R1 = np.load(idir+'/ps.'+f'{int(stat):03}'+'.npy')
    R1 = np.asarray(R1,dtype=Tf)

    # FFT to get ps
    ps = np.fft.rfftn(R1,axes=(1,2))
    
    Nens_t,_,_ = ps.shape
    if Nens_t<Nens:
        print('Nens in parameter.py does NOT match Nens from the input file. Changing Nens to match the input file. Nens = %i --> Nens = %i' % (Nens,Nens_t), flush=True)
        Nens = Nens_t
    elif Nens_t>Nens:
        print('Nens in parameter.py does NOT match Nens from the input file. Changing the shape of ps to match Nens. shape[0] = %i --> %i' % (ps.shape[0],Nens), flush=True)
        ps = ps[:Nens,:,:]

    # If traid_phase_hist, then load the histogram array
    if triad_phase_hist:
        # Check to see if thetauuu file exists:
        my_file = Path(odir+'/thetauuu.npy')
        if my_file.is_file():
            # Load
            thetauuu[:] = np.load(my_file)[:]

        if triad_pairs:
            # Check to see if thetauuu_joint file exists:
            my_file = Path(odir+'/thetauuu_joint.npy')
            if my_file.is_file():
                # Load
                thetauuu_joint[:] = np.load(my_file)[:]

        # Check to see if scriptK file exists:
        my_file = Path(odir+'/scriptK.npy')
        if my_file.is_file():
            # Load
            scriptK[:] = np.load(my_file)[:]
        # Check to see if rhok file exists:
        my_file = Path(odir+'/rhok.npy')
        if my_file.is_file():
            # Load
            rhok[:] = np.load(my_file)[:]
        # Check to see if rhop file exists:
        my_file = Path(odir+'/rhop.npy')
        if my_file.is_file():
            # Load
            rhop[:] = np.load(my_file)[:]
        # Check to see if rhoq file exists:
        my_file = Path(odir+'/rhoq.npy')
        if my_file.is_file():
            # Load
            rhoq[:] = np.load(my_file)[:]
        # Check to see if Rkpq file exists:
        my_file = Path(odir+'/Rkpq.npy')
        if my_file.is_file():
            # Load
            Rkpq[:] = np.load(my_file)[:]
        # Check to see if Tkpq file exists:
        my_file = Path(odir+'/Tkpq.npy')
        if my_file.is_file():
            # Load
            Tkpq[:] = np.load(my_file)[:]

        # Also load the count file, if it exists:
        my_file = Path(odir+'/i_count.npy')
        if my_file.is_file():
            # Load
            i_count = int(np.load(my_file))
            print('Continuing averages, i_count = %i' % i_count, flush=True)


print('Starting from time-step %s and time %.3f.' % (t,time), flush=True)

#################
### MAIN LOOP ###
#################
dt = CFL_condition(ps,KX,KY)
if ord!=2:
    print('NOTE: main_CE.py always uses the midpoint RK2 step (the spectral rescaling is part of '
          'each stage), so ord = %i in parameter.py is ignored.' % ord, flush=True)
start_time=time_wall.time()
sim_end = start_time + 60*60*H # run for H hours
# Work arrays for the Runge-Kutta stages (allocated once, reused every step)
k  = np.empty_like(ps)              # stage derivative F(.)
C3 = np.empty_like(ps)              # intermediate state
while (time_wall.time() < sim_end)&(t<=step):
    if (t%cfl_cad)==0: # Update dt every cfl_cad time steps.
        dt = CFL_condition(ps,KX,KY)

    # Every 'cstep' steps, outputs global values.  
    # See the cond_check subroutine for details.
    if timec==cstep:
        timec = 0
        cond_check(ps,None,time,ka2)

    # Every 1000 steps, check if RUNNING.txt is present, otherwise end the stepping and save last outputs.
    if (t%1000)==0:
        if not os.path.isfile('./RUNNING.txt'):
            print("RUNNING.txt has been deleted. Stopping run. tstep = %s, time = %s" % (t,time),flush=True)
            break

    # Every 'sstep' steps, generates external files with the power spectrum
    if times==sstep:
        times = 0
        dump += 1 # Update spectrum count
        spectrum(ps,dump,ka2)
        transfers(ps,dump,ka2,KX,KY,inds_polar)
        if shell_transf:
            shell_transfer(ps,dump,ka2,KX,KY,shell_ind,inds_shell,Klist)
        if shell_transf_AE:
            shell_transfer_AE(ps,dump,ka2,KX,KY,Kvals,Pvals,width=width)
        with open('./time_spec.txt', 'a') as f:
            f.write(f"{int(dump):04} {time:14.6F}\n")

    # Every 'thstep' steps, calculates and updates thetauuu histogram and online averages (if triad_phase_hist is true)
    if ((timeth==thstep)&(triad_phase_hist)): 
        timeth = 0
        # Updates thetauuu
        i_count,thetauuu,thetauuu_joint,scriptK,rhok,rhop,rhoq,Rkpq,Tkpq = thetauuu_calc(ps,i_count,thetauuu,thetauuu_joint,scriptK,rhok,rhop,rhoq,Rkpq,Tkpq,indKX,indKY,indPX,indPY,indQX,indQY,kmag,pmag,qmag,triad_pair_list)
        
        
    # if ((timethts==thtsstep)&(triad_phase_hist)):
    #     timethts = 0
    #     # Output time series of triad energy and phase for various triads.
    #     corr_check(ps,time,ka2,KX,KY,indKX_ts,indKY_ts,indPX_ts,indPY_ts,indQX_ts,indQY_ts,kmag_ts,pmag_ts,qmag_ts,qxp_ts)
        
    # Every 'tstep' steps, stores the results of the integration
    if timet==tstep:
        timet = 0
        stat += 1
        # Write current state to file:
        R1 = np.fft.irfftn(ps,axes=(1,2))
        np.save(odir+'/ps.'+f'{int(stat):03}'+'.npy',R1)
        
        R1 = np.fft.irfftn(-laplak2(ps,ka2),axes=(1,2))
        np.save(odir+'/ww.'+f'{int(stat):03}'+'.npy',R1)
        
        # If traid_phase_hist, then overwrites the current thetauuu histogram file. Updates average files.
        if triad_phase_hist:
            np.save(odir+'/thetauuu.npy',thetauuu)
            if triad_pairs:
                np.save(odir+'/thetauuu_joint.npy',thetauuu_joint)
            np.save(odir+'/scriptK.npy',scriptK)
            np.save(odir+'/rhok.npy',rhok)
            np.save(odir+'/rhop.npy',rhop)
            np.save(odir+'/rhoq.npy',rhoq)
            np.save(odir+'/Rkpq.npy',Rkpq)
            np.save(odir+'/Tkpq.npy',Tkpq)
            np.save(odir+'/i_count.npy',i_count)
            
        with open('./time_field.txt', 'a') as f:
            f.write(f"{int(stat):03} {int(t)} {time:14.6F}\n")

    ######## Midpoint RK2 step, with an integrating factor for the linear terms (no forcing)
    # We solve
    #     d(ps)/dt = L*ps + F(ps),   F(ps) = -u.grad(ww)/k^2,   L = -nu*k^(2nn) - hnu*k^(-2mm).
    # The linear terms L are integrated exactly with the integrating factor exp(-L*t): the equation becomes
    #     d/dt[ exp(-L*t)*ps ] = exp(-L*t)*F(ps),
    # so that, exactly,
    #     ps(t+dt) = exp(L*dt)*ps(t) + int_0^dt exp(L*(dt-s))*F(ps(t+s)) ds,
    # and only the integral of F is approximated by the two midpoint stages below:
    #     stage 1:  C3 = E_half*ps + dt/2*E_half*F(ps)     [state at t+dt/2]
    #     stage 2:  C3 = E_full*ps + dt  *E_half*F(C3)     [midpoint rule to t+dt]
    # with E_half = exp(L*dt/2), E_full = exp(L*dt). The spectrum is rescaled to
    # KE_goal after each stage, which is why this script keeps its own (midpoint) step.
    E_half = np.exp(L*dt/Tf(2))[None,:,:]                           # exp(L*dt/2)
    E_full = np.exp(L*dt)[None,:,:]                                 # exp(L*dt)
    stage_in = ps                                                    # stage 1 starts from ps, stage 2 from C3
    for E_psi,h in ((E_half,dt/Tf(2)),(E_full,dt)):
        nonlinear_rhs(stage_in,Tc(0),ka2,KX,KY,out=k)                # k = F(stage_in) = -u.grad(ww)/k^2
        lincomb(E_psi,ps,h*E_half,k,ka2[None,:,:],kmax,C3)           # C3 = E_psi*ps + h*E_half*k
        stage_in = C3

        # Calculate resulting spectrum 
        # Energy density
        # en_tmp = two[None,None,:]*np.abs(C3)**2*ka2[None,:,:]/n**4 
        en_tmp = en_spec_calc(C3,ka2[None,:,:],two[None,None,:])/n**4
        en_valid = en_tmp[:,valid_mask]
                
        # Shell sum
        en_sum = np.zeros((Nens, n//3+1), dtype=Tf) # Including the last for summing the 'trash' into it
        np.add.at(en_sum, (np.arange(Nens)[:, None], flat_bins[None, :]), en_valid)
        
        # Make correction factor:
        en_sum = KE_goal[None,:]/en_sum
        # Get rid of 'trash'
        en_sum[:,-1] = 0.0
        
        # Now remap shell-averaged values to 2D spectral spaces
        en = np.take(en_sum, radial_bins[None, :, :], axis=1) 
        en = en[:,0,:,:]
        
        # Enforce spectral symmetry on ky=0 axis (if needed for real-valued fields)
        # This assumes you're reconstructing later with irfft2 and need real-valued results
        # If not required, this step can be skipped
        en[:, n_half:, 0] = np.flip(np.conj(en[:, 1:n_half-1, 0]), axis=1)
        en[:, 0, 0] = en[:, n_half-1, 0] = 0.0

        # Finally, multiply modes:
        C3 *= np.sqrt(en)
        
    # The new state is in C3: swap the two arrays, so the old ps becomes next step's work array
    ps, C3 = C3, ps

    # Update times and counters
    t += 1 
    timet += 1
    times += 1
    timec += 1
    timeth += 1
    timethts += 1
    time += dt   
    
############## END OF MAIN LOOP ##############
end_time=time_wall.time()
print('Finished time-stepping loop. Total wall time: %.4f, iterations per second: %.4f.' % (end_time-start_time,(t-ini)/(end_time-start_time)),flush=True)

# Save last time:
stat += 1
print("Saving files last time... Stat = %s, iteration = %s, time = %.4e" % (stat,t,time), flush=True)
# Write current state to file:
R1 = np.fft.irfftn(ps,axes=(1,2))
np.save(odir+'/ps.'+f'{int(stat):03}'+'.npy',R1)

R1 = np.fft.irfftn(-laplak2(ps,ka2),axes=(1,2))
np.save(odir+'/ww.'+f'{int(stat):03}'+'.npy',R1)

# If traid_phase_hist, then overwrites the current thetauuu histogram file. Updates average files.
if triad_phase_hist:
    np.save(odir+'/thetauuu.npy',thetauuu)
    if triad_pairs:
        np.save(odir+'/thetauuu_joint.npy',thetauuu_joint)
    np.save(odir+'/scriptK.npy',scriptK)
    np.save(odir+'/rhok.npy',rhok)
    np.save(odir+'/rhop.npy',rhop)
    np.save(odir+'/rhoq.npy',rhoq)
    np.save(odir+'/Rkpq.npy',Rkpq)
    np.save(odir+'/Tkpq.npy',Tkpq)
    np.save(odir+'/i_count.npy',i_count)
    
with open('./time_field.txt', 'a') as f:
    f.write(f"{int(stat):03} {int(t)} {time:14.6F}\n")

# Delete RUNNING.txt if it hasn't already been deleted.
if os.path.isfile('./RUNNING.txt'):
    os.remove('./RUNNING.txt')

# Delete variables (might not be necessary...)
del ps,R1,C3,ka2,KX,KY
if triad_phase_hist:
    del indKX,indKY,indPX,indPY,indQX,indQY
    
print('Finished saving. Exiting... \n \n',flush=True)