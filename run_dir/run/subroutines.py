import cupy as np
import numpy
# import numpy as np
from parameter import *
import warnings

######################
### Custom Kernels ###
######################
# Numerical precision:
if Tf == np.float32:
    float_name='float'
elif Tf==np.float64:
    float_name='double'

# """
# Two-dimensional derivative of the matrix 'a'

# ARGUMENTS
#  K : wave-vector for taking derivative 
#      K = KX if you want to take an x-derivative, etc.
#  a : input matrix
#  I : Imaginary matrix.

# RETURNS
#  b : the resulting matrix.
# """
derivk2 = np.ElementwiseKernel(
   ''+Tf.__name__+' K, '+Tc.__name__+' a,'+Tc.__name__+' I',
   ''+Tc.__name__+' b',
   'b = I*K*a',
   'derivk2')

# """
# Two-dimensional Laplacian of the matrix 'a'

# ARGUMENTS
#  a : input matrix
#  ka2: the square of the wave vector

# RETURNS
#  b : at the output contains the Laplacian d2a/dka2
# """
laplak2 = np.ElementwiseKernel(
   ''+Tc.__name__+' a,'+Tf.__name__+' ka2',
   ''+Tc.__name__+' b',
   'b = -ka2*a',
   'laplak2')

# """
# Multiplies and subtracts four matrices (for poission). Generic type so that it can be used with real or complex arrays.
# """
quad_diff = np.ElementwiseKernel(
   ''+Tf.__name__+' a,'+Tf.__name__+' b,'+Tf.__name__+' c,'+Tf.__name__+' d',
   ''+Tf.__name__+' e',
   'e = a*b-c*d',
   'quad_diff')

# """
# Multiplies and adds four matrices (for poission). Generic type so that it can be used with real or complex arrays.
# """
quad_plus = np.ElementwiseKernel(
   ''+Tf.__name__+' a,'+Tf.__name__+' b,'+Tf.__name__+' c,'+Tf.__name__+' d',
   ''+Tf.__name__+' e',
   'e = a*b+c*d',
   'quad_plus')

# """
# Dealiasing
# """
dealias = np.ElementwiseKernel(
    ''+Tc.__name__+' a, '+Tf.__name__+' ka2, '+Tf.__name__+' kmax',
    ''+Tc.__name__+' b',
'''
    if (ka2>kmax){
       b = 0;
    } else {
       b = a;
    }
''',
    'dealias')

# """
# Filter
# """
kfilt = np.ElementwiseKernel(
    ''+Tc.__name__+' a, '+Tf.__name__+' ka2, '+Tf.__name__+' kmin, '+Tf.__name__+' kmax',
    ''+Tc.__name__+' b',
'''
    if (ka2 > kmax || ka2 < kmin) {
       b = 0;
    } else {
       b = a;
    }
''',
    'kfilt')

# """
# Nonlinear term
# """
NL = np.ElementwiseKernel(
   ''+Tc.__name__+' ps,'+Tc.__name__+' nl,'+Tc.__name__+' fp, '+Tf.__name__+' dt, '+Tf.__name__+' nu, '+Tf.__name__+' hnu, '+Ti.__name__+' nn, '+Ti.__name__+' mm, '+Tf.__name__+' ka2, '+Tf.__name__+' kmax',
   ''+Tc.__name__+' out',
   f"""
    if (ka2 > kmax || ka2 == 0) {{
       out = 0;
    }} else {{
       out = (ps + ((-nl)/ka2+fp)*dt)/({float_name}(1.0) +(nu*pow({float_name}(ka2), {float_name}(nn)) + hnu*pow({float_name}(ka2), -{float_name}(mm)))*dt);
    }}
   """,
   'NL')

##########################
### Phase-only Kernels ###
# """
# Nonlinear term, only evolves the phases phi
# """
NL_phase_only = np.ElementwiseKernel(
   ''+Tc.__name__+' ps, '+Tf.__name__+' rho,'+Tf.__name__+' phi, '+Tc.__name__+' nl, '+Tf.__name__+' dt, '+Tf.__name__+' ka2, '+Tf.__name__+' kmax, '+Tc.__name__+' I',
   ''+Tf.__name__+' out',
   """
    if (ka2 > kmax || ka2 == 0 || rho == 0 ) {
       out = 0;
    } else {
       out = atan2(imag(ps), real(ps)) + imag(exp(-I*phi)*(-dt*nl/ka2)/rho);
    }
   """,
   'NL_phase_only')

# """
# Going from polar (rho,phi) to complex.
# """
polar_2_complex = np.ElementwiseKernel(
   ''+Tf.__name__+' rho,'+Tf.__name__+' phi, '+Tc.__name__+' I',
   ''+Tc.__name__+' out',
   'out = rho*exp(I*phi)',
   'polar_2_complex')

######################
### Other Kernels #### 
# """
# Used in corr_check
# """
dphi_dt = np.ElementwiseKernel(
   ''+Tc.__name__+' ps,'+Tc.__name__+' nl,'+Tf.__name__+' ka2, '+Tf.__name__+' kmax, '+Tc.__name__+' I',
   ''+Tf.__name__+' out',
   """
    if (ka2 > kmax || ka2 == 0 || abs(ps) == 0 ) {
       out = 0;
    } else {
       out = imag(exp(-I*atan2(imag(ps), real(ps)))*(-nl/ka2)/abs(ps));
    }
   """,
   'dphi_dt')

# """
# Averages calculations, to be used in thetauuu_calc
# """
scriptK_calc = np.ElementwiseKernel(
   ''+Tf.__name__+' kmag, '+Tf.__name__+' pmag, '+Tf.__name__+' qmag,'+Tf.__name__+' rhoks, '+Tf.__name__+' rhops, '+Tf.__name__+' rhoqs',
   ''+Tf.__name__+' out',
    f"""
    if (abs(rhoqs*rhops*rhoks) > 0) {{
       out = ((pow(qmag,{float_name}(2.0))-pow(pmag,{float_name}(2.0)))/(pow(kmag,{float_name}(2.0))))*abs((rhoqs*rhops)/(rhoks)) + ((pow(pmag,{float_name}(2.0))-pow(kmag,{float_name}(2.0)))/(pow(qmag,{float_name}(2.0))))*abs((rhoks*rhops)/(rhoqs)) + ((pow(kmag,{float_name}(2.0))-pow(qmag,{float_name}(2.0)))/(pow(pmag,{float_name}(2.0))))*abs((rhoks*rhoqs)/(rhops));
    }} else {{
        out = 0.0;
    }}
    """,
   'scriptK_calc')

averages_calc = np.ElementwiseKernel(
   ''+Tf.__name__+' rhoks,'+Tf.__name__+' rhops,'+Tf.__name__+' rhoqs,'+Tf.__name__+' thetas,'+Tf.__name__+' tmp',
   ''+Tf.__name__+' rhoks_tmp,'+Tf.__name__+' rhops_tmp,'+Tf.__name__+' rhoqs_tmp,'+Tf.__name__+' Rkpq,'+Tf.__name__+' Tkpq',
   """
   rhoks_tmp = tmp*rhoks;
   rhops_tmp = tmp*rhops;
   rhoqs_tmp = tmp*rhoqs;
   Rkpq = rhoks_tmp*rhops_tmp*rhoqs_tmp;
   Tkpq = Rkpq*cos(thetas);
   """,
   'averages_calc')

# """
# Calculate energy transfer term
# nl = u.grad(ww), so on RHS we need: psi*(-nl) = -psi(u.grad(ww))
# """
en_tran_calc = np.ElementwiseKernel(
   ''+Tc.__name__+' ps,'+Tc.__name__+' nl,'+Tf.__name__+' two',
   ''+Tf.__name__+' out',
   f"""
    out = -two*real(ps*conj(nl));
    """,
   'en_tran_calc')

# """
# Calculate energy spectrum
# """
en_spec_calc = np.ElementwiseKernel(
   ''+Tc.__name__+' ps, '+Tf.__name__+' ka2, '+Tf.__name__+' two',
   ''+Tf.__name__+' out',
   f"""
    out = two*ka2*pow({float_name}(abs(ps)), {float_name}(2.0));
    """,
   'en_spec_calc')

###########################
### Spectral operations ###
###########################
def energy(C,kin,ka2):
    """
    Computes the mean kinetic or magnetic energy in 2D,
    and the mean square current density or vorticity.

    ARGUMENTS
    C  : input matrix with the scalar field (complex)
    kin: =0 computes the square of the scalar field
         =1 computes the energy
         =2 computes the current or vorticity
    ka2: the square of the wave vector

    RETURNS
    E  : at the output contains the energy
    """
    two = np.ones((n_half),dtype=Tf)
    two[1:] *= 2

    # We suppress warnings here because, if kin<0, the [0,0] element will be nan, since ka2 = 0.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # Suppress all warnings in this block
        E = np.nansum(two[None,None,:]*np.abs(C)**2*ka2[None,:,:]**kin,axis=(1,2))
    E /= n**4
    return E

def inerprod(a,b,kin,ka2):
    """
    ARGUMENTS
     a  : first  input matrix
     b  : second input matrix
     kin: = multiplies by the laplacian to this power
     ka2: the square of the wave vector

    RETURNS
     rslt : the inner product of the two matrices
    """ 
    two = np.ones((n_half),dtype=Tf)
    two[1:] *= 2

    # We suppress warnings here because, if kin<0, the [0,0] element will be nan, since ka2 = 0.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # Suppress all warnings in this block
        rslt = np.real(np.nansum((two[None,None,:]*ka2[None,:,:]**kin*a*np.conj(b)),axis=(1,2)))
    rslt /= n**4
    return rslt

def poisson(a,b,ka2,KX,KY,I):
    """
    Poisson bracket of the scalar fields A and B
    in real space.
    
    ARGUMENTS
     a: input matrix
     b: input matrix
     ka2: the square of the wave vector
     KX : wave-vector kx
     KY : wave-vector ky
     I : Imaginary matrix.

    RETURNS
     c: Poisson bracket {a,b} [output]
    """
    # da/dx * db/dy
    p1 = np.fft.irfftn(derivk2(KX[None,:,:],a,I[None,:,:]),axes=(1,2))
    p2 = np.fft.irfftn(derivk2(KY[None,:,:],b,I[None,:,:]),axes=(1,2))

    # da/dy * db/dx
    p3 = np.fft.irfftn(derivk2(KX[None,:,:],b,I[None,:,:]),axes=(1,2))
    p4 = np.fft.irfftn(derivk2(KY[None,:,:],a,I[None,:,:]),axes=(1,2))
    prod = quad_diff(p1,p2,p3,p4)
    
    out = np.fft.rfftn(prod,axes=(1,2))
    return dealias(out,ka2[None,:,:],kmax)

###############################################################################
###  Faster nonlinear term and exact viscous integration  (added block)     ###
###                                                                         ###
###  Two independent changes, both drop-in:                                 ###
###                                                                         ###
###   nlterm4  replaces  poisson(ps,laplak2(ps,ka2),...)  in the time-step   ###
###            loop. Same quantity to round-off, four transforms instead of  ###
###            five, issued as two batched FFT calls instead of five.        ###
###                                                                         ###
###   NL_IF    replaces  NL  in the time-step loop. Same update, except the  ###
###            linear damping is integrated with exp(-D*tau) instead of      ###
###            1/(1+D*tau). The current form is backward Euler, which is     ###
###            first order and caps the whole scheme at first order for any  ###
###            value of ord; see if_factors below.                           ###
###                                                                         ###
###  Nothing above this block is modified, so poisson, laplak2 and NL stay   ###
###  available and unchanged for every other caller.                         ###
###############################################################################

# The imaginary unit as a scalar kernel argument, so the kernels below do not
# have to stream a whole (n,n_half) array of i through memory for a constant.
IUNIT = Tc(1j)

# """
# Velocity from the streamfunction, u = (dpsi/dy,-dpsi/dx), both components in
# one pass so their inverse transforms can be batched into a single FFT call.
# """
vel_pair = np.ElementwiseKernel(
   ''+Tf.__name__+' KX, '+Tf.__name__+' KY, '+Tc.__name__+' ps, '+Tc.__name__+' J',
   ''+Tc.__name__+' ux, '+Tc.__name__+' uy',
   '''
    ux =  J*KY*ps;
    uy = -J*KX*ps;
   ''',
   'vel_pair')

# """
# The two real-space products the conservative form needs, in one pass.
# """
prod_pair = np.ElementwiseKernel(
   ''+Tf.__name__+' ux, '+Tf.__name__+' uy',
   ''+Tf.__name__+' a, '+Tf.__name__+' b',
   '''
    a = ux*uy;
    b = uy*uy - ux*ux;
   ''',
   'prod_pair')

# """
# Combine the two transformed products into u.grad(omega), and dealias.
# dx -> i KX, so (dx^2-dy^2) -> (KY^2-KX^2) and dx dy -> -KX KY.
# """
nl_combine = np.ElementwiseKernel(
   ''+Tf.__name__+' KX, '+Tf.__name__+' KY, '+Tc.__name__+' A, '+Tc.__name__+' B, '+Tf.__name__+' ka2, '+Tf.__name__+' kmax',
   ''+Tc.__name__+' out',
   '''
    if (ka2 > kmax) {
       out = 0;
    } else {
       out = (KY*KY - KX*KX)*A - KX*KY*B;
    }
   ''',
   'nl_combine')

# """
# Nonlinear term with the linear damping integrated exactly.
#
#   out = E_psi*ps + E_F*dt*( -nl/ka2 + fp )
#
# versus NL's  (ps + (-nl/ka2+fp)*dt)/(1 + D*dt).  Identical in every other
# respect, including the truncation of |k|>kmax and the zero mode.
# """
NL_IF = np.ElementwiseKernel(
   ''+Tc.__name__+' ps,'+Tc.__name__+' nl,'+Tc.__name__+' fp, '+Tf.__name__+' dt, '+Tf.__name__+' E_psi, '+Tf.__name__+' E_F, '+Tf.__name__+' ka2, '+Tf.__name__+' kmax',
   ''+Tc.__name__+' out',
   """
    if (ka2 > kmax || ka2 == 0) {
       out = 0;
    } else {
       out = E_psi*ps + E_F*dt*((-nl)/ka2+fp);
    }
   """,
   'NL_IF')

# """
# The streamfunction right-hand side with the linear damping omitted:
#   F = -nl/ka2 + fp.  Needed on its own by the order-3 and order-4 branches,
#   which combine several stage derivatives rather than just the last one.
# """
rhs_F = np.ElementwiseKernel(
   ''+Tc.__name__+' nl, '+Tc.__name__+' fp, '+Tf.__name__+' ka2, '+Tf.__name__+' kmax',
   ''+Tc.__name__+' out',
   """
    if (ka2 > kmax || ka2 == 0) {
       out = 0;
    } else {
       out = (-nl)/ka2 + fp;
    }
   """,
   'rhs_F')

# """
# One integrating-factor stage:  out = E_psi*ps + a*E_F*F.
# """
stage_IF = np.ElementwiseKernel(
   ''+Tc.__name__+' ps, '+Tc.__name__+' Fv, '+Tf.__name__+' a, '+Tf.__name__+' E_psi, '+Tf.__name__+' E_F, '+Tf.__name__+' ka2, '+Tf.__name__+' kmax',
   ''+Tc.__name__+' out',
   """
    if (ka2 > kmax || ka2 == 0) {
       out = 0;
    } else {
       out = E_psi*ps + a*E_F*Fv;
    }
   """,
   'stage_IF')

# """
# As stage_IF, for the RK4 third stage where E_F is identically one: stages
# two and three share the stage time dt/2, so their factors cancel exactly.
# """
stage_IF1 = np.ElementwiseKernel(
   ''+Tc.__name__+' ps, '+Tc.__name__+' Fv, '+Tf.__name__+' a, '+Tf.__name__+' E_psi, '+Tf.__name__+' ka2, '+Tf.__name__+' kmax',
   ''+Tc.__name__+' out',
   """
    if (ka2 > kmax || ka2 == 0) {
       out = 0;
    } else {
       out = E_psi*ps + a*Fv;
    }
   """,
   'stage_IF1')

# """
# The closing update of the order-3 and order-4 branches:
#   out = E*ps + h*acc,  with acc the weighted sum of stage derivatives.
# """
rk_fin = np.ElementwiseKernel(
   ''+Tc.__name__+' ps, '+Tc.__name__+' acc, '+Tf.__name__+' h, '+Tf.__name__+' E, '+Tf.__name__+' ka2, '+Tf.__name__+' kmax',
   ''+Tc.__name__+' out',
   """
    if (ka2 > kmax || ka2 == 0) {
       out = 0;
    } else {
       out = E*ps + h*acc;
    }
   """,
   'rk_fin')

_ws = {}

def _buf(key,shape,dtype):
    """Reusable scratch buffer, so the time-stepping loop stops churning the pool."""
    b = _ws.get(key)
    if (b is None) or (b.shape!=shape) or (b.dtype!=dtype):
        b = np.empty(shape,dtype=dtype)
        _ws[key] = b
    return b

def nlterm4(ps,ka2,KX,KY):
    """
    Fourier transform of u.grad(omega), in four transforms instead of five.

    Taking the curl of the momentum-flux divergence of an incompressible 2D
    velocity gives

        u.grad(omega) = (dx^2 - dy^2)(ux*uy) + dx dy (uy^2 - ux^2)

    so two inverse transforms produce the velocity and two forward transforms
    the products, against poisson's four inverse and one forward. Both are
    batched over the ensemble AND over the pair, so this issues two FFT calls
    per evaluation where laplak2+poisson issues five.

    This returns exactly what  poisson(ps,laplak2(ps,ka2),ka2,KX,KY,I)
    returns, to round-off, so -nl/ka2 keeps the same sign convention and
    callers need no other change.

    ARGUMENTS
     ps : the streamfunction
     ka2: the square of the wave vector
     KX : wave-vector kx
     KY : wave-vector ky

    RETURNS
     nl : the nonlinear term, dealiased
    """
    kx = KX[None,:,:]
    ky = KY[None,:,:]

    V = _buf('V',(2,)+ps.shape,Tc)
    vel_pair(kx,ky,ps,IUNIT,V[0],V[1])              # ux, uy in Fourier
    U = np.fft.irfftn(V,axes=(2,3))                 # one batched inverse FFT

    P = _buf('P',(2,)+U.shape[1:],Tf)
    prod_pair(U[0],U[1],P[0],P[1])                  # ux*uy , uy^2-ux^2
    del U
    G = np.fft.rfftn(P,axes=(2,3))                  # one batched forward FFT

    return nl_combine(kx,ky,G[0],G[1],ka2[None,:,:],kmax)

def damping_rate(ka2):
    """
    D(k) = nu*k^(2nn) + hnu*k^(-2mm), the diagonal viscous and drag rate that
    NL currently rebuilds with two pow() calls per mode per substep. It is
    constant in time, so build it once at start-up and pass it to if_factors.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        D = nu*ka2**nn + hnu*ka2**(-mm)
    D = np.where(ka2>0,D,Tf(0.0))       # the zero mode, which NL_IF truncates anyway
    return np.asarray(D,dtype=Tf)

def if_factors(dt,D,ordr):
    """
    The exponential factors rk_step needs for one step, for this value of ord.
    Rebuild only when dt changes, i.e. alongside the CFL_condition call.

    ARGUMENTS
     dt  : the full time step
     D   : output of damping_rate
     ordr: the Runge-Kutta order, i.e. the parameter 'ord'

    RETURNS
     ord 1,2 : a list of (E_psi,E_F) pairs, one per substep, for NL_IF
     ord 3   : (E(dt/3), E(2dt/3), E(dt))
     ord 4   : (E(dt/2), E(dt))
    """
    if ordr<=2:
        out = []
        tau_prev = Tf(0.0)
        for o in range(ordr,0,-1):
            tau = dt/Tf(o)
            out.append((np.exp(-D*tau),np.exp(-D*(tau-tau_prev))))
            tau_prev = tau
        return out
    elif ordr==3:
        return (np.exp(-D*(dt/Tf(3))),np.exp(-D*(Tf(2)*dt/Tf(3))),np.exp(-D*dt))
    elif ordr==4:
        return (np.exp(-D*(dt/Tf(2))),np.exp(-D*dt))
    else:
        raise ValueError("ord must be 1, 2, 3 or 4")

def rk_step(ps,fp,dt,ordr,ka2,KX,KY,Efac,proj=None,fpfun=None):
    """
    One integrating-factor Runge-Kutta step, of the order named by ord.

    ord now means what it says. The original loop is only second order for a
    NONLINEAR right-hand side whatever ord is set to: its answer is the last
    stage alone, so b = (0,...,0,1) and sum(b*c^k) = c_s^k, which forces
    c_s = 1/2 for order 2 and c_s = 1/sqrt(3) for order 3 at the same time.
    No choice of the 1/o coefficients escapes that; only combining several
    stage derivatives does. So:

      ord 1,2 : the original loop, unchanged apart from the exponentials
      ord 3   : Heun's third-order rule,  c = (0,1/3,2/3), b = (1/4,0,3/4)
      ord 4   : classical Runge-Kutta,    c = (0,1/2,1/2,1)

    Both added branches use increasing stage times, so every exponential is a
    decaying one. (Shu-Osher SSPRK3 would need exp(+D*dt/2), which can
    overflow for the stiffest modes.) In the order-4 branch stages two and
    three share the stage time dt/2 and their factors cancel to one, so only
    E(dt/2) and E(dt) are ever needed.

    ARGUMENTS
     ps    : the streamfunction at the start of the step
     fp    : the forcing, or the value fpfun ignores
     dt    : the time step
     ordr  : the Runge-Kutta order, i.e. the parameter 'ord'
     ka2   : the square of the wave vector
     KX,KY : wave-vectors
     Efac  : output of if_factors for this dt and ordr
     proj  : optional projector applied to the nonlinear term at EVERY stage,
             e.g. main_FD's P_frac. Leave as None for the undecimated solvers.
     fpfun : optional callable, stage -> forcing, for the iflow==2 path where
             the forcing is rebuilt from the current stage. None uses fp.

    RETURNS
     The streamfunction at the end of the step.
    """
    g = ka2[None,:,:]

    def _nl(stage):
        nl = nlterm4(stage,ka2,KX,KY)
        if proj is not None:
            nl = nl*proj   # decimation acts on every stage, not just the last
        return nl

    def _fp(stage):
        return fp if fpfun is None else fpfun(stage)

    if ordr<=2:
        C3 = ps
        for io,o in enumerate(range(ordr,0,-1)):
            C3 = NL_IF(ps,_nl(C3),_fp(C3),dt/Tf(o),Efac[io][0],Efac[io][1],g,kmax)
        return C3

    elif ordr==3:
        E13,E23,E1 = Efac
        k1 = rhs_F(_nl(ps),_fp(ps),g,kmax)
        s  = stage_IF(ps,k1,dt/Tf(3),E13,E13,g,kmax)
        k2 = rhs_F(_nl(s),_fp(s),g,kmax)
        s  = stage_IF(ps,k2,Tf(2)*dt/Tf(3),E23,E13,g,kmax)
        k3 = rhs_F(_nl(s),_fp(s),g,kmax)
        acc = Tf(0.25)*E1[None,:,:]*k1 + Tf(0.75)*E13[None,:,:]*k3
        return rk_fin(ps,acc,dt,E1,g,kmax)

    elif ordr==4:
        Eh2,Eh = Efac
        k1 = rhs_F(_nl(ps),_fp(ps),g,kmax)
        s  = stage_IF(ps,k1,dt/Tf(2),Eh2,Eh2,g,kmax)
        k2 = rhs_F(_nl(s),_fp(s),g,kmax)
        s  = stage_IF1(ps,k2,dt/Tf(2),Eh2,g,kmax)      # E_F is one here
        k3 = rhs_F(_nl(s),_fp(s),g,kmax)
        s  = stage_IF(ps,k3,dt,Eh,Eh2,g,kmax)
        k4 = rhs_F(_nl(s),_fp(s),g,kmax)
        acc = Eh[None,:,:]*k1 + Tf(2)*Eh2[None,:,:]*(k2+k3) + k4
        return rk_fin(ps,acc,dt/Tf(6),Eh,g,kmax)

    else:
        raise ValueError("ord must be 1, 2, 3 or 4")

###############################################################################
###  end of added block                                                     ###
###############################################################################

##########################
### Run-time functions ###
##########################

def CFL_condition(ps,KX,KY,I):
    """
    Computes the time-step size.
    
    ARGUMENTS
     ps : the streamfunction
     KX : wave-vector kx
     KY : wave-vector ky
     I : Imaginary matrix.

    RETURNS
     dt : the timestep size
    """
    # Compute x and y derivatives
    vx = derivk2(KX[None,:,:],ps,I[None,:,:])
    vy = derivk2(KY[None,:,:],ps,I[None,:,:])
    # IFFT
    vx = np.fft.irfftn(vx,axes=(1,2))
    vy = np.fft.irfftn(vy,axes=(1,2))
    vel2_R = quad_plus(vx,vx,vy,vy)

    # Calculate max velocity magnitude among all ensembles
    max_vel = np.sqrt(np.max(vel2_R))
    
    dt = cfl / (kcut*max_vel + nu*kcut**(2*nn))
    
    return np.asarray(dt,dtype=Tf)

def const_inj(ps,ka2,rng):
    """
    This subroutine assures that we inject constant energy.
    It is called when iflow == 2
    
    ARGUMENTS
     ps : streamfunction
     ka2: the square of the wave vector
     rng: random numbers

    RETURNS
     fp : forcing function
    """
    fp = np.zeros(ps.shape,dtype=Tc)
    cond = (ka2<=kup**2)&(ka2>=kdn**2)
    # Make operations passing [cond] instead of multiplyin by (cond) because the condition chooses very few modes, and hence the operation is faster in this case since it has to only multiply a few numbers of modes.
    fp[:,cond]=ps[:,cond]/(np.abs(ps[:,cond])+1.0)
    # Ensure 'realness' in the ky = 0 axis:
    fp[:,n_half:,0] = np.flip(np.conj(fp[:,1:n_half-1,0]),axis=1)
    fp[:,0,0] = fp[:,n_half-1,0] = 0.0

    # Rescale
    E = inerprod(ps,fp,1,ka2)
    # Random number
    tmp = rng.uniform(low=-1,high=1,size=ps.shape)
    tmp = np.asarray(tmp,dtype=Tf)*np.sqrt(ka2[None,:,:])

    fp *= fp0/E[:,None,None]
    fp[:,cond] += 1j*(tmp*ps)[:,cond]
    # Ensure 'realness' in the ky = 0 axis:
    fp[:,n_half:,0] = np.flip(np.conj(fp[:,1:n_half-1,0]),axis=1)
    fp[:,0,0] = fp[:,n_half-1,0] = 0.0
    
    return fp

def rand_force(dt,ka2,ka,ka_half,rng,cond_rand_force,counts):
    """
    This subroutine creates random forcing in the case when fractal Fourier decimation is implemented (dec_dim < 2).
    In this version, we are careful to choose forcing wavenumbers which are not zeroed out by the projection P_frac.
    It is called when iflow == 3.
    Based on forcing described in Chan et al. Phys. Rev. E 85, 036315 (2012) 

    ARGUMENTS
     dt : time step
     ka2: the square of the wave vector
     ka : wavenumbers
     ka_half: half wavenumbers
     rng: random numbers
     cond_rand_force: cumulative sum of increments at True entries, based on conditions (k2<kup**2)&(k2>kdn**2) and P_frac projection.
     counts: Number of possible wavenumber pairs (kx,ky) that are valid.

    RETURNS
     fp : forcing function
    """
    # Select a wavenumber pair for each ensemble (by multiplying counts by a random value (0,1) and rounding to the nearest int)
    r = np.asarray(rng.random(Nens),dtype=Tf)
    r = (r * counts).astype(Ti)
    # Complex phase of mode. Between -pi and pi.
    phase = np.asarray(rng.uniform(low=-numpy.pi,high=numpy.pi,size=Nens),dtype=Tf)
    
    # Now look for where this is by doing a cumsum of the condition matrix ( = cond_rand_force)
    target = r + 1  # 1-based target for cumsum (if we want position 0, we are looking for the first 'True', which will give a +1 in the cumsum)
    # Finding all of the entries which have target (between target and the next True value) then lets us choose when True happens
    equal_mask = (cond_rand_force == target[:, None])
    # Position of the chosen True within each flattened row
    pos = equal_mask.argmax(axis=1)
    # Convert flat index to 2D (i, j)
    i = pos // n_half
    j = pos % n_half

    # Define norm
    norm = numpy.power(n,2)*numpy.sqrt(fp0/dt)

    # Build fp
    fp = np.zeros((Nens,n,n_half),dtype=Tc)
    fp[np.arange(Nens),i,j] = norm*(np.cos(phase)+1j*np.sin(phase))/np.sqrt(ka2[None,i,j])
    # Ensure 'realness' in the ky = 0 axis:
    fp[:,n_half:,0] = np.flip(np.conj(fp[:,1:n_half-1,0]),axis=1)
    fp[:,0,0] = fp[:,n_half-1,0] = 0.0

    return fp

##############
### Output ###
##############

def cond_check(ps,fp,time,ka2):
    """
    Computes global quantities and saves them to a text file for time series.

    ARGUMENTS
     ps  : streamfunction
     fp  : forcing
     time: time
     ka2: the square of the wave vector

    RETURNS
     Nothing. Updates time series files.
    """
    # Energy budget
    en = energy(ps,1,ka2) # |u|^2
    if fp is None:
        inj = inerprod(ps,0.0*ps,1,ka2) # energy injection
    else:
        inj = inerprod(ps,fp,1,ka2) # energy injection
    diss = nu*energy(ps,nn+1,ka2) # dissipation
    hdiss = hnu*energy(ps,1-mm,ka2) # hypodissipation

    # Enstrophy budget
    enst = energy(ps,2,ka2) # |omega|^2
    if fp is None:
        inj_enst = inerprod(ps,0.0*ps,2,ka2) # enstrophy injection
    else:
        inj_enst = inerprod(ps,fp,2,ka2) # enstrophy injection
    diss_enst = nu*energy(ps,nn+2,ka2) # enstrophy dissipation
    hdiss_enst = hnu*energy(ps,2-mm,ka2) # enstrophy hypodissipation

    # Energy at forcing scale
    en_kf = energy(kfilt(ps,ka2[None,:,:],kup**2,2.01*kup**2),1,ka2)

    ### Compute kurtosis!
    # Compute vorticity:
    # Pad the vorticity (preparing for quartic product)
    n_pad = int(np.ceil(n * 5 / 3 / 2)) * 2
    n_half_pad = n_pad//2+1
    # Padded array
    C3 = np.zeros((Nens,n_pad,n_half_pad),dtype=Tc)
    ky_start = (n_pad-n)//2 
    # Fill in with shifted \hat{vorticity}
    C3[:,ky_start:ky_start+n,:n_half] = np.fft.fftshift(-laplak2(ps,ka2[None,:,:]),axes=1)[:,:] # -laplak(ps) computes vorticity (saving memory)
    C3 = np.fft.ifftshift(C3,axes=1)
    # inverse FFT
    R1 = np.fft.irfftn(C3,axes=(1,2))
    
    # Compute kurtosis (accumulate in float64 for accuracy)
    np.square(R1, out=R1)                # vorticity   <- vorticity^2, in-place
    m2 = R1.mean(dtype=np.float64, axis=(1,2))  # shape = Nens
    np.square(R1, out=R1)                # vorticity^2 <- vorticity^4, in-place
    m4 = R1.mean(dtype=np.float64, axis=(1,2))  # shape = Nens
    kurt = m4 / (m2 ** 2)                              # shape = Nens

    ### Save to file!
    # Open the file for appending
    with open('./energy_bal.txt', 'a') as f:
        # Write the formatted data to the file
        f.write(f"{time:23.14e} {np.nanmean(en):23.14e} {np.nanmean(inj):23.14e} {np.nanmean(diss):23.14e} {np.nanmean(hdiss):23.14e} {np.nanmean(en_kf):23.14e}\n")
    with open('./enstrophy_bal.txt', 'a') as f:
        # Write the formatted data to the file
        f.write(f"{time:23.14e} {np.nanmean(enst):23.14e} {np.nanmean(inj_enst):23.14e} {np.nanmean(diss_enst):23.14e} {np.nanmean(hdiss_enst):23.14e}\n")    
    with open('./kurtosis.txt', 'a') as f:
        # Write the formatted data to the file
        f.write(f"{time:23.14e} {np.nanmean(kurt):23.14e}\n")
    return


def spectrum(ps,dump,ka2):
    """
    Computes the one-dimensional energy power spectrum (averaged over shells).
    
    ARGUMENTS
     ps: streamfunction
     dump: output number
     ka2: the square of the wave vector

    RETURNS
     Nothing. Saves to 'spectrum.XXXX.txt'.
    """
    # Keaton Burn's version (using histogram for shell-averaging)
    
    two = np.ones((n_half),dtype=Tf)
    two[1:] *= 2
    tmp = 1/n**4
    # Energy density
    E = en_spec_calc(ps,ka2[None,:,:],two[None,None,:])
    E *= np.pi*np.sqrt(ka2[None,:,:])*tmp # Multiply by Pi * K for integral 
    # Average over ensembles
    E = np.mean(E,axis=0)

    # Shell average of sqrt(ka2)
    bins = np.concatenate((np.array([0.0]),np.arange(1.5, n_half+1.5, 1)))
    hist_samples, _ = np.histogram(np.sqrt(ka2),bins=bins)
    
    # Shell average of E*sqrt(ka2) 
    pow_samples, _ = np.histogram(np.sqrt(ka2), bins=bins, weights=E)
    
    # E(k) = int |k| E  dtheta / int |k| dtheta
    Ek = pow_samples / hist_samples
    
    # Writes to file
    with open(odir+'/spectrum.'+f'{int(dump):04}'+'.txt', 'w') as f:
        for i in range(n_half):
            f.write(f"{Ek[i]:24.15E}\n")
        
    return

def transfers(ps,dump,ka2,KX,KY,I,inds_polar):
    """
    Computes the one-dimensional energy transfer and flux (averaged over shells).
    
    ARGUMENTS
     ps: streamfunction
     dump: output number
     ka2: the square of the wave vector
     KX : wave-vector kx
     KY : wave-vector ky
     I : Imaginary matrix.

    RETURNS
     Nothing. Saves to 'transfer.XXXX.txt' and 'fluxes.XXXX.txt'.
    """
    two = np.ones((n_half),dtype=Tf)
    two[1:] *= 2
    tmp = 1/n**4

    # Nonlinear term
    nl = laplak2(ps,ka2[None,:,:]) # Makes negative vorticity, -ww
    nl = poisson(ps,nl,ka2,KX,KY,I) # Makes [ps,-ww] = -[ps,ww] = u.grad(ww)

    ### Energy and Enstrophy flux
    en_tran_tmp = en_tran_calc(ps,nl,two[None,None,:])*tmp # computes ps*conj(-nl) = -psi*conj(u.grad(ww))
    enst_tran_tmp = en_tran_tmp*ka2[None,:,:]
    enst_tran = np.zeros((Nens,n_half),dtype=Tf)  
    en_tran = np.zeros((Nens,n_half),dtype=Tf)

    # Shell averaging
    for ii in range(n_half):
        rows, cols = inds_polar[ii]
        enst_tran[:,ii] = enst_tran_tmp[:,rows,cols].sum(axis=1)
        en_tran[:,ii] = en_tran_tmp[:,rows,cols].sum(axis=1)

    # Count zero as first bin
    cond = (np.round(np.sqrt(ka2)).astype(Ti)==0)
    enst_tran[:,0] += np.sum(enst_tran_tmp*cond[None,:,:],axis=(1,2))
    en_tran[:,0] += np.sum(en_tran_tmp*cond[None,:,:],axis=(1,2))
    # Ensemble average
    enst_tran = np.mean(enst_tran,axis=0)
    en_tran = np.mean(en_tran,axis=0)
        
    # Fluxes:
    pi_enst = np.cumsum(enst_tran)
    pi_en = np.cumsum(en_tran)
    
    # Writes to file
    with open(odir+'/transfer.'+f'{int(dump):04}'+'.txt', 'w') as f:
        for i in range(n_half):
            f.write(f"{enst_tran[i]:24.15E} {en_tran[i]:24.15E}\n")
        
    # Fluxes:
    # Multiply by -1 because now the flux is 'energy flowing out of modes k<K' instead of transfer, which is energy flowing into mode k by the nonlinearity.
    pi_enst = -np.cumsum(enst_tran)
    pi_en = -np.cumsum(en_tran)
    with open(odir+'/fluxes.'+f'{int(dump):04}'+'.txt', 'w') as f:
        for i in range(n_half):
            f.write(f"{pi_enst[i]:24.15E} {pi_en[i]:24.15E}\n")
        
    return

def shell_bounds(nshell,binning='round',base=2.0):
    """
    The wavenumber range each bin covers, for labelling plots.

    RETURNS
     (lo,hi): arrays of length nshell. Bin K holds lo[K] < |k| <= hi[K]
     for 'octave', and |k| ~ K+1 (width one) for 'round'/'floor'.
    """
    K = numpy.arange(nshell)
    if binning=='octave':
        hi = base**K.astype(float)
        lo = hi/base
    elif binning=='round':
        lo,hi = K+0.5, K+1.5
    else:
        lo,hi = K.astype(float), K+1.0
    return lo,hi


def shell_index(ka2,nshell=None,binning='round'):
    """
    Precomputes shell membership, in the same spirit as inds_polar in main.py.

    binning='round' (default) reproduces exactly the bins transfers() uses.
    Bin ii holds the modes with round(|k|) == ii+1, and bin 0 additionally
    absorbs the round(|k|) == 0 modes, matching the 'Count zero as first bin'
    lines in transfers(). So bin ii here IS row ii of transfer.XXXX.txt, and
    column 1 of that file (en_tran; column 0 is enst_tran) is directly
    comparable to sum_Q T[ii,Q] -- see the note in shell_transfer. Modes with
    round(|k|) > nshell fall in no bin, exactly as they do in transfers();
    they are all beyond the dealiasing cutoff and therefore zero.

    binning='floor' is GHOST's own convention, K <= |k| < K+1, which is what
    Alexakis & Mininni use. Pick this one if you are comparing against
    published shell-to-shell figures rather than against your own transfers()
    output. The two put a given mode in different shells, so do not mix them.

    binning='octave' uses bands of constant width on a LOGARITHMIC scale:
    band K holds base**(K-1) < |k| <= base**K, which is [K] = [K/base, K] in
    the notation of Aluie & Eyink, Phys. Fluids 21, 115108 (2009). Their point
    is that this is not cosmetic. A transfer function built on linear,
    unit-width bins can be dominated by NONLOCAL triads, which is what
    produces the familiar picture of peaks separated by 2*kf; the same flow
    binned logarithmically is dominated by local interactions, because the
    local triads are so much more numerous that they overwhelm the nonlocal
    ones. In their words, "it is very important ... that such logarithmic
    bands be employed". So use this binning for any statement about the
    locality of the cascade, and 'round'/'floor' only to compare against
    unit-bin results in the literature or against your own transfers().

    base=2.0 is their octave. base=sqrt(2) is the other common choice (they
    note Verma et al. used it) and is worth preferring at modest resolution,
    where base 2 leaves very few bands inside the inertial range.

    ARGUMENTS
     ka2    : the square of the wave vector
     nshell : number of bins. Defaults to ceil(kcut) for 'round' and 'floor',
              and just enough bands to cover kcut for 'octave'.
     binning: 'round', 'floor' or 'octave'

    RETURNS
     [shell_ind, inds_shell]: the shell index of every mode, and a list of the
     mode indices belonging to each shell. See shell_bounds for the wavenumber
     range each bin covers.
    """
    if binning=='round':
        nshell_tmp = int(numpy.ceil(float(kcut))) # nshell determines Klist only
        kr = np.round(np.sqrt(ka2)).astype(Ti)
        shell_ind = kr-1
        shell_ind[kr==0] = 0 # fold the k~0 modes into the first bin, as transfers() does
    elif binning=='floor':
        nshell_tmp = int(numpy.ceil(float(kcut))) # nshell determines Klist only
        shell_ind = np.floor(np.sqrt(ka2)).astype(Ti)
    elif binning=='octave':
        if nshell is None:
            base = numpy.sqrt(2) # Default is sqrt(2), which works well for typical resolutions
            nshell_tmp = int(numpy.ceil(numpy.log(float(kcut))/numpy.log(base)))+1
        else:
            nshell_tmp = numpy.copy(nshell)
            base = kcut**(1/(nshell_tmp-1)) # Choose base according to nshell (will be same for Klist)
            if base<=1.0:
                raise ValueError("base must be > 1")
        kmag = np.sqrt(ka2)
        # band K is base**(K-1) < |k| <= base**K, so K = ceil(log_base|k|)
        lg = np.log(np.maximum(kmag,Tf(1.0)))/Tf(numpy.log(base))
        shell_ind = np.asarray(np.ceil(lg),dtype=Ti)
        shell_ind[kmag<=0] = 0 # the k=0 mode, which carries nothing
    else:
        raise ValueError("binning must be 'round', 'floor' or 'octave'")

    inds_shell = []
    for K in range(nshell_tmp):
        inds_shell.append(np.where(shell_ind==K))
    return shell_ind,inds_shell


def shell_transfer(ps,dump,ka2,KX,KY,I,shell_ind,inds_shell,Klist):
    """
    Computes the shell-to-shell kinetic energy transfer

        T(K,Q) = - < u_K . (u.grad) u_Q >

    the kinetic energy transferred INTO the shell K FROM the shell Q, where
    u_K is the velocity filtered to K <= |k| < K+1 and <.> is the average over
    the box. T(K,Q) > 0 means energy flows from Q into K. 
    
    ARGUMENTS
     ps  : streamfunction
     dump: output number
     ka2 : the square of the wave vector
     KX  : wave-vector kx
     KY  : wave-vector ky
     I   : Imaginary matrix.
     shell_ind, inds_shell: output of shell_index
     Klist: list for K's. All Q's are computed. 

    RETURNS
     Nothing. Saves to 'shelltrans.XXXX.txt', a len(Klist) x nshell matrix
     whose row is a shell K from Klist and whose column Q is the transfer into
     K from Q. The K values are written in a comment on the first line, which
     numpy.loadtxt skips.
    """

    two = np.ones((n_half),dtype=Tf)
    two[1:] *= 2
    tmp = 1/n**4

    # Velocity, u = (dpsi/dy,-dpsi/dx), in spectral and in real space
    ux = derivk2(KY[None,:,:],ps,I[None,:,:])
    uy = -derivk2(KX[None,:,:],ps,I[None,:,:])
    ux_R = np.fft.irfftn(ux,axes=(1,2))
    uy_R = np.fft.irfftn(uy,axes=(1,2))

    T = np.zeros((Nens,len(Klist),nshell),dtype=Tf)

    for iK,K in enumerate(Klist):
        # Velocity filtered to the shell K
        cond = (shell_ind==K)
        uxK = ux*cond[None,:,:]
        uyK = uy*cond[None,:,:]

        # Its four derivatives, in real space
        dxx = np.fft.irfftn(derivk2(KX[None,:,:],uxK,I[None,:,:]),axes=(1,2))
        dxy = np.fft.irfftn(derivk2(KY[None,:,:],uxK,I[None,:,:]),axes=(1,2))
        dyx = np.fft.irfftn(derivk2(KX[None,:,:],uyK,I[None,:,:]),axes=(1,2))
        dyy = np.fft.irfftn(derivk2(KY[None,:,:],uyK,I[None,:,:]),axes=(1,2))

        # Advection of the filtered field, (u.grad)u_K, back to spectral space
        Gx = np.fft.rfftn(quad_plus(ux_R,dxx,uy_R,dxy),axes=(1,2))
        Gy = np.fft.rfftn(quad_plus(ux_R,dyx,uy_R,dyy),axes=(1,2))

        # Contribution of each mode to < u_Q . (u.grad)u_K >. Summing this over
        # the modes of a shell Q is the same as filtering u to that shell first.
        trans_tmp = en_tran_calc(ux,Gx,two[None,None,:])  + en_tran_calc(uy,Gy,two[None,None,:])  # computes ux[q]*conj(-Gx) = -ux[q]*conj(u.grad(ux_K)) + uy[q]*conj(-Gy) = -uy[q]*conj(u.grad(uy_K))
        trans_tmp *= tmp

        # Shell summing. 
        for Q in range(nshell):
            rows, cols = inds_shell[Q]
            T[:,iK,Q] = -trans_tmp[:,rows,cols].sum(axis=1) # sums over shells q==Q.
            # Minus sign appears because this calculates energy going into shell Q from K, but we want the opposite: energy going into shell K from Q.

    # Ensemble average
    T = np.asnumpy(np.mean(T,axis=0))

    # Writes to file
    with open(odir+'/shelltrans.'+f'{int(dump):04}'+'.txt', 'w') as f:
        f.write("# K = "+" ".join(str(K) for K in Klist)+"\n")
        for iK in range(len(Klist)):
            f.write(" ".join(f"{T[iK,Q]:24.15E}" for Q in range(nshell))+"\n")

    return

def shell_transfer_AE(ps,dump,ka2,KX,KY,I,Kvals,Pvals,width=2.0):
    """
    Shell-to-shell transfer with SLIDING logarithmic bands, as in Fig. 8(b) of
    Aluie & Eyink, Phys. Fluids 21, 115108 (2009):

        T([K],[P]),   [K] = [K/width, K],   [P] = [P/width, P]

    for a few fixed K and a dense sweep of P. Successive P bands overlap, so
    this is a SCAN, not a decomposition: sum_P T([K],[P]) is meaningless (each
    mode is counted in many bands), and there is no flux or en_tran sum rule.
    Use shell_transfer for anything that has to add up.

    What does still hold, because it is a pairwise identity needing no
    partition: T([K],[P]) = -T([P],[K]), and T([K],[K]) = 0.

    Sign follows shell_transfer in this file, which is the opposite of the
    paper's: here sum_Q T = +en_tran. Negate before overlaying their Fig. 8(b).

    Cost is carried by K only: 6 transforms per K value, plus 2. The P sweep is
    masked sums over an array already in memory, so a dense sweep is nearly free.
    """
    Kvals = [float(K) for K in Kvals]
    Pvals = [float(P) for P in Pvals]
    kmag = np.sqrt(ka2)
    nK,nP = len(Kvals),len(Pvals)

    two = np.ones((n_half),dtype=Tf)
    two[1:] *= 2
    tmp = 1/n**4

    # Velocity, u = (dpsi/dy,-dpsi/dx), in spectral and in real space
    ux = derivk2(KY[None,:,:],ps,I[None,:,:])
    uy = -derivk2(KX[None,:,:],ps,I[None,:,:])
    ux_R = np.fft.irfftn(ux,axes=(1,2))
    uy_R = np.fft.irfftn(uy,axes=(1,2))

    T = np.zeros((Nens,nK,nP),dtype=Tf)

    for iK,K in enumerate(Kvals):
        # Band-pass the velocity to [K/width, K]
        cond = (kmag>Tf(K/width))&(kmag<=Tf(K))
        uxK = ux*cond[None,:,:]
        uyK = uy*cond[None,:,:]

        # Its four derivatives, in real space
        dxx = np.fft.irfftn(derivk2(KX[None,:,:],uxK,I[None,:,:]),axes=(1,2))
        dxy = np.fft.irfftn(derivk2(KY[None,:,:],uxK,I[None,:,:]),axes=(1,2))
        dyx = np.fft.irfftn(derivk2(KX[None,:,:],uyK,I[None,:,:]),axes=(1,2))
        dyy = np.fft.irfftn(derivk2(KY[None,:,:],uyK,I[None,:,:]),axes=(1,2))

        # Advection of the band-passed field, (u.grad)u_[K], back to spectral
        Gx = np.fft.rfftn(quad_plus(ux_R,dxx,uy_R,dxy),axes=(1,2))
        Gy = np.fft.rfftn(quad_plus(ux_R,dyx,uy_R,dyy),axes=(1,2))

        # Per-mode contribution to < u_[P] . (u.grad)u_[K] >
        trans_tmp = en_tran_calc(ux,Gx,two[None,None,:]) \
                  + en_tran_calc(uy,Gy,two[None,None,:])
        trans_tmp *= tmp

        # Sweep P. The bands overlap, so these are masked sums rather than a
        # partition: a mode contributes to every band that contains it.
        for iP,P in enumerate(Pvals):
            mP = (kmag>Tf(P/width))&(kmag<=Tf(P))
            T[:,iK,iP] = -np.sum(trans_tmp*mP[None,:,:],axis=(1,2))

    # Ensemble average, then one bulk copy to the host
    T = np.asnumpy(np.mean(T,axis=0))

    # Writes to file
    with open(odir+'/shelltrans_AE.'+f'{int(dump):04}'+'.txt', 'w') as f:
        f.write("# K = "+" ".join("%g"%K for K in Kvals)+"\n")
        f.write("# P = "+" ".join("%g"%P for P in Pvals)+"\n")
        for iK in range(nK):
            f.write(" ".join(f"{T[iK,iP]:24.15E}" for iP in range(nP))+"\n")

    return

def thetauuu_calc(ps,i_count,thetauuu,thetauuu_joint,scriptK,rhok,rhop,rhoq,Rkpq,Tkpq,indKX,indKY,indPX,indPY,indQX,indQY,kmag,pmag,qmag,triad_pair_list):
    """
    Updates the histogram for theta and scriptK, as well as updates the count for the averaging. 

    ARGUMENTS
     ps  : streamfunction
     triads : list of triads loaded at beginning of simulation
     i_count : count for statistics
     thetauuu : the PDF of the triad phases
     thetauuu_joint : the joint PDF of the triad phase pairs [REQUIRES 'triad_pairs_list.txt' in /ins/ folder]
     scriptK : the average value and variance of the K coefficient
     rhok : the average value and variance of rhok
     rhop : the average value and variance of rhop
     rhoq : the average value and variance of rhoq
     Rkpq : the average value and variance of rhok*rhop*rhoq
     Tkpq : the average value and variance of rhok*rhop*rhoq*cos(theta)
     ind*: array used to isolate triads through dot products (to avoid for-loops).
     *mag: magnitudes of triads
     triad_pair_list : list of triad pairs (neighboring triads), taken from 'triad_pairs_list.txt'.
    
    RETURNS
     [i_count,thetauuu,scriptK,rhok,rhop,rhoq,Rkpq,Tkpq]
    """    
    Ntriads = indKX.shape[0]
    
    tmp = 1/n**2

    # Update counter:
    i_count += 1

    # Build the bin centers
    dtheta = 2*np.pi/Nbins
    bins_centered = -np.pi + dtheta/2 + dtheta*np.arange(Nbins)

    # Isolate individual triad rhos and phis
    rhos = np.abs(ps)
    rhoks = np.abs(np.einsum('lik,ki->li',np.einsum('ij,ljk->lik', indKX, rhos),indKY)) # Need abs to prevent rho<0 due to sgn
    rhops = np.abs(np.einsum('lik,ki->li',np.einsum('ij,ljk->lik', indPX, rhos),indPY)) # Need abs to prevent rho<0 due to sgn
    rhoqs = np.abs(np.einsum('lik,ki->li',np.einsum('ij,ljk->lik', indQX, rhos),indQY)) # Need abs to prevent rho<0 due to sgn
    phis = np.angle(ps)
    phiks = np.einsum('lik,ki->li',np.einsum('ij,ljk->lik', indKX, phis),indKY)
    phips = np.einsum('lik,ki->li',np.einsum('ij,ljk->lik', indPX, phis),indPY)
    phiqs = np.einsum('lik,ki->li',np.einsum('ij,ljk->lik', indQX, phis),indQY)
    
    ####### thetauuu histograms
    ## Define thetauuu
    thetas = phiks+phips+phiqs
    thetas = thetas - 2*np.pi*np.round(thetas/np.pi/2) # From [-pi,pi]
    # For removing thetas where one or more rhos == 0.
    valid = np.abs(rhoks*rhoqs*rhops)>0
    _,valid_indices_tri = np.where(valid) # shape = Nens*Ntriads - N_removed
    # Shift thetas to the [0, 2pi) range
    shifted_thetas = (thetas + np.pi) % (2 * np.pi)
    # Find which 'bin' of the theta pdf it should go into and add one to the histogram
    # Compute bin indices
    bin_indices = np.floor(shifted_thetas / dtheta).astype(Ti) # shape = (Nens,Ntriads)

    ### 1D histograms
    ## Convert (Nbins,Ntriads) to one index
    # bincounting bin_indices would sum up all of the triads together into one PDF. 
    # We want to isolate different triads, but sum up triads that are the same over different ensemble members.
    # So if bin_index and valid_indices_tri are the same, we want them to be added to the same bin. However, we want to avoid 
    # the possibility of bin_index + valid_indices_tri being equal for different combinations of bin_index and 
    # valid_indices_tri. Therefore, we multiply bin_index by Ntriads. Note: values are spanned by 0 bin index + triad 0 
    # = flat_idx 0 to index 29 + triad Ntriad = 30*Ntriad = Nbin*Ntriad. Each bin in each triad has a unique ID.
    flat_idx = bin_indices[valid] * Ntriads + valid_indices_tri
    # Count with bincount (1D)
    counts = np.bincount(flat_idx, minlength=Nbins * Ntriads)
    # Reshape to (Nbins, Ntriads) and add to thetauuu
    thetauuu += counts.reshape((Nbins, Ntriads))

    ### Joint histograms
    if not np.any(np.isnan(triad_pair_list)):
        Npairs = triad_pair_list.shape[0]

        # Triad indices for each pair (shape = (Npairs))
        triad1 = triad_pair_list[:, 0]
        triad2 = triad_pair_list[:, 1]
        
        # Bin index for each pair (shape = (Nens,Npairs))
        bin1 = bin_indices[:, triad1]
        bin2 = bin_indices[:, triad2]
        
        # A pair is valid only if BOTH triads are valid (shape = (Nens,Npairs))
        valid_pairs = valid[:, triad1] & valid[:, triad2]
        
        # Keep only valid pair contributions. (flattens, shape = (Nens*Npairs-Npairs_removed))
        bin1 = bin1[valid_pairs]
        bin2 = bin2[valid_pairs]
        
        # Flatten valid_pairs
        _,valid_pair_inds = np.where(valid_pairs) # shape = Nens*Npairs-Npairs_removed
        
        ## Convert (Nbins,Nbins,Ntriads) to one index
        flat_idx = (bin1*Nbins+bin2)*Npairs+valid_pair_inds
        
        # Histogram all three dimensions simultaneously
        counts = np.bincount(flat_idx,minlength=Nbins * Nbins * Npairs)
        
        # Reshape back to (Nbins, Nbins, Npairs)
        thetauuu_joint += counts.reshape(Nbins, Nbins, Npairs)
    
    ####### ScriptK average
    scriptK_tmp = scriptK_calc(kmag[None,:],pmag[None,:],qmag[None,:],rhoks,rhops,rhoqs)
    # Normalize based on grid
    scriptK_tmp = scriptK_tmp * tmp
    # Calculate ensemble mean
    scriptK_tmp = np.mean(scriptK_tmp,axis=0)
    
    ## Calculate the time mean of ensemble mean
    scriptK_avg_tmp = scriptK[0,:] + (scriptK_tmp - scriptK[0,:])/i_count
    
    ## Update the time variance of the ensemble mean
    scriptK[1,:] = scriptK[1,:] + ((scriptK_tmp-scriptK[0,:])*(scriptK_tmp-scriptK_avg_tmp) - scriptK[1,:])/i_count
    
    ## Update the mean
    scriptK[0,:] = scriptK_avg_tmp

    ######### rhos, R, and T averages
    # Calculate products on the GPU, and make sure to normalize based on grid
    # rhok_tmp = tmp * rhoks
    # rhop_tmp = tmp * rhops
    # rhoq_tmp = tmp * rhoqs
    # Rkpq_tmp = rhok_tmp * rhop_tmp * rhoq_tmp
    # Tkpq_tmp = Rkpq_tmp * np.cos(thetas)
    rhok_tmp,rhop_tmp,rhoq_tmp,Rkpq_tmp,Tkpq_tmp = averages_calc(rhoks,rhops,rhoqs,thetas,tmp)

    # Calculate ensemble mean
    rhok_tmp = np.mean(rhok_tmp,axis=0)
    rhop_tmp = np.mean(rhop_tmp,axis=0)
    rhoq_tmp = np.mean(rhoq_tmp,axis=0)
    Rkpq_tmp = np.mean(Rkpq_tmp,axis=0)
    Tkpq_tmp = np.mean(Tkpq_tmp,axis=0)
    
    ## Calculate the time mean of ensemble mean
    rhok_avg_tmp = rhok[0,:] + (rhok_tmp - rhok[0,:])/i_count
    rhop_avg_tmp = rhop[0,:] + (rhop_tmp - rhop[0,:])/i_count
    rhoq_avg_tmp = rhoq[0,:] + (rhoq_tmp - rhoq[0,:])/i_count
    Rkpq_avg_tmp = Rkpq[0,:] + (Rkpq_tmp - Rkpq[0,:])/i_count
    Tkpq_avg_tmp = Tkpq[0,:] + (Tkpq_tmp - Tkpq[0,:])/i_count
    
    ## Update the time variance of the ensemble mean
    rhok[1,:] = rhok[1,:] + ((rhok_tmp-rhok[0,:])*(rhok_tmp-rhok_avg_tmp) - rhok[1,:])/i_count
    rhop[1,:] = rhop[1,:] + ((rhop_tmp-rhop[0,:])*(rhop_tmp-rhop_avg_tmp) - rhop[1,:])/i_count
    rhoq[1,:] = rhoq[1,:] + ((rhoq_tmp-rhoq[0,:])*(rhoq_tmp-rhoq_avg_tmp) - rhoq[1,:])/i_count
    Rkpq[1,:] = Rkpq[1,:] + ((Rkpq_tmp-Rkpq[0,:])*(Rkpq_tmp-Rkpq_avg_tmp) - Rkpq[1,:])/i_count
    Tkpq[1,:] = Tkpq[1,:] + ((Tkpq_tmp-Tkpq[0,:])*(Tkpq_tmp-Tkpq_avg_tmp) - Tkpq[1,:])/i_count
    
    ## Update the mean
    rhok[0,:] = rhok_avg_tmp
    rhop[0,:] = rhop_avg_tmp
    rhoq[0,:] = rhoq_avg_tmp
    Rkpq[0,:] = Rkpq_avg_tmp
    Tkpq[0,:] = Tkpq_avg_tmp

    return i_count,thetauuu,thetauuu_joint,scriptK,rhok,rhop,rhoq,Rkpq,Tkpq

# def corr_check(ps,time,ka2,KX,KY,I,indKX_ts,indKY_ts,indPX_ts,indPY_ts,indQX_ts,indQY_ts,kmag_ts,pmag_ts,qmag_ts,qxp_ts):
#     """
#     Calculates theta, dt(theta), the 'noise term' and scriptK for a set of triads, and writes these values to a time series file.

#     ARGUMENTS
#      ps  : streamfunction
#      time: time
#      ka2: the square of the wave vector
#      KX : wave-vector kx
#      KY : wave-vector ky
#      I : Imaginary matrix.
#      ind*: array used to isolate triads through dot products (to avoid for-loops).
#      *mag: magnitudes of triads

#     RETURNS
#      Nothing. Saves to file.
#     """
#     Ntriads_ts = indKX_ts.shape[0]

#     # Define the time series variable
#     corr_dat = np.zeros((4,Nens,Ntriads_ts),dtype=Tf)

#     # Normalization
#     tmp = 1/n**2

#     # For calculating dt(theta), to be used for the noise term.
#     nl = laplak2(ps,ka2[None,:,:]) # Makes -w_2D
#     nl = poisson(ps,nl,ka2,KX,KY,I) # Makes -curl(u_2D x w_2D)
#     dphidt = dphi_dt(ps,nl,ka2[None,:,:],kmax,I[None,:,:])

#     # Isolate individual triad rhos and phis
#     rhos = np.abs(ps)
#     rhoks = np.abs(np.einsum('lik,ki->li',np.einsum('ij,ljk->lik', indKX_ts, rhos),indKY_ts)) # Need abs to prevent rho<0 due to sgn
#     rhops = np.abs(np.einsum('lik,ki->li',np.einsum('ij,ljk->lik', indPX_ts, rhos),indPY_ts)) # Need abs to prevent rho<0 due to sgn
#     rhoqs = np.abs(np.einsum('lik,ki->li',np.einsum('ij,ljk->lik', indQX_ts, rhos),indQY_ts)) # Need abs to prevent rho<0 due to sgn
#     phis = np.angle(ps)
#     phiks = np.einsum('lik,ki->li',np.einsum('ij,ljk->lik', indKX_ts, phis),indKY_ts)
#     phips = np.einsum('lik,ki->li',np.einsum('ij,ljk->lik', indPX_ts, phis),indPY_ts)
#     phiqs = np.einsum('lik,ki->li',np.einsum('ij,ljk->lik', indQX_ts, phis),indQY_ts)
#     dt_phiks = np.einsum('lik,ki->li',np.einsum('ij,ljk->lik', indKX_ts, dphidt),indKY_ts)
#     dt_phips = np.einsum('lik,ki->li',np.einsum('ij,ljk->lik', indPX_ts, dphidt),indPY_ts)
#     dt_phiqs = np.einsum('lik,ki->li',np.einsum('ij,ljk->lik', indQX_ts, dphidt),indQY_ts)

#     # Define thetauuu
#     theta = phiks + phips + phiqs
#     theta = theta - 2*np.pi*np.round(theta/np.pi/2) # From [-pi,pi]
#     corr_dat[0,:] = theta

#     # # Define triad energy
#     R_tr = np.abs(rhoks*rhops*rhoqs)*tmp**3 # Normalizing based on grid
#     corr_dat[1,:] = R_tr

#     # Define coefficient scriptK (in front of self-interaction term)
#     scriptK_tmp = scriptK_calc(kmag_ts[None,:],pmag_ts[None,:],qmag_ts[None,:],rhoks,rhops,rhoqs)
#     # Multilpy by -qxp to make it the coefficient of dt(theta)
#     scriptK_tmp = -qxp_ts[None,:] * scriptK_tmp
#     # Normalize based on grid
#     scriptK_tmp = scriptK_tmp * tmp
#     corr_dat[2,:] = scriptK_tmp  

#     # Define d theta / dt (to be used for noise calculation)
#     dt_theta = dt_phiks + dt_phips + dt_phiqs # No need to make periodic
#     corr_dat[3,:] = dt_theta

#     # Open file in append mode and write data
#     with open("triad_energy_phase.txt", "a") as f:
#         formatted_data = " ".join(f"{x:23.14E}" for x in np.hstack(([time], corr_dat.flatten())))
#         f.write(formatted_data + "\n")
    
#     return

