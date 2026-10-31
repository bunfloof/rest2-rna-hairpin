"""Small NumPy MBAR implementation for audited pilot energy matrices.

Implements Shirts and Chodera (2008), not a new estimator. Energies are
dimensionless u=U/(RT); columns are samples, rows are thermodynamic states.
Numerical convergence and overlap do not establish conformational convergence.
"""
import numpy as np

def logsumexp(x,axis):
    a=np.max(x,axis=axis,keepdims=True)
    return np.squeeze(a+np.log(np.sum(np.exp(x-a),axis=axis,keepdims=True)),axis=axis)

def solve_mbar(u_kn,N_k,tol=1e-10,maxiter=50000):
    u=np.asarray(u_kn,dtype=float);raw_counts=np.asarray(N_k,dtype=float)
    if (u.ndim!=2 or raw_counts.ndim!=1 or len(raw_counts)!=len(u)
            or not np.isfinite(raw_counts).all() or np.any(raw_counts<=0)
            or np.any(raw_counts!=np.floor(raw_counts))
            or np.any(raw_counts>u.shape[1])):
        raise ValueError('Sample counts must be finite positive integers, one per state')
    N=raw_counts.astype(np.int64)
    if sum(int(n) for n in N)!=u.shape[1]:
        raise ValueError('Require finite KxN energies and positive sample counts summing to N')
    if not np.isfinite(u).all():raise ValueError('Nonfinite reduced energies')
    f=np.zeros(len(N));logN=np.log(N)
    for iteration in range(maxiter):
        den=logsumexp(logN[:,None]+f[:,None]-u,axis=0)
        new=-logsumexp(-u-den[None,:],axis=1);new-=new[0]
        error=float(np.max(np.abs(new-f)))
        f=new
        if error<tol:break
    else:raise RuntimeError(f'MBAR did not converge; residual {error}')
    den=logsumexp(logN[:,None]+f[:,None]-u,axis=0)
    W=np.exp(f[None,:]-u.T-den[:,None])
    overlap=(W.T@W)*N[None,:]
    # Similarity transform makes the eigenproblem symmetric and numerically real.
    sym=(np.sqrt(N)[:,None]*(W.T@W))*np.sqrt(N)[None,:]
    eig=np.linalg.eigvalsh(sym)[::-1]
    return {'f_k':f,'weights_nk':W,'overlap_matrix':overlap,
            'overlap_eigenvalues':eig,'overlap_spectral_gap':float(1-eig[1]) if len(eig)>1 else 1.,
            'effective_sample_size_by_state':1/np.sum(W*W,axis=0),
            'iterations':iteration+1,'fixed_point_residual':error,
            'maximum_weight_normalization_error':float(np.max(np.abs(W.sum(axis=0)-1))),
            'inference_limit':'These diagnostics test energy-space overlap, not equilibration of unsampled conformations.'}

def statistical_inefficiency(values):
    x=np.asarray(values,dtype=float)
    if x.ndim!=1 or len(x)<8 or not np.isfinite(x).all():raise ValueError('Need finite timeseries length >=8')
    x=x-x.mean();v=float(x@x)
    if v==0:return 1.
    n=len(x);m=1<<(2*n-1).bit_length()
    ft=np.fft.rfft(x,m);corr=np.fft.irfft(ft*ft.conj(),m)[:n]/v
    # Initial-positive paired autocorrelation sum; finite-series taper retained.
    accum=0.
    for lag in range(1,n-1,2):
        pair=float(corr[lag]+corr[lag+1])
        if pair<=0:break
        accum+=pair
    return max(1.,1+2*accum)

def block_bootstrap(u_by_origin,block_lengths,n_bootstrap=200,seed=123):
    """Resample contiguous blocks independently within each sampled state.

    This estimates within-run sampling error conditional on observed states.
    Independent-replica disagreement must be assessed separately.
    """
    rng=np.random.default_rng(seed);arrays=[np.asarray(x,float) for x in u_by_origin]
    K=len(arrays)
    if len(block_lengths)!=K or any(a.ndim!=2 or a.shape[0]!=K for a in arrays):
        raise ValueError('One KxN matrix per origin state required')
    draws=[]
    for _ in range(n_bootstrap):
        sampled=[]
        for a,b in zip(arrays,block_lengths):
            n=a.shape[1];b=int(b)
            if b<1 or b>n//2:raise ValueError('Block length must allow at least two blocks')
            starts=rng.integers(0,n-b+1,size=int(np.ceil(n/b)))
            ix=np.concatenate([np.arange(s,s+b) for s in starts])[:n]
            sampled.append(a[:,ix])
        result=solve_mbar(np.concatenate(sampled,axis=1),[a.shape[1] for a in sampled])
        draws.append(result['f_k'])
    return np.asarray(draws)
