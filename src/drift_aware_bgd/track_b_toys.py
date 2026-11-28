"""Analytically identifiable, CPU-only Bayesian and stability experiments."""
from __future__ import annotations
import math
import numpy as np


def gaussian_kl(mu,v,pmean,pcov):
    """KL(diagonal q || full p), not symmetric."""
    precision=np.linalg.inv(pcov)
    diff=pmean-mu
    return float(.5*(np.dot(np.diag(precision),v)+diff@precision@diff-len(mu)
                       +np.linalg.slogdet(pcov)[1]-np.log(v).sum()))


def exact_update(mu,P,X,y,noise_var):
    precision=np.linalg.inv(P)+X.T@X/noise_var
    cov=np.linalg.inv(precision)
    return cov@(np.linalg.solve(P,mu)+X.T@y/noise_var),cov


def diag_vi_update(mu,v,X,y,noise_var):
    """Exact reverse-KL projection of the posterior for a diagonal prior."""
    m,P=exact_update(mu,np.diag(v),X,y,noise_var)
    return m,1/np.diag(np.linalg.inv(P))


def bgd_update(mu,v,X,y,noise_var,eta=1.,rng=None,K=10,antithetic=False):
    H=X.T@X/noise_var;b=X.T@y/noise_var;s=np.sqrt(v)
    if rng is None:
        g=H@mu-b;h=np.diag(H)*s
    else:
        if antithetic and K%2:
            raise ValueError("Even MC budget required")
        eps=rng.standard_normal((K//2 if antithetic else K,len(mu)))
        if antithetic:eps=np.concatenate((eps,-eps))
        grads=(mu+eps*s)@H.T-b
        g=grads.mean(axis=0);h=(grads*eps).mean(axis=0)
    with np.errstate(over="ignore",invalid="ignore",divide="ignore"):
        new_mu=mu-eta*v*g
        new_v=(s*np.exp(-np.arcsinh(s*h/2)))**2
    if not (np.isfinite(new_mu).all() and np.isfinite(new_v).all() and (new_v>0).all()):
        raise FloatingPointError("Nonfinite toy BGD posterior")
    return new_mu,new_v


def predictive_scores(mu,P,X,y,noise_var):
    mean=X@mu
    v=noise_var+np.einsum("ni,ij,nj->n",X,P,X)
    nll=.5*np.mean(np.log(2*np.pi*v)+(y-mean)**2/v)
    mse=np.mean((y-mean)**2)
    return float(nll),float(mse)


def regression_trial(seed,dim,correlation,scenario,K=10,steps=120,reverse=False):
    rng=np.random.default_rng(seed)
    C=(1-correlation)*np.eye(dim)+correlation*np.ones((dim,dim))
    A=rng.normal(size=dim);B=-A
    truth=[];batches=[];holdout=[]
    for t in range(steps):
        if scenario=="stationary":w=0.
        elif scenario=="abrupt":w=float(t>=steps//2)
        elif scenario=="gradual":w=float(np.clip((t-steps*.3)/(steps*.4),0,1))
        elif scenario=="recurrence":w=float(steps//3<=t<2*steps//3)
        else:raise ValueError("Unknown toy scenario")
        target=(1-w)*A+w*B;truth.append(target)
        X=rng.multivariate_normal(np.zeros(dim),C,4)
        y=X@target+rng.normal(size=4)
        batches.append((X,y))
        Xe=rng.multivariate_normal(np.zeros(dim),C,64)
        holdout.append((Xe,Xe@target+rng.normal(size=64)))
    if reverse:
        batches.reverse();holdout.reverse();truth.reverse()
    prior=np.eye(dim)*.04
    m=np.zeros(dim);P=prior.copy()
    methods={n:(np.zeros(dim),np.diag(prior).copy()) for n in
             ("diagonal_vi","bgd_expectation","bgd_mc","bgd_antithetic")}
    method_rng={k:np.random.default_rng(seed+1009) for k in methods}
    outcomes={k:{"steps":0,"nll":[],"mse":[],"kl_to_exact_static":[],"mean_error":[],"covariance_error":[],"failure_step":None}
              for k in ["exact_static",*methods]}
    for i,((X,y),(Xe,ye)) in enumerate(zip(batches,holdout),1):
        m,P=exact_update(m,P,X,y,1.)
        nll,mse=predictive_scores(m,P,Xe,ye,1.)
        e=outcomes["exact_static"];e["steps"]=i;e["nll"].append(nll);e["mse"].append(mse)
        for name,(u,v) in methods.items():
            e=outcomes[name]
            if e["failure_step"] is not None:continue
            try:
                if name=="diagonal_vi":u,v=diag_vi_update(u,v,X,y,1.)
                elif name=="bgd_expectation":u,v=bgd_update(u,v,X,y,1.)
                else:u,v=bgd_update(u,v,X,y,1.,rng=method_rng[name],K=K,antithetic=name=="bgd_antithetic")
                methods[name]=(u,v)
                nll,mse=predictive_scores(u,np.diag(v),Xe,ye,1.)
                values=(nll,mse,gaussian_kl(u,v,m,P),float(np.linalg.norm(u-m)),
                        float(np.linalg.norm(np.diag(v)-P)))
                if not all(math.isfinite(x) for x in values):raise FloatingPointError("Nonfinite metric")
                for key,value in zip(("nll","mse","kl_to_exact_static","mean_error","covariance_error"),values):
                    e[key].append(value)
                e["steps"]=i
            except (FloatingPointError,OverflowError,np.linalg.LinAlgError):
                e["failure_step"]=i
    out=[]
    for name,e in outcomes.items():
        row={"seed":seed,"dim":dim,"correlation":correlation,"scenario":scenario,
             "reverse_order":reverse,"K":K,"method":name,"steps":e["steps"],"failure_step":e["failure_step"]}
        for key in ("nll","mse","kl_to_exact_static","mean_error","covariance_error"):
            arr=e[key];row["mean_"+key]=float(np.mean(arr)) if arr else None
            row["final_"+key]=float(arr[-1]) if arr else None
        out.append(row)
    return out


def quadratic_estimator(seed=123,draws=20000):
    rng=np.random.default_rng(seed);out=[]
    for a in (.1,1.,10.):
        for sigma in (.03,.2,1.):
            for displacement in (0.,.5,2.):
                for K in (2,10,20,50):
                    eps=rng.standard_normal((draws,K))
                    h=(a*(displacement+sigma*eps)*eps).mean(1)
                    pair=np.concatenate((eps[:,:K//2],-eps[:,:K//2]),axis=1)
                    anti=(a*(displacement+sigma*pair)*pair).mean(1)
                    out.append({"a":a,"sigma":sigma,"displacement":displacement,"K":K,
                      "expected_h":a*sigma,"analytic_variance":a*a*(displacement**2+2*sigma**2)/K,
                      "mc_mean":float(h.mean()),"mc_variance":float(h.var(ddof=1)),
                      "negative_frequency":float((h<0).mean()),
                      "antithetic_variance":float(anti.var(ddof=1)),
                      "antithetic_negative_frequency":float((anti<0).mean())})
    return out


def quadratic_dynamics(seed=234):
    out=[]
    for a in (1.,10.,100.):
        for eta in (.01,.1,1.):
            for sigma0 in (.03,.2,.6):
                for mode in ("exact","mc2","mc10","antithetic10"):
                    rng=np.random.default_rng(seed);m=2.;s=sigma0;failure=None
                    max_std=s;max_abs_mean=abs(m);negative=0
                    for t in range(100):
                        try:
                            if mode=="exact":g=a*m;h=a*s
                            else:
                                K=2 if mode=="mc2" else 10
                                eps=rng.standard_normal(K//2 if mode=="antithetic10" else K)
                                if mode=="antithetic10":eps=np.concatenate([eps,-eps])
                                g=float((a*(m+s*eps)).mean());h=float((a*(m+s*eps)*eps).mean())
                            negative+=int(h<0)
                            m=m-eta*s*s*g;s=s*math.exp(-math.asinh(s*h/2))
                            if not (math.isfinite(m) and math.isfinite(s)) or s<=0:raise FloatingPointError()
                            max_std=max(max_std,s);max_abs_mean=max(max_abs_mean,abs(m))
                        except (OverflowError,FloatingPointError,ValueError):
                            failure=t+1;break
                    out.append({"curvature":a,"eta":eta,"std_init":sigma0,"mode":mode,
                                "initial_mean_contraction":0<eta*a*sigma0**2<2,
                                "failure_step":failure,"negative_h_count":negative,
                                "max_std":max_std,"max_abs_mean":max_abs_mean,
                                "final_abs_mean":abs(m) if failure is None else None})
    return out


def binary_bayes_risk(joint):
    p=np.asarray(joint,dtype=float)
    if p.shape!=(2,2) or np.any(p<0) or not np.isclose(p.sum(),1):raise ValueError("Expected normalized binary joint")
    return float(np.minimum(p[:,0],p[:,1]).sum())


def limits_examples():
    # Row=x, column=y. All distributions exactly specified, no estimator.
    A=np.array([[.45,.05],[.05,.45]])
    cov=np.array([[.81,.09],[.01,.09]])  # same P(y|x), changed P(x)
    conditional=np.array([[.05,.45],[.45,.05]])  # same P(x), reversed conditional
    # Keep P(x|y) fixed, change prior to .8/.2.
    prior=np.array([[.72,.02],[.08,.18]])
    out=[]
    for name,B in (("covariate",cov),("conditional",conditional),("label_prior",prior)):
        sep=.5*(binary_bayes_risk(A)+binary_bayes_risk(B))
        joint=binary_bayes_risk((A+B)/2)
        frozen=A.argmax(axis=1)
        out.append({"scenario":name,"P_A":A.tolist(),"P_B":B.tolist(),
                    "joint_tv":float(.5*np.abs(A-B).sum()),"separate_risk":sep,
                    "joint_risk":joint,"incompatibility":joint-sep,
                    "A_optimal_frozen_risk_on_B":float(sum(B[i,1-frozen[i]] for i in range(2)))})
    return out


def repeated_data(seed=345):
    rng=np.random.default_rng(seed);truth=1.;out=[]
    for unique in (1,4,16,64):
        x=rng.normal(size=unique);y=x*truth+rng.normal(size=unique)
        repeats=64//unique;xx=np.tile(x,repeats);yy=np.tile(y,repeats)
        naive_m,naive_P=exact_update(np.zeros(1),np.eye(1),xx[:,None],yy,1.)
        lawful_m,lawful_P=exact_update(np.zeros(1),np.eye(1),x[:,None],y,1.)
        out.append({"unique_observations":unique,"presentations":len(xx),
                    "naive_independence_variance":float(naive_P[0,0]),
                    "unique_evidence_variance":float(lawful_P[0,0]),
                    "naive_mean":float(naive_m[0]),"unique_mean":float(lawful_m[0]),
                    "caveat":"Duplicated same-noise observations are not independent evidence"})
    return out


def run_all_toys():
    rows=[]
    for seed in range(111,116):
        for dim in (1,4,16):
            for rho in ((0.,) if dim==1 else (0.,.9)):
                for scenario in ("stationary","abrupt","gradual","recurrence"):
                    rows.extend(regression_trial(seed,dim,rho,scenario))
        rows.extend(regression_trial(seed,4,.9,"stationary",reverse=True))
    return {"schema":"track-b-toy-evidence-v1",
            "scope":"Analytical/static exact Bayesian reference; not optimal dynamic filtering",
            "regression":rows,"quadratic_estimator":quadratic_estimator(),
            "quadratic_dynamics":quadratic_dynamics(),"fundamental_limits":limits_examples(),
            "repeated_data":repeated_data()}
