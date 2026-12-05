"""Modelos multivariados y experimentos. Todas las transformaciones se ajustan en train."""
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.decomposition import PCA, FactorAnalysis
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.model_selection import GroupKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LinearRegression
from sklearn.dummy import DummyRegressor, DummyClassifier
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score, classification_report,
                             confusion_matrix, r2_score, mean_absolute_error, mean_squared_error)
import statsmodels.api as sm
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.stattools import jarque_bera, durbin_watson
from statsmodels.stats.outliers_influence import variance_inflation_factor
from .data import SEED, CLASSES, temperature_class


def metrics(y, pred):
    return {'r2':r2_score(y,pred), 'mae_K':mean_absolute_error(y,pred), 'rmse_K':np.sqrt(mean_squared_error(y,pred))}


def lda_analysis(X, y, groups, tr, te):
    c = temperature_class(y)
    pipe = make_pipeline(StandardScaler(), LinearDiscriminantAnalysis(solver='svd', n_components=2))
    pipe.fit(X.iloc[tr], c[tr]); pred=pipe.predict(X.iloc[te]); scores=pipe.transform(X)
    cv = GroupKFold(5)
    cv_acc = cross_val_score(pipe, X.iloc[tr], c[tr], groups=groups[tr], cv=cv, scoring='balanced_accuracy')
    dummy=DummyClassifier(strategy='most_frequent').fit(X.iloc[tr],c[tr]).predict(X.iloc[te])
    model=pipe[-1]
    return dict(scores=scores, classes=c, pred=pred, variance=model.explained_variance_ratio_,
                scalings=pd.DataFrame(model.scalings_[:,:2], index=X.columns, columns=['LD1','LD2']),
                report=pd.DataFrame(classification_report(c[te],pred,labels=[0,1,2],target_names=CLASSES,output_dict=True,zero_division=0)).T,
                confusion=confusion_matrix(c[te],pred,labels=[0,1,2]), cv=cv_acc,
                metrics={'accuracy':accuracy_score(c[te],pred),'balanced_accuracy':balanced_accuracy_score(c[te],pred),
                         'macro_f1':f1_score(c[te],pred,average='macro'),'dummy_balanced_accuracy':balanced_accuracy_score(c[te],dummy),
                         'cv_balanced_accuracy_mean':cv_acc.mean(),'cv_balanced_accuracy_sd':cv_acc.std(ddof=1)})


def pca_analysis(X,tr):
    scaler=StandardScaler().fit(X.iloc[tr]); Z=scaler.transform(X)
    model=PCA(svd_solver='full').fit(Z[tr]); scores=model.transform(Z)
    ratio=model.explained_variance_ratio_; k=int(np.searchsorted(np.cumsum(ratio),.90)+1)
    names=[f'PC{i+1}' for i in range(len(ratio))]
    load=pd.DataFrame(model.components_.T*np.sqrt(model.explained_variance_), index=X.columns, columns=names)
    return dict(Z=Z,model=model,scores=scores,k=k,loadings=load,scaler=scaler,
                variance=pd.DataFrame({'component':names,'eigenvalue':model.explained_variance_,'ratio':ratio,'cumulative':ratio.cumsum()}))


def adequacy(Z):
    R=np.corrcoef(Z,rowvar=False); eig=np.linalg.eigvalsh(R); p=R.shape[0]
    if eig.min() <= 1e-10:
        return dict(kmo=None, bartlett_chi2=None, bartlett_p=None, min_eigen=float(eig.min()), condition=None),None
    inv=np.linalg.inv(R); partial=-inv/np.sqrt(np.outer(inv.diagonal(),inv.diagonal()))
    np.fill_diagonal(partial,0); np.fill_diagonal(R,0)
    r2=(R**2).sum(0); q2=(partial**2).sum(0)
    np.fill_diagonal(R,1); logdet=np.linalg.slogdet(R)[1]
    chi=-(len(Z)-1-(2*p+5)/6)*logdet; df=p*(p-1)//2
    return dict(kmo=float(r2.sum()/(r2+q2).sum()),bartlett_chi2=float(chi),bartlett_df=df,
                bartlett_p=float(stats.chi2.sf(chi,df)),min_eigen=float(eig.min()),condition=float(eig.max()/eig.min())),r2/(r2+q2)


def factor_analysis(X, Z, tr):
    # Filtro independiente de Tc; preserva el primer descriptor según orden de origen.
    corr=np.abs(np.corrcoef(Z[tr],rowvar=False)); selected=[]; removed=[]
    for j,name in enumerate(X.columns):
        if selected and corr[j,selected].max() >= .95:
            i=selected[int(np.argmax(corr[j,selected]))]; removed.append((name,X.columns[i],corr[j,i]))
        else: selected.append(j)
    # Eliminar dependencias lineales residuales si impiden una inversión fiable.
    while np.linalg.eigvalsh(np.corrcoef(Z[tr][:,selected],rowvar=False)).min() < 1e-6:
        R=np.corrcoef(Z[tr][:,selected],rowvar=False); _,v=np.linalg.eigh(R)
        j=int(np.argmax(abs(v[:,0]))); i=selected.pop(j); removed.append((X.columns[i],'dependencia lineal',np.nan))
    A=Z[:,selected]; info, msa=adequacy(A[tr]); full,_=adequacy(Z[tr]); names=X.columns[selected]
    # Horn: comparar espectro observado contra percentil 95 de 40 matrices permutadas.
    rng=np.random.default_rng(SEED); observed=np.linalg.eigvalsh(np.corrcoef(A[tr],rowvar=False))[::-1]
    null=[]
    for _ in range(40):
        shuffled=np.column_stack([rng.permutation(col) for col in A[tr].T]); null.append(np.linalg.eigvalsh(np.corrcoef(shuffled,rowvar=False))[::-1])
    threshold=np.quantile(null,.95,axis=0); below=np.flatnonzero(observed<=threshold)
    k=max(1,int(below[0]) if len(below) else len(observed)-1)
    model=FactorAnalysis(n_components=k, rotation='varimax', svd_method='lapack', max_iter=3000, tol=.1, random_state=SEED).fit(A[tr])
    L=model.components_.T; labels=[f'F{i+1}' for i in range(k)]; scores=model.transform(A)
    common=(L**2).sum(1); residual=np.cov(A[tr],rowvar=False,ddof=0)-L@L.T-np.diag(model.noise_variance_)
    off=residual[~np.eye(len(selected),dtype=bool)]
    return dict(k=k,scores=scores,model=model,selected=names.tolist(),full_adequacy=full,adequacy=info,
                removed=pd.DataFrame(removed,columns=['removed','representative','abs_correlation']),
                msa=pd.Series(msa,index=names,name='msa'),loadings=pd.DataFrame(L,index=names,columns=labels),
                communalities=pd.DataFrame({'communality':common,'uniqueness':model.noise_variance_},index=names),
                parallel=pd.DataFrame({'factor':np.arange(1,len(observed)+1),'observed':observed,'null_p95':threshold}),
                residual_rms=float(np.sqrt(np.mean(off**2))), converged=model.n_iter_<model.max_iter)


def regression_analysis(X,y,groups,tr,te,fa,pca):
    S=pd.DataFrame(fa['scores'],columns=fa['loadings'].columns); design=sm.add_constant(S,has_constant='add')
    ols=sm.OLS(y[tr],design.iloc[tr]).fit(); robust=ols.get_robustcov_results(cov_type='cluster',groups=groups[tr])
    pred=np.asarray(ols.predict(design.iloc[te])); resid=y[te]-pred
    models={'mean_baseline':DummyRegressor(),'original_OLS':make_pipeline(StandardScaler(),LinearRegression()),
            'PCA_90_OLS':make_pipeline(StandardScaler(),PCA(n_components=.90,svd_solver='full'),LinearRegression())}
    comparisons={name:metrics(y[te],model.fit(X.iloc[tr],y[tr]).predict(X.iloc[te])) for name,model in models.items()}
    comparisons['factor_OLS']=metrics(y[te],pred)
    bp=het_breuschpagan(ols.resid,ols.model.exog); jb=jarque_bera(ols.resid)
    ci=robust.conf_int(); coeff=pd.DataFrame({'coefficient':robust.params,'cluster_se':robust.bse,'p_value':robust.pvalues,'ci_low':ci[:,0],'ci_high':ci[:,1]},index=design.columns)
    vif=pd.Series([variance_inflation_factor(design.iloc[tr].to_numpy(),i) for i in range(1,design.shape[1])],index=S.columns,name='VIF')
    return dict(pred=pred,resid=resid,comparisons=pd.DataFrame(comparisons).T,coeff=coeff,vif=vif,summary=robust.summary().as_text(),
                diagnostics={'train_r2':ols.rsquared,'train_adjusted_r2':ols.rsquared_adj,'train_f_classical':ols.fvalue,'train_f_p_classical':ols.f_pvalue,
                             'cluster_f':float(robust.fvalue),'cluster_f_p':float(robust.f_pvalue),'aic':ols.aic,'bic':ols.bic,
                             'breusch_pagan_p':bp[1],'jarque_bera_p':jb[1],'durbin_watson_row_order':durbin_watson(ols.resid),
                             'negative_test_predictions':int((pred<0).sum())})


def pca_experiments(X,y,groups,tr,te,pca):
    Z=pca['Z']; k=pca['k']; model=pca['model']; cumulative=pca['variance'].cumulative.to_numpy()
    thresholds=pd.DataFrame({'threshold':[.70,.80,.90,.95,.99]}); thresholds['components']=[np.searchsorted(cumulative,t)+1 for t in thresholds.threshold]
    thresholds['actual_ratio']=[cumulative[i-1] for i in thresholds.components]
    contrib=pd.Series(np.sum(model.components_[:k]**2*model.explained_variance_[:k,None],axis=0)/model.explained_variance_[:k].sum(),index=X.columns,name='contribution').sort_values(ascending=False)
    scaling=[]
    for scaler in [StandardScaler(),RobustScaler()]:
        a=scaler.fit_transform(X.iloc[tr]); m=PCA(svd_solver='full').fit(a); b=int(np.searchsorted(m.explained_variance_ratio_.cumsum(),.90)+1)
        scaling.append({'scaler':type(scaler).__name__,'components_90':b,'pc1_ratio':m.explained_variance_ratio_[0]})
    # Bootstrap por grupos: medir similitud de subespacios, invariante a signos y permutaciones.
    rng=np.random.default_rng(SEED); g=groups[tr]; unique=np.unique(g); positions={u:tr[g==u] for u in unique}; stable=[]
    basis=model.components_[:k].T
    for i in range(20):
        idx=np.concatenate([positions[u] for u in rng.choice(unique,len(unique),replace=True)])
        b=PCA(n_components=k,svd_solver='full').fit(StandardScaler().fit_transform(X.iloc[idx])).components_.T
        singular=np.linalg.svd(basis.T@b,compute_uv=False); stable.append({'replicate':i+1,'mean_squared_cosine':np.mean(singular**2),'max_angle_deg':np.degrees(np.arccos(np.clip(singular.min(),0,1)))})
    cv=[]
    for t in thresholds.threshold:
        pipeline=make_pipeline(StandardScaler(),PCA(n_components=float(t),svd_solver='full'),LinearRegression())
        values=-cross_val_score(pipeline,X.iloc[tr],y[tr],groups=groups[tr],cv=GroupKFold(5),scoring='neg_root_mean_squared_error')
        cv.append({'threshold':t,'cv_rmse_mean_K':values.mean(),'cv_rmse_sd_K':values.std(ddof=1),**{f'fold_{i+1}':v for i,v in enumerate(values)}})
    cv=pd.DataFrame(cv); best=float(cv.loc[cv.cv_rmse_mean_K.idxmin(),'threshold'])
    pipe=make_pipeline(StandardScaler(),PCA(n_components=best,svd_solver='full'),LinearRegression()).fit(X.iloc[tr],y[tr])
    return dict(thresholds=thresholds,contrib=contrib,scaling=pd.DataFrame(scaling),bootstrap=pd.DataFrame(stable),cv=cv,
                best={'threshold':best,'components':int(pipe[1].n_components_),**metrics(y[te],pipe.predict(X.iloc[te]))})
