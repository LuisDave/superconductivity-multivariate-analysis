"""Ejecuta el flujo completo y guarda resultados sin abrir notebooks."""
import os
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[name]='2'
import json
import numpy as np
import pandas as pd
from src.data import ROOT,TARGET,load_data
from src.analysis import lda_analysis,pca_analysis,factor_analysis,regression_analysis,pca_experiments
from src.visualization import figures

def main():
    t=ROOT/'outputs/tables'; f=ROOT/'outputs/figures'; t.mkdir(parents=True,exist_ok=True); f.mkdir(parents=True,exist_ok=True)
    df,g,ids,tr,te,audit=load_data(); X=df.drop(columns=TARGET); y=df[TARGET].to_numpy()
    def table(name,obj): obj.to_csv(t/f'{name}.csv',index=True)
    split=np.full(len(df),'train',dtype=object); split[te]='test'
    table('data_audit',pd.Series(audit,name='value')); table('descriptive_statistics',df.describe().T); table('correlation_train',X.iloc[tr].corr())
    table('split_manifest',pd.DataFrame({'source_row':ids,'group':g,'split':split,'critical_temp':y})); print('Datos:',audit,flush=True)
    lda=lda_analysis(X,y,g,tr,te); print('LDA:',lda['metrics'],flush=True)
    table('lda_metrics',pd.Series(lda['metrics'],name='value')); table('lda_report',lda['report']); table('lda_confusion',pd.DataFrame(lda['confusion'],index=['low','mid','high'],columns=['low','mid','high'])); table('lda_scalings',lda['scalings']); table('lda_variance',pd.Series(lda['variance'],index=['LD1','LD2'],name='ratio')); table('lda_cv',pd.Series(lda['cv'],name='balanced_accuracy'))
    table('lda_scores',pd.DataFrame({'source_row':ids,'split':split,'class':lda['classes'],'LD1':lda['scores'][:,0],'LD2':lda['scores'][:,1]}))
    pca=pca_analysis(X,tr); print('PCA:',pca['k'],flush=True); table('pca_variance',pca['variance']); table('pca_loadings',pca['loadings']); table('pca_weights',pd.DataFrame(pca['model'].components_.T,index=X.columns,columns=pca['loadings'].columns)); table('pca_scores',pd.DataFrame(pca['scores'][:,:pca['k']],index=ids,columns=pca['loadings'].columns[:pca['k']]))
    fa=factor_analysis(X,pca['Z'],tr); print('FA:',fa['k'],fa['adequacy'],fa['converged'],flush=True)
    table('factor_adequacy',pd.DataFrame({'full':fa['full_adequacy'],'filtered':fa['adequacy']})); table('factor_removed',fa['removed']); table('factor_msa',fa['msa']); table('factor_parallel',fa['parallel']); table('factor_loadings',fa['loadings']); table('factor_communalities',fa['communalities']); table('factor_scores',pd.DataFrame(fa['scores'],index=ids,columns=fa['loadings'].columns)); table('factor_fit',pd.Series({'iterations':fa['model'].n_iter_,'converged':fa['converged'],'off_diagonal_residual_rms':fa['residual_rms']},name='value'))
    table('scaler_parameters',pd.DataFrame({'mean':pca['scaler'].mean_,'scale':pca['scaler'].scale_},index=X.columns)); table('factor_center',pd.Series(fa['model'].mean_,index=fa['selected'],name='center'))
    reg=regression_analysis(X,y,g,tr,te,fa,pca); print('Regresión:',reg['comparisons'],flush=True); table('regression_metrics',reg['comparisons']); table('regression_coefficients',reg['coeff']); table('regression_vif',reg['vif']); table('regression_diagnostics',pd.Series(reg['diagnostics'],name='value')); table('regression_predictions',pd.DataFrame({'source_row':ids[te],'observed_K':y[te],'predicted_K':reg['pred'],'residual_K':reg['resid']})); (t/'regression_summary.txt').write_text(reg['summary'],encoding='utf-8')
    exp=pca_experiments(X,y,g,tr,te,pca); print('Experimentos:',exp['best'],flush=True)
    for key in ['thresholds','contrib','scaling','bootstrap','cv']: table(f'pca_experiment_{key}',exp[key])
    table('pca_experiment_best',pd.Series(exp['best'],name='value'))
    figures(X,y,tr,te,lda,pca,fa,reg,exp,f)
    summary={'audit':audit,'lda':lda['metrics'],'lda_variance':lda['variance'].tolist(),'pca':{'components':pca['k'],'variance':float(pca['variance'].cumulative.iloc[pca['k']-1])},'factor':{'selected_features':len(fa['selected']),'factors':fa['k'],'adequacy':fa['adequacy'],'full_adequacy':fa['full_adequacy'],'converged':bool(fa['converged']),'residual_rms':fa['residual_rms']},'regression':{'metrics':reg['comparisons'].to_dict(orient='index'),'diagnostics':reg['diagnostics'],'coefficients':reg['coeff'].coefficient.to_dict()},'pca_experiments':exp['best']}
    (t/'run_summary.json').write_text(json.dumps(summary,indent=2,default=lambda x:x.item() if isinstance(x,np.generic) else str(x),allow_nan=False),encoding='utf-8'); print('Resultados guardados.',flush=True)
if __name__=='__main__': main()
