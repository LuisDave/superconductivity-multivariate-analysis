"""Gráficas de exploración, reducción y validación."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats
from .data import CLASSES
plt.rcParams.update({'figure.dpi':120,'savefig.dpi':150,'axes.spines.top':False,'axes.spines.right':False,'font.size':10,'axes.titleweight':'bold'})
COLORS=['#287d8e','#e49b35','#8054a0']

def figures(X,y,tr,te,lda,pca,fa,reg,exp,folder):
    def new(size=(8,5)): return plt.subplots(figsize=size)
    def save(fig,name):
        fig.tight_layout(); fig.savefig(folder/f'{name}.png',bbox_inches='tight',facecolor='white'); plt.close(fig)
    def heat(arr,x,y,title,name,size,limit=1):
        fig,ax=new(size); im=ax.imshow(arr,aspect='auto',cmap='RdBu_r',vmin=-limit,vmax=limit); ax.set_xticks(range(len(x)),x,rotation=90,fontsize=7); ax.set_yticks(range(len(y)),y,fontsize=7); ax.set_title(title); fig.colorbar(im,ax=ax,shrink=.8); save(fig,name)
    def projection(scores,name,axes):
        fig,ax=new();
        for i,label in enumerate(CLASSES):
            idx=te[lda['classes'][te]==i]; ax.scatter(scores[idx,0],scores[idx,1],s=9,alpha=.35,label=label,color=COLORS[i],edgecolors='none')
        ax.set(xlabel=axes[0],ylabel=axes[1],title=f'Proyección {axes[0]} / {axes[1]} · prueba'); ax.legend(markerscale=2); save(fig,name)
    fig,ax=new(); ax.hist(y,bins=45,color=COLORS[0],edgecolor='white'); ax.set(xlabel='Temperatura crítica (K)',ylabel='Mediciones',title='Distribución de temperatura crítica'); save(fig,'01_temperature_distribution')
    fig,ax=new(); counts=np.array([[np.sum(lda['classes'][idx]==i) for i in range(3)] for idx in [tr,te]]); ax.bar(np.arange(3)-.18,counts[0],.36,label='Entrenamiento'); ax.bar(np.arange(3)+.18,counts[1],.36,label='Prueba'); ax.set_xticks(range(3),CLASSES); ax.set_ylabel('Mediciones'); ax.legend(); save(fig,'02_class_balance')
    heat(X.iloc[tr].corr(),X.columns,X.columns,'Correlaciones · train','03_correlation',(17,15))
    projection(lda['scores'],'04_lda_projection',['LD1','LD2'])
    fig,ax=new((7,5)); m=lda['confusion']; im=ax.imshow(m,cmap='Blues');
    for i in range(3):
        for j in range(3): ax.text(j,i,str(m[i,j]),ha='center',va='center',color='white' if m[i,j]>m.max()/2 else 'black')
    ax.set_xticks(range(3),CLASSES,rotation=15); ax.set_yticks(range(3),CLASSES); ax.set(xlabel='Predicción',ylabel='Clase real',title='Matriz de confusión · prueba'); fig.colorbar(im,ax=ax); save(fig,'05_lda_confusion')
    fig,ax=new(); ax.bar(['LD1','LD2'],lda['variance']*100,color=COLORS[:2]); ax.set(ylabel='Proporción discriminante (%)',title='Información discriminante por eje'); save(fig,'06_lda_variance')
    v=pca['variance']; k=pca['k']; fig,ax=new(); ax.plot(np.arange(1,len(v)+1),v.cumulative*100,marker='.',ms=4); ax.axhline(90,ls='--',color=COLORS[1]); ax.axvline(k,ls=':',color=COLORS[2]); ax.set(xlabel='Número de componentes',ylabel='Varianza acumulada (%)',title=f'PCA: {k} componentes para conservar ≥90 %'); save(fig,'07_pca_cumulative')
    fig,ax=new(); ax.bar(np.arange(1,26),v.eigenvalue.iloc[:25]); ax.axhline(1,ls='--',color=COLORS[1]); ax.set(xlabel='Componente',ylabel='Autovalor',title='Scree plot · primeros 25 componentes'); save(fig,'08_pca_scree')
    projection(pca['scores'],'09_pca_projection',['PC1','PC2'])
    load=pca['loadings'].iloc[:,:k]; heat(load,load.columns,load.index,'Cargas de componentes retenidos','10_pca_loadings',(10,15))
    pp=fa['parallel']; fig,ax=new(); ax.plot(pp.factor,pp.observed,'o-',ms=3,label='Observado'); ax.plot(pp.factor,pp.null_p95,'--',label='Permutado · p95'); ax.axvline(fa['k'],ls=':',color=COLORS[2]); ax.set(xlabel='Factor candidato',ylabel='Autovalor',title='Análisis paralelo de Horn'); ax.legend(); save(fig,'11_factor_parallel')
    load=fa['loadings']; heat(load,load.columns,load.index,'Cargas factoriales · Varimax','12_factor_loadings',(10,max(7,len(load)*.24)))
    fig,ax=new((9,max(5,len(load)*.23))); c=fa['communalities'].sort_values('communality'); ax.barh(c.index,c.communality,color=COLORS[0]); ax.tick_params(axis='y',labelsize=8); ax.axvline(.4,ls='--',color=COLORS[1]); ax.set(xlabel='Comunalidad',title='Varianza común estimada por descriptor'); save(fig,'13_factor_communality')
    if fa['k']>=2: projection(fa['scores'],'14_factor_projection',['F1','F2'])
    fig,ax=new((6,6)); pred=reg['pred']; ax.scatter(y[te],pred,s=8,alpha=.35); lo=min(y[te].min(),pred.min()); hi=max(y[te].max(),pred.max()); ax.plot([lo,hi],[lo,hi],'--',color=COLORS[1]); ax.set(xlabel='Tc observada (K)',ylabel='Tc predicha (K)',title='Regresión factorial · prueba'); save(fig,'15_regression_predictions')
    fig,ax=new(); ax.scatter(pred,reg['resid'],s=8,alpha=.35); ax.axhline(0,ls='--',color=COLORS[1]); ax.set(xlabel='Tc predicha (K)',ylabel='Residuo (K)',title='Residuos frente a predicciones · prueba'); save(fig,'16_regression_residuals')
    fig,ax=new((6,5)); stats.probplot(reg['resid'],dist='norm',plot=ax); ax.set_title('Q-Q de residuos · prueba'); save(fig,'17_regression_qq')
    fig,ax=new(); c=reg['comparisons']; ax.barh(c.index,c.rmse_K); ax.set(xlabel='RMSE (K), menor es mejor',title='Comparación en los mismos grupos de prueba'); save(fig,'18_regression_comparison')
    fig,ax=new(); s=exp['contrib'].head(15).sort_values(); ax.barh(s.index,s*100); ax.set(xlabel='Contribución ponderada (%)',title='Descriptores con mayor aporte al PCA retenido'); save(fig,'19_pca_contribution')
    fig,ax=new(); c=exp['scaling']; ax.bar(c.scaler,c.components_90,color=COLORS[:2]); ax.set(ylabel='Componentes para ≥90 %',title='Sensibilidad al escalado'); save(fig,'20_pca_scaling')
    fig,ax=new(); c=exp['bootstrap']; ax.plot(c.replicate,c.mean_squared_cosine,'o-'); ax.set(xlabel='Réplica por grupos',ylabel='Coseno cuadrado promedio',title='Estabilidad del subespacio PCA',ylim=(0,1.03)); save(fig,'21_pca_bootstrap')
    fig,ax=new(); c=exp['cv']; ax.errorbar(c.threshold*100,c.cv_rmse_mean_K,yerr=c.cv_rmse_sd_K,fmt='o-'); ax.set(xlabel='Umbral de varianza (%)',ylabel='RMSE CV (K)',title='Selección de componentes por predicción (5 folds)'); save(fig,'22_pca_cv')
