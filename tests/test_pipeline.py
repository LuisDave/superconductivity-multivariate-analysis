import numpy as np
import pandas as pd
import pytest
from sklearn.preprocessing import StandardScaler
from src.data import ROOT, TARGET, load_data, temperature_class
from src.analysis import pca_analysis, adequacy, metrics

@pytest.fixture(scope='module')
def data(): return load_data()

def test_data_shape(data):
    df,groups,ids,tr,te,audit=data
    assert audit['original_rows']==21263 and df.shape==(21197,82)
    assert not df.isna().any().any() and df[TARGET].min()>0

def test_group_split(data):
    df,g,ids,tr,te,audit=data
    assert not set(g[tr]) & set(g[te])
    assert len(tr)+len(te)==len(df)
    assert not set(tr)&set(te)

def test_identical_features_do_not_cross(data):
    df,g,ids,tr,te,audit=data
    h=pd.util.hash_pandas_object(df.drop(columns=TARGET),index=False).to_numpy()
    assert not set(h[tr])&set(h[te])

def test_temperature_boundaries():
    assert temperature_class([0,9.99,10,76.99,77,185]).tolist()==[0,0,1,1,2,2]

def test_pca_train_only(data):
    df,g,ids,tr,te,audit=data; X=df.drop(columns=TARGET); p=pca_analysis(X,tr)
    np.testing.assert_allclose(p['scaler'].mean_,X.iloc[tr].mean(),rtol=1e-10)
    v=p['variance'].cumulative.to_numpy(); assert v[p['k']-1]>=.9 and v[p['k']-2]<.9
    np.testing.assert_allclose(p['model'].components_@p['model'].components_.T,np.eye(X.shape[1]),atol=1e-10)

def test_adequacy_identity():
    # Una matriz de correlación singular no admite KMO clásico.
    a=np.arange(20,dtype=float); info,_=adequacy(np.column_stack((a,a)))
    assert info['kmo'] is None

def test_metrics():
    assert metrics([1,2,3],[1,2,3])=={'r2':1.0,'mae_K':0.0,'rmse_K':0.0}

def test_exported_predictions():
    t=ROOT/'outputs/tables'; manifest=pd.read_csv(t/'split_manifest.csv'); pred=pd.read_csv(t/'regression_predictions.csv'); co=pd.read_csv(t/'regression_coefficients.csv',index_col=0); scores=pd.read_csv(t/'factor_scores.csv',index_col=0)
    assert set(pred.source_row)==set(manifest.loc[manifest.split=='test','source_row'])
    calc=co.loc['const','coefficient']+scores.loc[pred.source_row,co.index[1:]].to_numpy()@co.coefficient.iloc[1:].to_numpy()
    np.testing.assert_allclose(calc,pred.predicted_K,atol=1e-8)
    actual=pd.read_csv(t/'regression_metrics.csv',index_col=0).loc['factor_OLS']; np.testing.assert_allclose(list(metrics(pred.observed_K,pred.predicted_K).values()),actual.to_numpy(),rtol=1e-9)
