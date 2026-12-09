"""Post-hoc sensor-conditional prediction. Select using first two files only."""
import argparse,json
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import HistGradientBoostingRegressor
from src.data import read_frame

def features(d):
    t=d.date.dt.hour+d.date.dt.minute/60
    x=pd.DataFrame(dict(T=d.Temperature,RH=d.Humidity,W=d.HumidityRatio*1000,L=np.log1p(d.Light),O=d.Occupancy,sin=np.sin(t*2*np.pi/24),cos=np.cos(t*2*np.pi/24)))
    for k in (15,60,240):
        for v in ('T','W','O','L'):
            x[f'{v}_mean{k}']=x[v].rolling(k,min_periods=1).mean()
            if v!='O': x[f'{v}_change{k}']=x[v]-x[v].shift(k).fillna(x[v].iloc[0])
    for k in (30,120,240,480):
        for v in ('O','W','T','L'):
            x[f'{v}_ema{k}']=x[v].ewm(halflife=k,adjust=False).mean()
        x[f'W_excess{k}']=x.W-x.W.rolling(k,min_periods=1).min()
    return x

def metrics(y,p):
    return dict(n=len(y),a25=float(np.mean(np.abs(y-p)<=.25*y)),mae=float(np.mean(np.abs(y-p))),rmse=float(np.sqrt(np.mean((y-p)**2))))

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--data-dir',type=Path,required=True);ap.add_argument('--output',type=Path,default=Path('results/sensor_audit'));a=ap.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    frames=[read_frame(a.data_dir/n) for n in ('datatest.txt','datatraining.txt')]
    x=pd.concat([features(d) for d in frames],ignore_index=True);df=pd.concat(frames,ignore_index=True);y=df.CO2.to_numpy(float);dates=df.date
    hist=[c for c in x if '_ema' not in c and '_excess' not in c]
    sets={'history':hist,'all':list(x),'tracer':[c for c in x if c.startswith(('W','O'))],'no_clock':[c for c in x if c not in ('sin','cos')],'current':['T','RH','W','L','O','sin','cos']}
    folds=[(pd.Timestamp(f'2015-02-{s}'),pd.Timestamp(f'2015-02-{e}')) for s,e in [('05','06'),('06','07'),('09','11')]]
    candidates={}
    for fs,cs in sets.items():
        for alpha in (1,10,100,1000):
            for log in (False,True):
                candidates[f'ridge_{fs}_{alpha}_{"log" if log else "raw"}']=(lambda alpha=alpha:make_pipeline(StandardScaler(),Ridge(alpha=alpha)),cs,log)
    for fs in ('tracer','history','all'):
        for leaves in (3,7):
            candidates[f'boost_{fs}_{leaves}']=(lambda leaves=leaves:HistGradientBoostingRegressor(max_iter=80,max_leaf_nodes=leaves,l2_regularization=10,random_state=3924),sets[fs],False)
    def fit_predict(name,tr,te):
        ctor,cs,log=candidates[name];m=ctor();m.fit(x.loc[tr,cs],np.log(y[tr]) if log else y[tr]);p=m.predict(te[cs]);return np.maximum(0,np.exp(p) if log else p)
    rows=[];oof={}
    for name in candidates:
        scores=[];ps=[]
        for start,end in folds:
            tr=(dates<start).to_numpy();va=((dates>=start)&(dates<end)).to_numpy();p=fit_predict(name,tr,x.loc[va]);scores.append(metrics(y[va],p));ps.append(p)
        oof[name]=ps;rows.append(dict(model=name,cv_a25=np.mean([s['a25'] for s in scores]),cv_mae=np.mean([s['mae'] for s in scores]),**{f'fold{i+1}_a25':s['a25'] for i,s in enumerate(scores)}))
    cv=pd.DataFrame(rows).sort_values(['cv_a25','cv_mae'],ascending=[False,True]);top=list(cv.model.head(5))
    ens=[metrics(y[((dates>=s)&(dates<e)).to_numpy()],np.median([oof[n][i] for n in top],axis=0)) for i,(s,e) in enumerate(folds)]
    cv=pd.concat([cv,pd.DataFrame([dict(model='top5_median',cv_a25=np.mean([s['a25'] for s in ens]),cv_mae=np.mean([s['mae'] for s in ens]),**{f'fold{i+1}_a25':s['a25'] for i,s in enumerate(ens)})])]).sort_values(['cv_a25','cv_mae'],ascending=[False,True]);winner=cv.iloc[0].model
    cv.to_csv(a.output/'validation.csv',index=False);(a.output/'selection.json').write_text(json.dumps(dict(winner=winner,ensemble_members=top,selection='equal-fold mean A25 then MAE; no test targets used',folds=[[str(s),str(e)] for s,e in folds],post_hoc=True),indent=2));print('FROZEN SELECTION',winner,'\n',cv.head(10).to_string(index=False),flush=True)
    test=read_frame(a.data_dir/'datatest2.txt');xt=features(test);yt=test.CO2.to_numpy(float)[1:];tr=np.ones(len(y),bool)
    preds={n:fit_predict(n,tr,xt)[1:] for n in candidates};preds['top5_median']=np.median([preds[n] for n in top],axis=0)
    results=pd.DataFrame([dict(model=n,selected=n==winner,**metrics(yt,p)) for n,p in preds.items()]);results.to_csv(a.output/'test_exploratory.csv',index=False);pd.DataFrame(dict(date=test.date.iloc[1:].to_numpy(),measured=yt,predicted=preds[winner])).to_csv(a.output/'selected_predictions.csv',index=False)
    print('SELECTED TEST',results[results.selected].to_string(index=False));print('EXPLORATORY TEST (not for selection)\n',results.sort_values('a25',ascending=False).head(10).to_string(index=False))
if __name__=='__main__':main()
