"""Read generated results (never refit) and render the manager's sensitivity figure."""
import argparse, json
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def ridge_metrics(path):
    d=pd.read_csv(path); y=d.measured; p=d.predicted
    actual=y>1000; pred=p>1000; tp=int((actual & pred).sum())
    ok=int(((p-y).abs()<=.25*y).sum())
    return dict(n=len(d), acceptable=ok, acceptable25=ok/len(d), mae=float((p-y).abs().mean()),
                rmse=float(((p-y)**2).mean()**.5), actual_exceedances=int(actual.sum()), true_positives=tp,
                recall=tp/int(actual.sum()) if actual.any() else None, precision=tp/int(pred.sum()) if pred.any() else None)

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--output',type=Path,required=True); a=p.parse_args(); o=a.output
    results={}
    for folder in ('primary','masked_sensitivity','shared_sensitivity'):
        results[folder]=json.loads((o/folder/'counterfactual/counterfactual.json').read_text())['primary']
    d=pd.read_csv(o/'primary/heldout/prediction_metrics.csv'); d=d[(d.segment=='ALL')&(d.method=='open_loop')]
    results['bayesian_test']=json.loads(d.to_json(orient='records'))[0]
    results['ridge']=ridge_metrics(o/'ridge/selected_predictions.csv')
    results['ridge_selection']=json.loads((o/'ridge/selection.json').read_text())
    (o/'summary.json').write_text(json.dumps(results,indent=2))
    labels=['Recommended estimate (all readings)','Six unusual readings excluded','Same rate when occupied or vacant']
    vals=[results[f]['additional_m3_h'] for f in ('primary','masked_sensitivity','shared_sensitivity')]
    fig,ax=plt.subplots(figsize=(7,1.6)); ax.barh(labels,vals,color=['#255966','#a4b7bd','#a4b7bd']); ax.invert_yaxis()
    ax.set_xlabel('Additional airflow needed (m³/h)'); ax.set_xlim(0,max(vals)*1.14); ax.tick_params(axis='y',labelsize=9,length=0)
    for i,v in enumerate(vals): ax.text(v+1,i,f'{v:.0f}',va='center',fontweight='bold' if i==0 else 'normal')
    for s in ['top','right','left']: ax.spines[s].set_visible(False)
    ax.grid(axis='x',alpha=.2); ax.set_axisbelow(True); fig.tight_layout(); fig.savefig(o/'manager_airflow.pdf'); plt.close(fig)
    print(json.dumps(results,indent=2))

if __name__=='__main__': main()
