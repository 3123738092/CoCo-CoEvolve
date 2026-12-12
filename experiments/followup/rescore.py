"""Read only sealed outputs. Verify against pinned role-specific labels on the original hosts."""
from pathlib import Path
import hashlib,json,math,statistics,sys
work=Path(__file__).resolve().parent
runs=work.parent
def read(file):
    return json.loads(file.read_bytes())
def sha(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()
def close(x,y):
    if not math.isfinite(x) or abs(x-y)>1e-10: raise ValueError((x,y))
def rescore(folder,panel,labels):
    s=read(folder/'scores.json'); seal=read(folder/'seal.json')
    assert sha(folder/'predictions.json')==seal['predictions_sha256']==s['predictions_sha256']
    assert sha(folder/'seal.json')==s['seal_sha256']
    p=read(folder/'predictions.json')
    assert p.keys()==s['per_window'].keys()==s['metrics'].keys()
    assert seal['windows']==len(labels) and seal['split']==('test' if panel=='historical' else 'validation')
    means={}
    for mask,by_id in p.items():
        assert by_id.keys()==s['per_window'][mask].keys()==labels.keys()
        loss=[]
        for sid,val in by_id.items():
            assert len(val['values'])==len(labels[sid])==12 and math.isfinite(val['scale']) and val['scale']>0
            mae=sum(abs(y-x) for y,x in zip(labels[sid],val['values']))/12/val['scale']
            close(mae,s['per_window'][mask][sid]); loss.append(mae)
        means[mask]=statistics.mean(loss)
        close(means[mask],s['metrics'][mask]['all']['nmae'])
    return dict(n=len(labels),means=means,scores_sha256=sha(folder/'scores.json'),forecaster=seal['forecaster'])
task=sys.argv[1]
prior=runs/'coco_timesx_test_completion_20261206'
anchor=runs/'anchor_r0_f0_20261206'
result={}
for panel in ['development','historical']:
    paths={}
    if task in ('legacy','single_matched','group_mc'):
        paths={r+'_'+f:work/task/panel/('R_'+r)/('F_'+f) for r in ('seq','alt') for f in ('seq','alt')}
    elif task=='archived':
        root=runs/'coco_timesx_r100_20261204'
        paths={r:root/r/'R100'/panel/'F5' for r in ['fixed_f0','alternating']}
        paths['history2']=root/'diagnostics'/panel/'R40/F2_history'
    elif task=='plateau':
        paths={r+'_'+f:runs/'coco_timesx_switch_at_plateau_20261206'/r/panel/f for r in ('fixed','switch') for f in ('F4','updated_F')}
        paths['start']=prior/'results/deep/R100'/panel/'F4'
    elif task=='history':
        paths={f'F{i}':work/task/panel/f'F{i}' for i in range(1,6)}
    elif task=='anchor':
        assert (anchor/'final_comparison.json').exists()
        paths={r+'_'+m+'_'+f:anchor/r/m/'evaluation'/panel/f for r in ('alternating','sequential') for m in ('single_matched','group_mc') for f in ('F0','F5')}
    elif task=='refresh':
        paths={'refresh':work/task/panel/'F5'}
    else: raise ValueError(task)
    assert all((p/'seal.json').exists() and (p/'scores.json').exists() for p in paths.values())
    hist=panel=='historical'
    ref=runs/'coco_timesx_20261127'
    if not ref.exists(): ref=(runs/'coco_timesx_history1010_matched_20261202/source80' if hist else prior/'assets/from80')/'coco_timesx_20261127'
    file=ref/('freeze_global/labels.jsonl' if hist else 'r20_f1_dev_20261127/fit_labels.jsonl')
    assert sha(file)==('05dbe37101e1725e6288dc45674b3226439e8b03c6ce184dd93c629dd0f3f0a6' if hist else '39c9dd6df07beacc6492ae211878c9ba54df04fc3c58652e87cbab29a0809fed')
    labels={}
    for line in file.open():
        row=json.loads(line)
        if row['split']==('test' if hist else 'validation'):
            assert row['id'] not in labels
            labels[row['id']]=row['values']
    assert len(labels)==(1010 if hist else 418)
    result[panel]={k:rescore(d,panel,labels) for k,d in paths.items()}
print(json.dumps(result,indent=2))
