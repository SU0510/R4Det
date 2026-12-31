import copy
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import pytest

spec=importlib.util.spec_from_file_location('parallel_screen',Path(__file__).resolve().parents[1]/'tools/run_box_query_parallel_screen.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
screen=SimpleNamespace(MODES=('geometry','quality'),add_stats=lambda total,values:total.update({k:total.get(k,0)+v for k,v in values.items()}))

def parts(count):
    result=[]
    for rank in range(3):
        indices=m.shard_indices(count,rank)
        result.append(dict(indices=indices,static=[{'index':i} for i in indices],
            outputs={'both':{mode:[i*10 for i in indices] for mode in screen.MODES}},
            diagnostics={'both':{mode:{'Car|all':{'n':len(indices)}} for mode in screen.MODES}}))
    return result

@pytest.mark.parametrize('count',[0,1,2,7,2040])
def test_order_coverage_and_diagnostics(count):
    static,outputs,diagnostics=m.merge_shards(parts(count),count,screen)
    assert [r['index'] for r in static]==list(range(count))
    assert outputs['both']['geometry']==[i*10 for i in range(count)]
    assert diagnostics['both']['quality']['Car|all']['n']==count

@pytest.mark.parametrize('case',['missing','order','static','output'])
def test_reject_partial_or_misordered(case):
    data=parts(7)
    if case=='missing':data.pop()
    elif case=='order':data[1]['indices'].reverse()
    elif case=='static':data[0]['static'][0]['index']=99
    else:data[2]['outputs']['both']['geometry'].pop()
    with pytest.raises(RuntimeError):m.merge_shards(data,7,screen)
