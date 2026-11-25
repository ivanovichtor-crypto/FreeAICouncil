import json
import pytest
from app.peer_review import blind_package, parse_package


def item(target,**kwargs):
    return dict(target=target,correctness=80,reasoning=80,completeness=80,instruction_adherence=80,
                rationale='ok',errors=[],recommendations=[],**kwargs)


def test_blind_mapping_is_per_package():
    a,ma=blind_package('Q',dict(A='a',B='b',C='c',D='d'),'A')
    b,mb=blind_package('Q',dict(A='a',B='b',C='c',D='d'),'A')
    assert set(ma.values())=={'B','C','D'} and not set(ma)&set(mb)
    assert '"a"' not in a


def test_independent_validation_and_duplicates():
    objects=[item('x'),dict(item('y'),correctness=True),item('z'),item('z'),item('unknown')]
    valid,missing=parse_package(json.dumps(objects),'A',dict(x='B',y='C',z='D'))
    assert len(valid)==1 and valid[0].target=='B' and valid[0].score==80
    assert missing=={'C','D'}


@pytest.mark.parametrize('text',['no json','{}','null','[1, null]'])
def test_invalid_package(text):
    assert parse_package(text,'A',{'x':'B'})==([],{'B'})


@pytest.mark.parametrize('extra',[{'score':100},{'reviewer':'fake'},{'weights':{}},{'errors':[' ']}])
def test_extra_or_invalid_fields(extra):
    valid,missing=parse_package(json.dumps([dict(item('x'),**extra)]),'A',{'x':'B'})
    assert valid==[] and missing=={'B'}
