// Exercise the real renderer without network or third-party DOM dependencies.
const {test}=require('node:test');
const assert=require('node:assert/strict');
const fs=require('node:fs');
const vm=require('node:vm');
class Element {
  constructor(tag){this.tag=tag;this.children=[];this.textContent='';this.dataset={};this.className='';}
  append(...items){this.children.push(...items);}
  replaceChildren(...items){this.children=items;this.textContent='';}
  addEventListener(){}
  get text(){return this.textContent+this.children.map(x=>x.text??String(x)).join(' ');}
}
function elementsIn(node,out=[]){
  if(!node||typeof node!=='object'||!Array.isArray(node.children))return out;
  out.push(node);
  for(const child of node.children)elementsIn(child,out);
  return out;
}
function occurrences(text,part){return text.split(part).length-1;}
function setup(){
  const elements=new Map();
  let readiness={ready:false,available_count:2};
  const context=vm.createContext({
    document:{createElement:tag=>new Element(tag),querySelector:selector=>{
      if(!elements.has(selector))elements.set(selector,new Element('div'));
      return elements.get(selector);
    }},
    fetch:async url=>({ok:true,json:async()=>url==='/api/readiness'?readiness:{items:[],total:0}}),
    URLSearchParams,location:{search:''},history:{replaceState(){}},setTimeout,clearTimeout,
  });
  vm.runInContext(fs.readFileSync('app/static/app.js','utf8'),context);
  return {context,elements,setReadiness:value=>{readiness=value;}};
}
const REDUCED_DIVERSITY='Доступны 3 из 4 независимых участников. Анализ будет выполнен с уменьшенным разнообразием мнений';
function cohort(n){return {active_count:n,total_slots:4,active_slots:['a','b','c','d'].slice(0,n),
  excluded:n===3?[{slot:'d',reason:'insufficient_route_evidence'}]:[],
  expected_reviews:n*(n-1),warning:n===3?REDUCED_DIVERSITY:null};}
function session(n,warnings,experts){
  return {protocol_version:2,session_id:`ui-${n}`,status:'partial',phase:'finished',question:'Q',
    cohort:cohort(n),warnings,experts:experts||['a','b','c','d'].slice(0,n).map(expert_slot=>({expert_slot,status:'succeeded'})),
    peer_reviews:[],review_batches:[],collective_result:null};
}
for(const n of [3,4])test(`coverage and readiness ${n}/4`,async()=>{
  const {context,elements,setReadiness}=setup();
  const c=cohort(n);
  context.data={cohort:c,experts:c.active_slots.map(expert_slot=>({expert_slot})),peer_reviews:[]};
  context.result={review_coverage:JSON.stringify({missing:[],rejected:[]})};
  context.root=new Element('section');
  vm.runInContext('renderReviewCoverageSection(root,data,result,new Set())',context);
  assert.match(context.root.text,new RegExp(`Принято рецензий: ${n*(n-1)} из ${n*(n-1)}`));
  setReadiness({ready:true,cohort:c});
  await vm.runInContext('refreshReadiness()',context);
  assert.equal(elements.get('#start').disabled,false);
  assert.equal(elements.get('#readiness').text.includes('Доступны 3 из 4'),n===3);
  if(n===3){
    assert.match(elements.get('#readiness').text,/Не включён: d/);
    assert.doesNotMatch(elements.get('#readiness').text,/ошибка AI/);
  }
});
test('two participants block submit',async()=>{
  const {context,elements}=setup();
  await vm.runInContext('refreshReadiness()',context);
  assert.equal(elements.get('#start').disabled,true);
  assert.match(elements.get('#readiness').text,/Нужны как минимум три/);
});
for(const [reason,expected] of [
  ['insufficient_provider_keys',/не хватает ключей API/],
  ['insufficient_route_evidence',/квалифицировано 2 из 4/],
  ['canonical_identity_collision',/совпадают канонические модели/],
  ['not_ready',/не завершило запуск/],
]){
  test(`readiness refusal explains ${reason} with a next step`,async()=>{
    const {context,elements,setReadiness}=setup();
    setReadiness({ready:false,reason,available_count:2,cohort:null});
    await vm.runInContext('refreshReadiness()',context);
    const text=elements.get('#readiness').text;
    assert.equal(elements.get('#start').disabled,true);
    assert.match(text,expected);
    assert.match(text,/Запуск недоступен/);
    assert.match(text,/Как устранить:/);
    assert.doesNotMatch(text,/ошибка AI/);
  });
}
test('ready council keeps cohort and omits the refusal hint',async()=>{
  const {context,elements,setReadiness}=setup();
  setReadiness({ready:true,reason:null,available_count:4,cohort:cohort(4)});
  await vm.runInContext('refreshReadiness()',context);
  const text=elements.get('#readiness').text;
  assert.equal(elements.get('#start').disabled,false);
  assert.match(text,/Состав: 4\/4/);
  assert.doesNotMatch(text,/Запуск недоступен|Как устранить:/);
});
test('legacy coverage uses four, never silently shrinks to three',()=>{
  const {context}=setup();
  context.root=new Element('section');
  context.data={experts:['a','b','c','d'].map(expert_slot=>({expert_slot}))};
  context.result={review_coverage:JSON.stringify({missing:[['a','b']],rejected:[]})};
  vm.runInContext('renderReviewCoverageSection(root,data,result,new Set())',context);
  assert.match(context.root.text,/11 из 12/);
  context.data.experts.pop();context.root=new Element('section');
  vm.runInContext('renderReviewCoverageSection(root,data,result,new Set())',context);
  assert.match(context.root.text,/состав участников не подтверждён/);
});
test('legacy v1 rendering and failed participant remain separate',()=>{
  const {context}=setup();
  context.root=new Element('section');
  context.data={experts:[{expert_slot:'a',status:'failed',requested_provider:'fake',requested_model:'m',error_message:'failure',error_code:'timeout'}]};
  vm.runInContext('renderLegacyView(root,data)',context);
  assert.match(context.root.text,/failed/);
  assert.doesNotMatch(context.root.text,/Не включён/);
});
test('v2 3/4 session shows reduced-diversity warning once and preserves other warnings',()=>{
  const {context,elements}=setup();
  const other='Экспертный состав неполный или ещё выполняется';
  context.input=session(3,[REDUCED_DIVERSITY,other]);
  vm.runInContext('render(input)',context);
  const root=elements.get('#current');
  assert.equal(occurrences(root.text,REDUCED_DIVERSITY),1);
  const warnings=elementsIn(root).filter(node=>node.className==='warnings');
  assert.equal(warnings.length,1);
  assert.ok(warnings[0].text.includes(REDUCED_DIVERSITY));
  assert.ok(warnings[0].text.includes(other));
});
test('v2 4/4 session omits reduced-diversity warning and preserves other warnings',()=>{
  const {context,elements}=setup();
  const other='Несколько слотов сообщили одинаковые фактические provider/model';
  context.input=session(4,[other]);
  vm.runInContext('render(input)',context);
  const root=elements.get('#current');
  assert.equal(occurrences(root.text,REDUCED_DIVERSITY),0);
  const warnings=elementsIn(root).filter(node=>node.className==='warnings');
  assert.equal(warnings.length,1);
  assert.ok(warnings[0].text.includes(other));
});
test('excluded cohort slot stays visually distinct from failed active participant',()=>{
  const {context,elements}=setup();
  const experts=['a','b','c'].map(expert_slot=>({expert_slot,status:expert_slot==='c'?'failed':'succeeded',
    ...(expert_slot==='c'?{error_code:'timeout',error_message:'failure'}:{})}));
  context.input=session(3,[REDUCED_DIVERSITY,'Экспертный состав неполный или ещё выполняется'],experts);
  vm.runInContext('render(input)',context);
  const root=elements.get('#current');
  const nodes=elementsIn(root);
  const excluded=nodes.filter(node=>node.className==='excluded');
  assert.equal(excluded.length,1);
  assert.match(excluded[0].text,/Не включён: d/);
  assert.doesNotMatch(excluded[0].text,/timeout|failure|failed/);
  const errors=nodes.filter(node=>node.className==='error');
  assert.equal(errors.length,1);
  assert.match(errors[0].text,/Участник c: timeout: failure/);
  assert.doesNotMatch(errors[0].text,/Не включён|: d/);
  const participants=nodes.filter(node=>node.tag==='details'&&node.className==='slot participant');
  assert.equal(participants.length,3);
  const failed=participants.find(node=>node.text.includes('failed'));
  assert.ok(failed);
  assert.match(failed.text,/Участник c: timeout: failure/);
  assert.doesNotMatch(failed.text,/Не включён/);
  assert.equal(occurrences(root.text,REDUCED_DIVERSITY),1);
});
