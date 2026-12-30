const $=s=>document.querySelector(s);let pageOffset=0, activeId=null, timer=null, generation=0, loading=false;const expandedParticipants=new Set();
function el(tag,cls,txt){const x=document.createElement(tag);if(cls)x.className=cls;if(txt!==undefined)x.textContent=txt;return x}
function stopPoll(){if(timer){clearTimeout(timer);timer=null}generation++}
async function show(id){stopPoll();activeId=id;const token=generation;$('#current').hidden=false;$('#current').replaceChildren(el('p','muted','Загружаю состояние…'));if(id)history.replaceState(null,'',`/?session=${encodeURIComponent(id)}`);else history.replaceState(null,'','/');await poll(token,id)}
async function poll(token,id){if(!id||token!==generation)return;try{const r=await fetch(`/api/council/${encodeURIComponent(id)}`);if(!r.ok)throw Error('status_get_failed');const d=await r.json();if(token!==generation)return;render(d);if(['completed','partial','failed','interrupted'].includes(d.status)){timer=null;loadHistory();return}}catch(e){if(token!==generation)return;$('#notice').textContent='Не удалось обновить состояние по сети; сохранённые данные остаются на экране. Повторим запрос.'}timer=setTimeout(()=>poll(token,id),1800)}
const TERMINAL_STATUSES=['completed','partial','failed','interrupted'];
const TIE_REASONS=new Set(['multiple_finalists','unresolved_capability_tie']);
const SELECTION_REASON_LABELS={
  median:'медиана оценок',
  multiple_finalists:'несколько финалистов',
  insufficient_coverage:'недостаточно допустимых рецензий',
  capability_rating:'рейтинг способностей (исторические данные)',
  unresolved_capability_tie:'неразрешённая ничья (исторические данные)'
};
const SYNTHESIS_STATUS_LABELS={
  pending:'ожидает выполнения',
  running:'выполняется',
  succeeded:'успешно',
  failed:'ошибка',
  skipped:'пропущен',
  invalid:'некорректный',
  interrupted:'прерван'
};
const ERROR_LABELS={
  stage_budget_exceeded:'исчерпан бюджет этапа',
  total_budget_exceeded:'исчерпан общий бюджет консилиума',
  context_limit_exceeded:'превышен допустимый контекст модели',
  context_budget_exceeded:'исчерпан бюджет запроса (исторический код)'
};
function textValue(value){
  if(typeof value==='string')return value;
  if(typeof value==='number'&&Number.isFinite(value))return String(value);
  if(typeof value==='boolean')return String(value);
  return '';
}
function nonEmptyText(value){const text=textValue(value);return text.trim()?text:''}
function routePair(provider,model){
  const p=nonEmptyText(provider),m=nonEmptyText(model);
  return p&&m?`${p}/${m}`:(p||m);
}
function finiteNumber(value){return typeof value==='number'&&Number.isFinite(value)}
function parseJsonField(value,fallback){
  if(value===null||value===undefined||value==='')return fallback;
  if(typeof value!=='string')return value;
  try{return JSON.parse(value)}catch(e){return fallback}
}
function isTerminalStatus(status){return TERMINAL_STATUSES.includes(status)}
function errorText(code,message){
  const c=nonEmptyText(code),m=nonEmptyText(message);
  const label=ERROR_LABELS[c];
  const title=c?(label?`${label} (${c})`:c):'';
  if(title&&m)return `${title}: ${m}`;
  return title||m;
}
function appendError(parent,seen,code,message,context){
  const base=errorText(code,message);
  if(!base)return false;
  const text=context?`${context}: ${base}`:base;
  if(seen.has(text))return false;
  seen.add(text);
  parent.append(el('p','error',text));
  return true;
}
function selectionReasonLabel(reason){
  const raw=nonEmptyText(reason);
  if(!raw)return '';
  const label=SELECTION_REASON_LABELS[raw];
  return label?`${label} (${raw})`:raw;
}
function synthesisStatusLabel(status){
  const raw=nonEmptyText(status);
  if(!raw)return '';
  const label=SYNTHESIS_STATUS_LABELS[raw];
  return label?`${label} (${raw})`:raw;
}
function formatStatusCounts(statuses){
  const counts=new Map();
  for(const value of statuses){
    const key=nonEmptyText(value)||'неизвестно';
    counts.set(key,(counts.get(key)||0)+1);
  }
  if(!counts.size)return 'нет данных';
  return Array.from(counts.entries()).map(([key,count])=>`${key}: ${count}`).join(' · ');
}
function appendIdentityDetails(parent,data,label){
  if(!data||typeof data!=='object')return;
  const actual=routePair(data.actual_provider,data.actual_model);
  const canonical=nonEmptyText(data.canonical_model_id);
  if(actual)parent.append(el('p','meta',`${label}: фактически ${actual}`));
  if(data.identity_confirmed===true){
    const parts=['идентичность подтверждена'];
    if(canonical)parts.push(`каноническая модель: ${canonical}`);
    parent.append(el('p','meta',`${label}: ${parts.join(' · ')}`));
    const source=nonEmptyText(data.identity_source);
    if(source)parent.append(el('p','meta',`${label}: источник идентичности: ${source}`));
  }else if(data.identity_confirmed===false&&(actual||canonical)){
    parent.append(el('p','muted',`${label}: идентичность не подтверждена`));
  }
}
function appendInlineIdentity(parent,expert){
  const parts=[];
  const actual=routePair(expert.actual_provider,expert.actual_model);
  const canonical=nonEmptyText(expert.canonical_model_id);
  if(actual)parts.push(`фактически ${actual}`);
  if(expert.identity_confirmed===true){
    parts.push('идентичность подтверждена');
    if(canonical)parts.push(`каноническая модель: ${canonical}`);
  }else if(expert.identity_confirmed===false&&(actual||canonical)){
    parts.push('идентичность не подтверждена');
  }
  if(parts.length)parent.append(el('span','meta',` — ${parts.join(' · ')}`));
}
function renderLegacyView(root,d){
  const slots=el('div');
  const experts=Array.isArray(d.experts)?d.experts:[];
  for(const e of experts){
    if(!e)continue;
    const card=el('article','slot');
    card.append(el('strong',null,e.expert_slot),el('div','meta',`${e.status} · запрошено ${e.requested_provider}/${e.requested_model}${e.actual_provider?` · фактически ${e.actual_provider}/${e.actual_model}`:''}`));
    if(e.text)card.append(el('div','text',e.text));
    else if(e.error_message)card.append(el('p','muted',`${e.error_code}: ${e.error_message}`));
    else card.append(el('p','muted','Ожидание ответа…'));
    slots.append(card);
  }
  root.append(slots);
  if(d.judge){
    const j=el('article','slot');
    j.append(el('h3',null,'Судья'),el('div','meta',`${d.judge.status} · запрошено ${d.judge.requested_provider}/${d.judge.requested_model}`));
    if(d.judge.text)j.append(el('div','text',d.judge.text));
    else if(d.judge.error_message)j.append(el('p','muted',d.judge.error_message));
    else j.append(el('p','muted','Результат пока недоступен'));
    root.append(j);
  }
  if(d.error_message)root.append(el('p','muted',`${d.error_code}: ${d.error_message}`));
}
function renderCollectiveSummary(root,result,seen){
  const section=el('section','collective-result result-block');
  section.append(el('h3',null,'Коллективный результат'));
  const status=nonEmptyText(result.status);
  const synthesis=nonEmptyText(result.synthesis_status);
  const parts=[`статус: ${status||'не указан'}`];
  if(synthesis)parts.push(`синтез: ${synthesisStatusLabel(synthesis)}`);
  section.append(el('p','meta',parts.join(' · ')));
  appendError(section,seen,result.error_code,result.error_message);
  root.append(section);
}
function renderWinnerSection(root,result,experts){
  const winnerSlot=nonEmptyText(result.winner_slot);
  const reason=nonEmptyText(result.selection_reason);
  const section=el('section','result-block winner-block');
  section.append(el('h3',null,'Победитель'),el('p',null,`Слот победителя: ${winnerSlot}`));
  if(reason)section.append(el('p','meta',`Причина выбора: ${selectionReasonLabel(reason)}`));
  const expert=experts.find(e=>e&&nonEmptyText(e.expert_slot)===winnerSlot);
  if(expert)appendIdentityDetails(section,expert,'Победитель');
  else section.append(el('p','muted','Участник с этим слотом отсутствует в списке experts.'));
  root.append(section);
}
function renderTieSection(root,result,experts,reason){
  const section=el('section','result-block finalists-block');
  section.append(el('h3',null,'Финалисты'),el('p',null,'Обнаружено несколько финалистов. Уникальный победитель не выбран.'),el('p','meta',`Причина выбора: ${selectionReasonLabel(reason)}`));
  const raw=result.tied_slots;
  if(raw===null||raw===undefined||raw===''){
    section.append(el('p','muted','Список финалистов недоступен.'));
  }else{
    const tied=parseJsonField(raw,null);
    if(!Array.isArray(tied)){
      section.append(el('p','muted','Данные о финалистах недоступны.'));
    }else if(!tied.length){
      section.append(el('p','muted','Список финалистов пуст.'));
    }else{
      const list=el('ul','plain-list');
      let shown=0;
      for(const value of tied){
        const slot=nonEmptyText(value);
        if(!slot)continue;
        shown++;
        const item=el('li');
        item.append(el('strong',null,slot));
        const expert=experts.find(e=>e&&nonEmptyText(e.expert_slot)===slot);
        if(expert)appendInlineIdentity(item,expert);
        else item.append(el('span','muted',' — участник не найден'));
        list.append(item);
      }
      if(shown)section.append(list);
      else section.append(el('p','muted','Данные о финалистах недоступны.'));
    }
  }
  if(result.synthesis_status==='skipped')section.append(el('p','muted','Синтез пропущен: итоговый ответ не создавался.'));
  root.append(section);
}
function renderNoWinnerSection(root,result,sessionStatus){
  const reason=nonEmptyText(result.selection_reason);
  const section=el('section','result-block no-winner-block');
  section.append(el('h3',null,'Победитель не выбран'));
  if(reason==='insufficient_coverage'){
    section.append(el('p',null,'Победитель не определён: недостаточно допустимых рецензий.'),el('p','meta',`Причина выбора: ${selectionReasonLabel(reason)}`));
  }else if(reason){
    section.append(el('p',null,'Уникальный победитель не выбран.'),el('p','meta',`Причина выбора: ${selectionReasonLabel(reason)}`));
  }else if(['pending','running'].includes(sessionStatus)){
    section.append(el('p','muted','Результат выбора ещё не сформирован.'));
  }else{
    section.append(el('p','muted','Причина выбора не указана.'));
  }
  root.append(section);
}
function renderOutcomeSection(root,result,experts,sessionStatus){
  const reason=nonEmptyText(result.selection_reason);
  if(reason&&TIE_REASONS.has(reason)){
    renderTieSection(root,result,experts,reason);
    return;
  }
  const winnerSlot=nonEmptyText(result.winner_slot);
  if(winnerSlot)renderWinnerSection(root,result,experts);
  else renderNoWinnerSection(root,result,sessionStatus);
}
function renderSynthesisSection(root,result){
  const status=nonEmptyText(result.synthesis_status);
  const section=el('section','result-block synthesis-block');
  section.append(el('h3',null,'Итоговый синтез'),el('p','meta',`Статус синтеза: ${status?synthesisStatusLabel(status):'не указан'}`));
  if(status==='skipped')section.append(el('p','muted','Синтез не выполнялся.'));
  else if(status==='failed')section.append(el('p','muted','Синтез завершился ошибкой.'));
  else if(status==='invalid')section.append(el('p','muted','Синтез помечен как некорректный.'));
  else if(status==='interrupted')section.append(el('p','muted','Синтез был прерван.'));
  else if(status==='running')section.append(el('p','muted','Синтез выполняется…'));
  else if(status==='pending')section.append(el('p','muted','Синтез ожидает выполнения.'));
  if(result.truncated===true)section.append(el('p','meta','Синтез усечён по лимиту выходных токенов.'));
  else if(result.truncated===null&&status==='succeeded')section.append(el('p','meta','Полнота синтеза неизвестна: провайдер не сообщил finish_reason.'));
  const finalText=typeof result.final_text==='string'?result.final_text:'';
  if(finalText.trim()!=='')section.append(el('div','text',finalText));
  else if(status==='succeeded')section.append(el('p','muted','Текст синтеза отсутствует или пуст.'));
  appendIdentityDetails(section,result,'Модель синтеза');
  root.append(section);
}
function renderScoresSection(root,result){
  const raw=result.aggregated_scores;
  if(raw===null||raw===undefined||raw==='')return;
  const section=el('section','result-block scores-block');
  section.append(el('h3',null,'Оценки участников'));
  const scores=parseJsonField(raw,null);
  if(!Array.isArray(scores)){
    section.append(el('p','muted','Данные оценок недоступны.'));
    root.append(section);
    return;
  }
  if(!scores.length){
    section.append(el('p','muted','Оценки пока отсутствуют.'));
    root.append(section);
    return;
  }
  let shown=0,invalid=0;
  for(const candidate of scores){
    if(!candidate||typeof candidate!=='object'||Array.isArray(candidate)){
      invalid++;
      continue;
    }
    shown++;
    const row=el('div','score-row');
    row.append(el('strong',null,nonEmptyText(candidate.slot)||'неизвестный участник'));
    const score=finiteNumber(candidate.score)?String(candidate.score):'—';
    const coverage=finiteNumber(candidate.coverage)?String(candidate.coverage):'—';
    const expected=finiteNumber(candidate.expected)?String(candidate.expected):'—';
    const parts=[`оценка: ${score}`,`покрытие (принято/ожидалось): ${coverage}/${expected}`];
    if(candidate.disqualified===true)parts.push('дисквалифицирован');
    else if(candidate.disqualified===false)parts.push('не дисквалифицирован');
    row.append(el('span','meta',` — ${parts.join(' · ')}`));
    section.append(row);
  }
  if(invalid)section.append(el('p','muted','Часть записей оценок имеет некорректный формат.'));
  if(!shown)section.append(el('p','muted','Данные оценок недоступны.'));
  root.append(section);
}
function validCoverage(value){
  return Boolean(value)&&typeof value==='object'&&!Array.isArray(value)
    &&Array.isArray(value.missing)&&Array.isArray(value.rejected)
    &&value.missing.every(pair=>Array.isArray(pair)&&pair.length===2&&typeof pair[0]==='string'&&typeof pair[1]==='string')
    &&value.rejected.every(item=>Array.isArray(item)&&item.length===3&&typeof item[0]==='string'&&typeof item[1]==='string'&&typeof item[2]==='string');
}
function renderReviewCoverageSection(root,d,result,seen){
  const section=el('section','result-block coverage-block');
  section.append(el('h3',null,'Проверки и покрытие'));
  let added=false;
  const experts=Array.isArray(d.experts)?d.experts:[];
  const expertSlots=experts.map(e=>e&&nonEmptyText(e.expert_slot));
  // Only a persisted cohort permits a three-member denominator. Historical
  // sessions without a snapshot retain the original four-member contract.
  const cohort=d.cohort;
  const names=cohort&&Array.isArray(cohort.active_slots)?cohort.active_slots:expertSlots;
  const count=names.length;
  const participantsValid=(cohort?([3,4].includes(count)&&cohort.active_count===count&&cohort.total_slots===4):count===4)
    &&names.every(name=>typeof name==='string'&&name.trim())&&new Set(names).size===count
    &&expertSlots.length===count&&new Set(expertSlots).size===count
    &&expertSlots.every(name=>names.includes(name));
  const expected=count*(count-1);
  const raw=result?result.review_coverage:null;
  if(raw!==null&&raw!==undefined&&raw!==''){
    const coverage=parseJsonField(raw,null);
    if(!validCoverage(coverage)){
      section.append(el('p','muted','Данные покрытия рецензий недоступны.'));
      added=true;
    }else{
      const missing=coverage.missing;
      const rejected=coverage.rejected;
      const slotSet=new Set(expertSlots.filter(Boolean));
      const coverageSlotsValid=participantsValid
        &&missing.every(pair=>slotSet.has(pair[0])&&slotSet.has(pair[1])&&pair[0]!==pair[1])
        &&rejected.every(item=>slotSet.has(item[0])&&slotSet.has(item[1])&&item[0]!==item[1]);
      const uniqueMissing=new Set(missing.map(pair=>`${pair[0]}\u0000${pair[1]}`)).size===missing.length;
      const accepted=participantsValid&&coverageSlotsValid&&uniqueMissing&&missing.length<=expected?expected-missing.length:null;
      let acceptedLabel='Принято рецензий: недоступно (состав участников не подтверждён)';
      if(accepted!==null)acceptedLabel=`Принято рецензий: ${accepted} из ${expected}`;
      else if(participantsValid)acceptedLabel='Принято рецензий: недоступно (структура покрытия не позволяет рассчитать)';
      const counts=el('div','coverage-counts');
      counts.append(el('p',null,acceptedLabel));
      counts.append(el('p',null,`Без допустимой рецензии (пар): ${missing.length}`),el('p',null,`Отклонено записей: ${rejected.length}`));
      section.append(counts);
      added=true;
      if(missing.length||rejected.length){
        const details=el('details','review-details');
        details.append(el('summary',null,'Детали покрытия'));
        if(missing.length){
          details.append(el('p','meta','Пары без допустимой рецензии:'));
          const list=el('ul','plain-list');
          for(const pair of missing)list.append(el('li',null,`${pair[0]} → ${pair[1]}`));
          details.append(list);
        }
        if(rejected.length){
          details.append(el('p','meta','Отклонённые записи:'));
          const list=el('ul','plain-list');
          for(const item of rejected)list.append(el('li',null,`${item[0]} → ${item[1]}: ${item[2]}`));
          details.append(list);
        }
        section.append(details);
      }
    }
  }else if(result){
    if(isTerminalStatus(d.status))section.append(el('p','muted','Данные покрытия рецензий недоступны.'));
    else section.append(el('p','muted','Покрытие рецензий ещё не рассчитано.'));
    added=true;
  }
  const batches=Array.isArray(d.review_batches)?d.review_batches:[];
  const reviews=Array.isArray(d.peer_reviews)?d.peer_reviews:[];
  if(batches.length||reviews.length){
    const progress=el('div','review-progress');
    if(batches.length)progress.append(el('p','meta',`Пакеты проверок: ${formatStatusCounts(batches.map(b=>b&&b.status))}`));
    if(reviews.length)progress.append(el('p','meta',`Индивидуальные проверки: ${formatStatusCounts(reviews.map(r=>r&&r.status))}`));
    section.append(progress);
    added=true;
    for(const batch of batches){
      if(!batch||typeof batch!=='object')continue;
      const reviewer=nonEmptyText(batch.reviewer_slot)||'неизвестный участник';
      appendError(section,seen,batch.error_code,batch.error_message,`Пакет проверок ${reviewer}`);
    }
  }
  if(!added)section.append(el('p','muted','Данные проверок недоступны.'));
  root.append(section);
}
function renderParticipantsSection(root,d,seen){
  const section=el('section','result-block participants-block');
  section.append(el('h3',null,'Ответы участников'));
  const experts=Array.isArray(d.experts)?d.experts:[];
  const sessionKey=nonEmptyText(d.session_id)||'unknown-session';
  let rendered=0;
  for(const e of experts){
    if(!e||typeof e!=='object'||Array.isArray(e))continue;
    rendered++;
    const slot=nonEmptyText(e.expert_slot)||'неизвестный участник';
    const key=`${sessionKey}:${slot}`;
    const details=el('details','slot participant');
    details.dataset.key=key;
    if(expandedParticipants.has(key))details.open=true;
    details.addEventListener('toggle',()=>{
      if(details.open)expandedParticipants.add(key);
      else expandedParticipants.delete(key);
    });
    const meta=[nonEmptyText(e.status)||'статус неизвестен',`запрошено ${routePair(e.requested_provider,e.requested_model)||'—'}`];
    const actual=routePair(e.actual_provider,e.actual_model);
    if(actual)meta.push(`фактически ${actual}`);
    if(e.identity_confirmed===true){
      const canonical=nonEmptyText(e.canonical_model_id);
      meta.push(canonical?`модель слота: ${canonical}`:'модель слота закреплена');
    }
    const summary=el('summary');
    summary.append(el('strong',null,slot),el('span','meta',` — ${meta.join(' · ')}`));
    details.append(summary);
    const body=el('div','participant-body');
    const answer=typeof e.text==='string'?e.text:'';
    if(answer.trim()!=='')body.append(el('div','text',answer));
    if(e.error_code||e.error_message)appendError(body,seen,e.error_code,e.error_message,`Участник ${slot}`);
    if(answer.trim()===''&&!(e.error_code||e.error_message)){
      if(nonEmptyText(e.status)==='succeeded')body.append(el('p','muted','Сохранённый ответ отсутствует или пуст.'));
      else if(nonEmptyText(e.status)==='running')body.append(el('p','muted','Ответ ещё формируется…'));
      else if(nonEmptyText(e.status)==='pending')body.append(el('p','muted','Ожидание ответа…'));
      else body.append(el('p','muted',`Состояние участника: ${nonEmptyText(e.status)||'неизвестно'}`));
    }
    const extra=[];
    if(e.truncated===true)extra.push('ответ усечён');
    else if(e.truncated===null&&e.status==='succeeded')extra.push('полнота ответа неизвестна');
    if(finiteNumber(e.duration_ms))extra.push(`длительность: ${e.duration_ms} мс`);
    if(extra.length)body.append(el('p','meta',extra.join(' · ')));
    details.append(body);
    section.append(details);
  }
  if(!rendered)section.append(el('p','muted','Данные участников недоступны.'));
  else if(rendered<experts.length)section.append(el('p','muted','Часть данных участников недоступна.'));
  root.append(section);
}
function renderAttemptsSection(root,d,seen){
  const attempts=Array.isArray(d.attempts)?d.attempts:[];
  if(!attempts.length)return;
  const section=el('section','result-block attempts-block');
  section.append(el('h3',null,`Попытки вызова моделей: ${attempts.length}`));
  for(const a of attempts){
    if(!a||typeof a!=='object'||Array.isArray(a))continue;
    const slot=nonEmptyText(a.expert_slot)||'неизвестный участник';
    const stage=nonEmptyText(a.stage)||'этап неизвестен';
    const model=nonEmptyText(a.requested_model)||'модель неизвестна';
    const number=finiteNumber(a.attempt_number)?String(a.attempt_number):'?';
    const state=a.succeeded===true?'успешно':'ошибка';
    const bits=[`${slot} · ${stage} · попытка ${number} · ${state}`,model];
    if(finiteNumber(a.http_status))bits.push(`HTTP ${a.http_status}`);
    if(finiteNumber(a.total_tokens))bits.push(`токенов: ${a.total_tokens}`);
    if(nonEmptyText(a.cost)&&nonEmptyText(a.cost_unit))bits.push(`стоимость: ${nonEmptyText(a.cost)} ${nonEmptyText(a.cost_unit)}`);
    if(finiteNumber(a.duration_ms))bits.push(`${a.duration_ms} мс`);
    if(nonEmptyText(a.finish_reason))bits.push(`finish_reason: ${nonEmptyText(a.finish_reason)}`);
    if(a.consumption_uncertain===true)bits.push('потребление неизвестно');
    const row=el('div','attempt');
    row.append(el('p','meta',bits.join(' · ')));
    const m=a.response_metadata;
    if(m&&typeof m==='object'&&!Array.isArray(m)){
      const shape=[];
      if(finiteNumber(m.choices_count))shape.push(`choices: ${m.choices_count}`);
      if(typeof m.message_present==='boolean')shape.push(m.message_present?'message есть':'message нет');
      if(typeof m.content_present==='boolean'){
        if(!m.content_present)shape.push('content отсутствует');
        else shape.push(`content: ${nonEmptyText(m.content_type)||'тип неизвестен'}${finiteNumber(m.content_length)?`/${m.content_length}`:''}`);
      }
      if(m.reasoning_content_present===true)shape.push('reasoning_content есть');
      if(m.refusal_present===true)shape.push('refusal есть');
      if(shape.length)row.append(el('p','meta',shape.join(' · ')));
      const budget=[];
      if(finiteNumber(m.estimated_input_tokens))budget.push(`оценка входа: ${m.estimated_input_tokens}`);
      if(finiteNumber(m.reserved_output_tokens))budget.push(`резерв выхода: ${m.reserved_output_tokens}`);
      if(finiteNumber(m.safety_margin))budget.push(`запас: ${m.safety_margin}`);
      if(finiteNumber(m.required_tokens))budget.push(`требуется: ${m.required_tokens}`);
      if(finiteNumber(m.available_tokens))budget.push(`доступно: ${m.available_tokens}`);
      if(finiteNumber(m.budget_limit))budget.push(`лимит: ${m.budget_limit}`);
      if(nonEmptyText(m.budget_scope))budget.push(`область бюджета: ${nonEmptyText(m.budget_scope)}`);
      if(budget.length)row.append(el('p','meta',budget.join(' · ')));
    }
    if(a.error_code||a.error_message)appendError(row,seen,a.error_code,a.error_message,`${slot} / ${stage} / попытка ${number}`);
    section.append(row);
  }
  root.append(section);
}
function renderCohort(root,cohort,showWarning=true){
  if(!cohort)return;
  const section=el('section','result-block cohort-block');
  section.append(el('h3',null,`Состав: ${cohort.active_count}/${cohort.total_slots}`));
  if(showWarning&&cohort.warning)section.append(el('p','warnings',cohort.warning));
  section.append(el('p',null,`Активные участники: ${(cohort.active_slots||[]).join(', ')}`));
  for(const item of cohort.excluded||[])section.append(el('p','excluded',`Не участвует: ${item.slot}`));
  section.append(el('p','meta',`Ожидается рецензий: ${cohort.expected_reviews}`));
  root.append(section);
}
let admissionReady=false;
function readinessExplanation(data){
  const reason=nonEmptyText(data.reason);
  const count=finiteNumber(data.available_count)?String(data.available_count):'0';
  if(reason==='missing_api_key')return {
    reason:'не задан TOOKEN_API_KEY.',
    hint:'Укажите TOOKEN_API_KEY в файле .env и перезапустите приложение.'
  };
  if(reason==='not_ready')return {
    reason:'приложение ещё не завершило запуск.',
    hint:'Подождите несколько секунд и нажмите «Обновить готовность».'
  };
  return {
    reason:`готово участников: ${count} из 4.`,
    hint:'Проверьте встроенную конфигурацию и файл .env.'
  };
}
async function refreshReadiness(){
  const root=$('#readiness');
  try{
    const response=await fetch('/api/readiness');
    if(!response.ok)throw Error('readiness');
    const data=await response.json();admissionReady=data.ready===true;
    root.replaceChildren();
    if(data.cohort)renderCohort(root,data.cohort);
    if(!admissionReady){
      const explanation=readinessExplanation(data);
      const box=el('div','warnings readiness-hint');
      box.append(el('p',null,`Запуск недоступен: ${explanation.reason}`),el('p',null,`Как устранить: ${explanation.hint}`));
      root.append(box);
    }
  }catch(error){admissionReady=false;root.replaceChildren(el('p','warnings','Не удалось проверить готовность. Повторите проверку.'));}
  const retry=el('button',null,'Обновить готовность');retry.onclick=refreshReadiness;root.append(retry);
  $('#start').disabled=loading||!admissionReady;
}
function renderCollectiveView(root,d){
  // Session warnings are rendered once from top-level d.warnings; readiness has no top-level list.
  renderCohort(root,d.cohort,false);
  const seen=new Set();
  appendError(root,seen,d.error_code,d.error_message);
  const experts=Array.isArray(d.experts)?d.experts:[];
  const result=d.collective_result&&typeof d.collective_result==='object'&&!Array.isArray(d.collective_result)?d.collective_result:null;
  if(result){
    renderCollectiveSummary(root,result,seen);
    renderOutcomeSection(root,result,experts,d.status);
    renderSynthesisSection(root,result);
    renderScoresSection(root,result);
    renderReviewCoverageSection(root,d,result,seen);
  }else{
    const section=el('section','collective-result result-block');
    section.append(el('h3',null,'Коллективный результат'),el('p','muted','Коллективный результат недоступен.'));
    root.append(section);
    renderReviewCoverageSection(root,d,null,seen);
  }
  renderParticipantsSection(root,d,seen);
  renderAttemptsSection(root,d,seen);
}
function render(d){
  d=d&&typeof d==='object'?d:{};
  const root=$('#current');
  root.replaceChildren();
  root.append(el('h2',null,`Консилиум: ${nonEmptyText(d.status)||'неизвестно'} — ${nonEmptyText(d.phase)||'неизвестно'}`),el('div','text',textValue(d.question)));
  if(Array.isArray(d.warnings)&&d.warnings.length){
    const warningText=d.warnings.map(textValue).filter(Boolean).join(' · ');
    if(warningText)root.append(el('p','warnings',warningText));
  }
  if(d.protocol_version===2)renderCollectiveView(root,d);
  else renderLegacyView(root,d);
  if(TERMINAL_STATUSES.includes(d.status)){
    const retry=el('button',null,'Повторить консилиум');
    retry.onclick=()=>retryCouncil(d.session_id);
    root.append(retry);
  }
  $('#notice').textContent='';
}
async function retryCouncil(id){$('#notice').textContent='Создаём повтор…';try{const r=await fetch(`/api/council/${id}/retry`,{method:'POST'});const d=await r.json();if(!r.ok)throw Error(d.detail?.message||'Не удалось повторить');await show(d.session_id);loadHistory()}catch(e){$('#notice').textContent=e.message}}
async function loadHistory(){const root=$('#history');try{const r=await fetch(`/api/history?limit=10&offset=${pageOffset}`);const d=await r.json();root.replaceChildren();if(!d.items.length)root.append(el('p','muted','История пуста'));for(const item of d.items){const b=el('button',null,`${item.status} · ${item.question.slice(0,100)}`);b.onclick=()=>show(item.session_id);root.append(b)}$('#page').textContent=`${d.total?Math.floor(pageOffset/10)+1:0} / ${Math.max(1,Math.ceil(d.total/10))}`;$('#prev').disabled=pageOffset===0;$('#next').disabled=pageOffset+10>=d.total}catch(e){root.replaceChildren(el('p','muted','Не удалось загрузить историю'))}}
$('#start').addEventListener('click',async()=>{if(loading||!admissionReady)return;const q=$('#question').value.trim();if(!q){$('#notice').textContent='Введите вопрос';return}loading=true;$('#start').disabled=true;$('#notice').textContent='Отправляем запрос…';try{const r=await fetch('/api/council',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({question:q})});const d=await r.json();if(!r.ok)throw Error(d.detail?.message||'Не удалось принять запуск');await show(d.session_id);loadHistory()}catch(e){$('#notice').textContent=`Запрос не принят: ${e.message}. Перед повторной отправкой проверьте историю; POST не повторяется автоматически.`}finally{loading=false;await refreshReadiness()}});
$('#prev').onclick=()=>{pageOffset=Math.max(0,pageOffset-10);loadHistory()};$('#next').onclick=()=>{pageOffset+=10;loadHistory()};loadHistory();refreshReadiness();const existing=new URLSearchParams(location.search).get('session');if(existing)show(existing);
