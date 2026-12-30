const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const path = require('node:path');

class Element {
  constructor(tag) {
    this.tagName = tag;
    this.className = '';
    this.textContent = '';
    this.children = [];
    this.dataset = {};
    this.hidden = false;
    this.disabled = false;
    this.open = false;
    this.value = '';
  }
  append(...nodes) { this.children.push(...nodes); }
  replaceChildren(...nodes) { this.children = [...nodes]; this.textContent = ''; }
  addEventListener() {}
}

const ids = ['readiness', 'start', 'current', 'notice', 'question', 'history',
  'page', 'prev', 'next'];
const elements = Object.fromEntries(ids.map(id => [id, new Element('div')]));
const document = {
  querySelector(selector) { return elements[selector.replace(/^#/, '')] || new Element('div'); },
  createElement(tag) { return new Element(tag); },
};
const sandbox = {
  document,
  history: { replaceState() {} },
  location: { search: '' },
  URLSearchParams,
  fetch: () => new Promise(() => {}),
  setTimeout() { return 1; },
  clearTimeout() {},
  console,
};
vm.createContext(sandbox);
let source = fs.readFileSync(path.join(__dirname, '../app/static/app.js'), 'utf8');
source += '\nglobalThis.__ui = {renderAttemptsSection, readinessExplanation, renderCohort, renderParticipantsSection, renderSynthesisSection};';
vm.runInContext(source, sandbox);

function text(node) {
  return (node.textContent || '') + node.children.map(text).join(' ');
}

test('attempts render retries, model, tokens, credits and errors', () => {
  const root = new Element('div');
  sandbox.__ui.renderAttemptsSection(root, { attempts: [
    {expert_slot: 'expert_a', stage: 'generation', attempt_number: 1,
     requested_model: 'deepseek-v4.1-flash-1214', succeeded: false,
     http_status: 429, error_code: 'rate_limited', consumption_uncertain: true},
    {expert_slot: 'expert_a', stage: 'generation', attempt_number: 2,
     requested_model: 'deepseek-v4.1-flash-1214', succeeded: true,
     http_status: 200, total_tokens: 30, cost: '0.4', cost_unit: 'credits'},
  ]}, new Set());
  const rendered = text(root);
  assert.match(rendered, /Попытки вызова моделей: 2/);
  assert.match(rendered, /попытка 1/);
  assert.match(rendered, /rate_limited/);
  assert.match(rendered, /потребление неизвестно/);
  assert.match(rendered, /deepseek-v4\.1-flash-1214/);
  assert.match(rendered, /токенов: 30/);
  assert.match(rendered, /стоимость: 0\.4 credits/);
});

test('attempts expose finish reason and content shape without response text', () => {
  const root = new Element('div');
  sandbox.__ui.renderAttemptsSection(root, { attempts: [{
    expert_slot: 'expert_b', stage: 'generation', attempt_number: 1,
    requested_model: 'claude-haiku-5-5', succeeded: false, http_status: 200,
    error_code: 'invalid_response', finish_reason: 'length',
    response_metadata: {choices_count: 1, message_present: true,
      content_present: true, content_type: 'null',
      reasoning_content_present: true},
  }]}, new Set());
  const rendered = text(root);
  assert.match(rendered, /finish_reason: length/);
  assert.match(rendered, /content: null/);
  assert.match(rendered, /reasoning_content есть/);
});

test('budget refusals have specific Russian labels and numeric diagnostics', () => {
  const root = new Element('div');
  sandbox.__ui.renderAttemptsSection(root, { attempts: [
    {expert_slot: 'expert_d', stage: 'peer_review', attempt_number: 1,
     requested_model: 'glm-5.3', succeeded: false, dispatched: false,
     error_code: 'stage_budget_exceeded',
     error_message: 'peer_review token budget exceeded',
     response_metadata: {estimated_input_tokens: 13236,
       reserved_output_tokens: 4096, safety_margin: 128,
       required_tokens: 17460, available_tokens: 18311,
       budget_limit: 100000, budget_scope: 'stage'}},
    {expert_slot: 'expert_a', stage: 'synthesis', attempt_number: 1,
     requested_model: 'deepseek-v4.1-flash-1214', succeeded: false,
     error_code: 'total_budget_exceeded',
     error_message: 'Council total token budget exceeded'},
    {expert_slot: 'expert_b', stage: 'generation', attempt_number: 1,
     requested_model: 'claude-haiku-5-5', succeeded: false,
     error_code: 'context_limit_exceeded',
     error_message: 'Input and requested output exceed the model context limit'},
  ]}, new Set());
  const rendered = text(root);
  assert.match(rendered, /исчерпан бюджет этапа \(stage_budget_exceeded\)/);
  assert.match(rendered, /исчерпан общий бюджет консилиума \(total_budget_exceeded\)/);
  assert.match(rendered, /превышен допустимый контекст модели \(context_limit_exceeded\)/);
  assert.match(rendered, /оценка входа: 13236/);
  assert.match(rendered, /резерв выхода: 4096/);
  assert.match(rendered, /запас: 128/);
  assert.match(rendered, /требуется: 17460/);
  assert.match(rendered, /доступно: 18311/);
  assert.match(rendered, /лимит: 100000/);
  assert.match(rendered, /область бюджета: stage/);
});

test('participants distinguish truncated answers from unknown completeness', () => {
  const root = new Element('div');
  sandbox.__ui.renderParticipantsSection(root, {session_id: 's', experts: [
    {expert_slot: 'expert_a', status: 'succeeded', text: 'cut', truncated: true},
    {expert_slot: 'expert_b', status: 'succeeded', text: 'unknown', truncated: null},
  ]}, new Set());
  const rendered = text(root);
  assert.match(rendered, /ответ усечён/);
  assert.match(rendered, /полнота ответа неизвестна/);
});

test('synthesis exposes truncation and unknown completeness', () => {
  const root = new Element('div');
  sandbox.__ui.renderSynthesisSection(root, {
    synthesis_status: 'succeeded', final_text: 'result', truncated: true,
  });
  assert.match(text(root), /Синтез усечён по лимиту выходных токенов/);
  const unknown = new Element('div');
  sandbox.__ui.renderSynthesisSection(unknown, {
    synthesis_status: 'succeeded', final_text: 'result', truncated: null,
  });
  assert.match(text(unknown), /Полнота синтеза неизвестна/);
});

test('readiness asks only for the single Tooken key', () => {
  const explanation = sandbox.__ui.readinessExplanation({reason: 'missing_api_key'});
  assert.match(explanation.hint, /TOOKEN_API_KEY/);
  assert.doesNotMatch(JSON.stringify(explanation), /qualification|probe|import|GROQ|OPENROUTER/i);
});

test('cohort shows all four fixed slots without qualification exclusions', () => {
  const root = new Element('div');
  sandbox.__ui.renderCohort(root, {
    active_count: 4, total_slots: 4,
    active_slots: ['expert_a', 'expert_b', 'expert_c', 'expert_d'],
    excluded: [], expected_reviews: 12, warning: null,
  });
  const rendered = text(root);
  assert.match(rendered, /Состав: 4\/4/);
  assert.match(rendered, /expert_a, expert_b, expert_c, expert_d/);
  assert.doesNotMatch(rendered, /квалифицирован|probe|import/i);
});
