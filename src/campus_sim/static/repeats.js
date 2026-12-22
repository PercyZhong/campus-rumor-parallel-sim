/* Configure repeated population-seed experiments and inspect paired differences. */
(() => {
  const byId = id => document.getElementById(id);
  const labels = {
    baseline: 'baseline（基线）', outreach: 'outreach（全体外展）',
    easier_access: 'easier_access（降低求助门槛）', targeted_outreach: 'targeted_outreach（定向外展）',
    none: '无专项干预／仅观察', private_check_in: '私下关怀', classroom_norms: '班级反欺凌规范',
    safety_plan: '保护计划', teacher_check_in: '教师私下关怀',
    teacher_peer_plan: '教师关怀与同伴联结邀请', off: 'GM 关闭', llm: 'LLM GM',
    orientation: '常规迎新', peer_mentor: '同伴导师配对', cross_class_project: '跨班小组任务',
    same_group_contact: '常规同组交流', cross_group_contact: '平等跨组交流',
    cross_group_cooperation: '跨组共同任务',
    record_only: '仅记录', restorative_plan: '修复性会谈与约定', written_warning: '私下书面警告',
    rules_only: '常规规则说明', integrity_education: '诚信教育', education_practice: '诚信教育＋合规微练习',
    random_waiting: '随机提醒', prioritize_long_wait: '优先提醒长等待学生'
  };

  function element(tag, text, className) {
    const result = document.createElement(tag);
    if (text !== undefined) result.textContent = text;
    if (className) result.className = className;
    return result;
  }

  function numeric(value, digits = 4, signed = false) {
    if (typeof value !== 'number' || !Number.isFinite(value)) return '资料不足';
    return (signed && value > 0 ? '+' : '') + value.toFixed(digits);
  }

  function percentage(value) {
    return typeof value === 'number' && Number.isFinite(value)
      ? (value * 100).toFixed(1) + '%' : '资料不足';
  }

  function table(headers, rows, label) {
    const scroll = element('div', undefined, 'repeats-table-scroll');
    const result = element('table');
    result.setAttribute('aria-label', label);
    const head = element('thead'), title = element('tr');
    for (const name of headers) {
      const cell = element('th', name);
      cell.scope = 'col';
      title.append(cell);
    }
    head.append(title);
    const body = element('tbody');
    for (const values of rows) {
      const row = element('tr');
      for (const value of values) {
        const cell = element('td');
        cell.append(value instanceof Node ? value : String(value ?? '资料不足'));
        row.append(cell);
      }
      body.append(row);
    }
    result.append(head, body);
    scroll.append(result);
    return scroll;
  }

  function directions(counts) {
    if (!counts) return '资料不足';
    return [counts.positive, counts.zero, counts.negative].map(value => numeric(value, 0)).join(' / ');
  }

  function interval(metric) {
    const bounds = metric.confidence_interval;
    if (!bounds) return metric.n_valid_seeds < 2 ? '人口种子不足' : '无法估计';
    return '[' + numeric(bounds.lower, 4, true) + ', ' + numeric(bounds.upper, 4, true) + ']';
  }

  function replayButton(batchName, runName) {
    if (!runName || !batchName) return '资料不足';
    const name = batchName + '/' + runName;
    if (!latestData.runs.some(row => row.name === name && row.run_status === 'complete') || hiddenNames.has(name)) return runName;
    const button = element('button', '回放 ' + runName);
    button.type = 'button';
    button.onclick = () => show(name);
    return button;
  }

  function supportChart(replays, days, conditionLabels, runNames) {
    const namespace = 'http://www.w3.org/2000/svg';
    const svg = document.createElementNS(namespace, 'svg');
    svg.setAttribute('viewBox', '0 0 600 173');
    svg.setAttribute('role', 'group');
    svg.setAttribute('aria-label', '逐日累计支持率曲线。选择数据点可查看对应回放。');
    svg.style.width = '100%';
    const add = (tag, attributes, text) => {
      const node = document.createElementNS(namespace, tag);
      for (const [key, value] of Object.entries(attributes)) node.setAttribute(key, value);
      if (text !== undefined) node.textContent = text;
      svg.append(node);
      return node;
    };
    const x = day => 55 + day * 517 / Math.max(1, days.at(-1));
    const y = value => 132 - 112 * value;
    for (const value of [0, 0.5, 1]) {
      add('line', {x1:55, x2:572, y1:y(value), y2:y(value), stroke:'#dce5ef'});
      add('text', {x:47, y:y(value)+4, 'text-anchor':'end', 'font-size':12, fill:'#425775'}, percentage(value));
    }
    const tick = Math.max(1, Math.ceil(days.length / 8));
    for (const day of days.filter((value, index) => index % tick === 0 || value === days.at(-1))) {
      add('text', {x:x(day), y:153, 'text-anchor':'middle', 'font-size':12, fill:'#425775'}, String(day));
    }
    replays.forEach((replay, index) => {
      const color = index ? '#1756a9' : '#617183';
      for (const frame of replay.frames) {
        if (frame.events?.some(event => event.action === 'outreach_information' && event.status === 'completed')) {
          add('line', {x1:x(frame.day), x2:x(frame.day), y1:17, y2:132, stroke:color,
            'stroke-dasharray':'2 3', 'stroke-opacity':0.65});
        }
      }
      let previous = null;
      for (const frame of replay.frames) {
        const value = frame.metrics.supported_rate;
        if (!Number.isFinite(value)) { previous = null; continue; }
        if (previous && frame.day === previous.day + 1) {
          add('line', {x1:x(previous.day), x2:x(frame.day), y1:y(previous.value), y2:y(value),
            stroke:color, 'stroke-width':2, 'stroke-dasharray':index ? 'none' : '5 3'});
        }
        const actions = CampusReplay.trendActions(frame, 'supported_rate');
        const actionText = actions.length ? '，' + CampusReplay.actionSummary(actions) : '';
        const point = add('a', {href:'#wb-results',
          'aria-label':conditionLabels[index] + '第 ' + frame.day + ' 天曲线点，支持率 ' + percentage(value) + actionText});
        if (actions.length) {
          point.append(add('title', {}, CampusReplay.actionSummary(actions)));
          point.append(add('circle', {cx:x(frame.day), cy:y(value), r:6, fill:'#fff8ef', stroke:'#a95018', 'stroke-width':1.8}));
        }
        point.append(add('circle', {cx:x(frame.day), cy:y(value), r:8, fill:'transparent'}));
        point.append(add('circle', {cx:x(frame.day), cy:y(value), r:3, fill:color}));
        point.addEventListener('click', event => {
          event.preventDefault();
          show(runNames[index], frame.day);
        });
        previous = {day:frame.day, value};
      }
    });
    const chart = element('figure');
    chart.style.margin = '0';
    chart.append(svg, element('figcaption', conditionLabels[0] + '（灰色虚线） · ' + conditionLabels[1] + '（蓝色实线） · 橙圈为相关行动，点击可打开该日回放。'));
    return chart;
  }

  function pairTrend(metric, batchName, referenceLabel, conditionLabel) {
    const host = element('div', undefined, 'repeats-pair-trend');
    const pairs = (metric.paired || []).filter(pair => pair.reference_run && pair.condition_run);
    if (metric.key !== 'supported_rate' || !pairs.length) return host;
    const title = element('h5', '有多少学生获得了支持？');
    const select = element('select');
    select.setAttribute('aria-label', '用于比较逐日支持率的配对');
    pairs.forEach((pair, index) => select.add(new Option('种子 ' + pair.seed + ' · 重复 ' + pair.repetition, index)));
    const button = element('button', '查看这对运行的逐日支持率');
    button.type = 'button';
    const result = element('div');
    result.setAttribute('aria-live', 'polite');
    host.append(title, select, button, result);
    select.onchange = () => result.replaceChildren();
    button.onclick = async () => {
      const selected = select.value, pair = pairs[Number(selected)];
      const names = [pair.reference_run, pair.condition_run].map(run => batchName + '/' + run);
      button.disabled = true;
      result.textContent = '正在读取已保存的逐日记录…';
      try {
        const replays = await Promise.all(names.map(async name => {
          if (hiddenNames.has(name)) throw Error('配对运行已隐藏');
          const response = await fetch('/api/runs/' + name + '/replay');
          if (!response.ok) throw Error('配对运行的回放不可用');
          return response.json();
        }));
        if (!host.isConnected || select.value !== selected) return;
        const available = replays.every(replay => replay.frames?.some(frame =>
          frame.day > 0 && Number.isFinite(frame.metrics.supported_rate)));
        if (!available) throw Error('这对运行缺少可比较的逐日支持率');
        result.replaceChildren();
        result.append(element('p', '同种子单次配对 · 探索性展示。比例的分母为各运行全体学生。'));
        const days = [...new Set(replays.flatMap(replay => replay.frames.map(frame => frame.day)))].sort((a,b) => a-b);
        result.append(supportChart(replays, days, [referenceLabel, conditionLabel], names));
        replays.forEach((replay, index) => {
          const deliveryDays = replay.frames.filter(frame => frame.events?.some(event =>
            event.action === 'outreach_information' && event.status === 'completed')).map(frame => frame.day);
          if (deliveryDays.length) result.append(element('p', (index ? conditionLabel : referenceLabel) +
            '的实际外展投递日 · ' + deliveryDays.join('、')));
        });
        const rows = days.map(day => [day, ...replays.map((replay, index) => {
          const frame = replay.frames.find(row => row.day === day);
          const value = frame?.metrics.supported_rate;
          if (!Number.isFinite(value)) return '资料不足';
          const point = element('button', percentage(value));
          point.type = 'button';
          point.setAttribute('aria-label', (index ? conditionLabel : referenceLabel) + '第 ' + day + ' 天回放，支持率 ' + percentage(value));
          point.onclick = () => show(names[index], day);
          return point;
        })]);
        result.append(table(['模拟日', referenceLabel, conditionLabel], rows, '同一配对的逐日支持率'));
      } catch (error) {
        if (host.isConnected && select.value === selected) result.textContent = error.message;
      } finally { button.disabled = false; }
    };
    return host;
  }

  function metricDetails(metric, batchName) {
    const result = element('details', undefined, 'repeats-details');
    result.append(element('summary', metric.label + '的逐对差异与重复波动'));
    result.addEventListener('toggle', () => {
      if (!result.open || result.dataset.loaded) return;
      result.dataset.loaded = 'yes';
      result.append(element('h5', '逐次配对差异'));
      result.append(table(['人口种子', '重复编号', '参考条件值', '当前条件值', '配对差', '参考运行', '当前运行'],
        (metric.paired || []).map(pair => [pair.seed, pair.repetition,
          numeric(pair.reference), numeric(pair.value), numeric(pair.difference, 4, true),
          replayButton(batchName, pair.reference_run), replayButton(batchName, pair.condition_run)]),
        metric.label + '的逐次配对差异'));

      result.append(element('h5', '同一人口种子内的重复波动'));
      result.append(table(['人口种子', '有效重复', '平均配对差', '配对差标准差', '参考条件标准差', '当前条件标准差', '最小差', '最大差'],
        (metric.by_seed || []).map(seed => [seed.seed, seed.n_valid_repetitions,
          numeric(seed.mean_difference, 4, true), numeric(seed.repeat_sd),
          numeric(seed.reference_repeat_sd), numeric(seed.condition_repeat_sd), numeric(seed.repeat_min, 4, true), numeric(seed.repeat_max, 4, true)]),
        metric.label + '的人口种子内重复波动'));
    });
    return result;
  }

  function recordValue(value) {
    if (value === null || value === undefined) return '未记录';
    if (typeof value === 'boolean') return value ? '启用' : '关闭';
    return typeof value === 'object' ? JSON.stringify(value) : String(value);
  }

  function provenanceDetails(provenance) {
    const details = element('details', undefined, 'repeats-details');
    details.append(element('summary', '模型与版本记录'));
    details.append(element('p', '模型修订标记（自行填写） · ' + recordValue(provenance.model_revision), 'repeats-note'));
    details.append(element('p', '修订标记用于记录本次实验，服务端实际模型版本需由部署方确认。', 'repeats-note'));
    const model = provenance.action_model || {};
    details.append(table(['行动模型配置', '记录值'], [
      ['提供商', recordValue(model.model_provider)], ['模型 ID', recordValue(model.model_id)],
      ['模型地址', recordValue(model.model_base_url)], ['思考模式', recordValue(model.model_enable_thinking)]
    ], '行动模型配置记录'));
    const parameters = provenance.action_parameters || {};
    details.append(table(['调用参数', '记录值'], [
      ['温度', recordValue(parameters.model_temperature)],
      ['每次运行调用上限', recordValue(parameters.max_model_calls)]
    ], '行动模型调用参数'));
    const gm = provenance.game_master || {};
    if (gm.conditions) details.append(table(['GM 配置项', '记录值'],
      Object.entries(gm.conditions).map(([key, value]) => [key, recordValue(value)]), 'GM 配置记录'));
    if (gm.protocol) details.append(table(['GM 协议项', '记录值'],
      Object.entries(gm.protocol).map(([key, value]) => [key, recordValue(value)]), 'GM 协议记录'));
    const versions = Object.entries(provenance.captured_versions || {});
    if (versions.length) {
      details.append(table(['代码或提示词版本项', '记录值'],
        versions.map(([key, value]) => [key, recordValue(value)]), '代码与提示词版本记录'));
    }
    const fingerprints = provenance.parameter_fingerprints || [];
    if (fingerprints.length) {
      const parameters = element('details', undefined, 'repeats-details');
      parameters.append(element('summary', '各运行参数校验值（' + fingerprints.length + ' 条）'));
      parameters.addEventListener('toggle', () => {
        if (!parameters.open || parameters.dataset.loaded) return;
        parameters.dataset.loaded = 'yes';
        parameters.append(table(['运行名称', '配置 SHA-256'], fingerprints.map(item =>
          [item.name, recordValue(item.configuration_sha256)]), '各运行参数校验值'));
      });
      details.append(parameters);
    }
    return details;
  }

  function render(host, document, batchName, scenario, axis) {
    host.replaceChildren();
    const reminder = axis === 'support_reminder';
    const referenceLabel = reminder ? '延续原安排' : (labels[document.reference_condition] || document.reference_condition);
    host.append(element('h4', '参考条件 · ' + referenceLabel));
    host.append(element('p', numeric(document.n_seeds, 0) + ' 个人口种子，每个种子 '
      + numeric(document.repetitions, 0) + ' 次重复。', 'repeats-note'));
    host.append(element('p', '差异为当前条件减参考条件。95% 区间按人口种子估计。', 'repeats-note'));
    const key = reminder ? 'checkpoint_pending_count' : axis === 'transfer_longitudinal' ? 'newcomer_final_mean_belonging' : ({
      social_competition: 'cooperation_rate', school_bullying: 'safety_mean_change',
      family_economic_pressure: 'self_esteem_mean_change', romantic_rejection: 'negative_affect_mean_change',
      school_refusal: 'absence_rate', peer_pressure: 'conform_risky_rate', rumor_spread: 'unique_reach_rate',
      transfer_integration: 'stable_contact_rate_day14', intergroup_bias: 'acceptance_gap_change', discipline: 'reoffense_rate', academic_integrity: 'post_cheating_rate'
    })[scenario] || 'supported_rate';
    for (const comparison of document.comparisons || []) {
      const pairedReference = labels[comparison.reference_condition] || referenceLabel;
      const section = element('section', undefined, 'repeats-comparison');
      section.append(element('h4', (labels[comparison.condition] || comparison.condition)
        + ' 相对 ' + pairedReference));
      const conditionLabel = labels[comparison.condition] || comparison.condition;
      const metrics = comparison.metrics || [];
      const primary = metrics.find(metric => metric.key === key) || metrics[0];
      if (primary) {
        const difference = primary.mean_difference;
        const rate = primary.key.endsWith('_rate') || ['stable_contact_rate_day14', 'acceptance_gap_change', 'cheating_rate_change'].includes(primary.key);
        const display = rate && Number.isFinite(difference)
          ? numeric(difference * 100, 2, true) + ' 个百分点'
          : numeric(difference, 4, true);
        section.append(element('p', primary.label + ' · ' + display, 'wb-comparison-answer'));
        section.append(element('p', '有效配对 ' + primary.n_valid_pairs + ' / ' + primary.n_requested_pairs
          + ' · 有效人口种子 ' + primary.n_valid_seeds, 'repeats-note'));
        if (primary.key === 'supported_rate') section.append(pairTrend(primary, batchName, pairedReference, conditionLabel));
      }
      const diagnostics = element('details', undefined, 'repeats-details');
      diagnostics.append(element('summary', '全部指标与逐次配对'));
      diagnostics.append(table(['指标', '平均配对差', '有效配对 / 请求配对', '有效人口种子', '95% 区间',
        '配对差方向（正 / 零 / 负）', '种子均差方向（正 / 零 / 负）', '与总体均差同向的种子比例'],
      (comparison.metrics || []).map(metric => [metric.label, numeric(metric.mean_difference, 4, true),
        numeric(metric.n_valid_pairs, 0) + ' / ' + numeric(metric.n_requested_pairs, 0),
        numeric(metric.n_valid_seeds, 0), interval(metric), directions(metric.directions),
        directions(metric.seed_directions), percentage(metric.seed_direction_consistency)]), '配对差异与区间'));
      for (const metric of metrics) diagnostics.append(metricDetails(metric, batchName));
      section.append(diagnostics);
      host.append(section);
    }
    if (!(document.comparisons || []).length) host.append(element('p', '当前批次没有其他条件可与参考条件比较。', 'repeats-note'));
    if (document.provenance) host.append(provenanceDetails(document.provenance));
    if (document.notes?.length) {
      const detail = element('details', undefined, 'repeats-details');
      const list = element('ul');
      for (const note of document.notes) list.append(element('li', note));
      detail.append(element('summary', '统计口径与资料范围'), list);
      host.append(detail);
    }
    if (document.version) host.append(element('p', '统计版本 · ' + document.version, 'repeats-note'));
  }

  window.CampusRepeated = {render};
  const seedInput = byId('batchSeeds');
  const policyControls = byId('batchPolicies');
  if (!seedInput || !policyControls) return;
  const fields = element('fieldset', undefined, 'repeats-settings');
  fields.id = 'repeatSettings';
  fields.append(element('legend', '人口种子与重复运行'));
  const controls = element('div', undefined, 'repeats-controls');
  const repetitions = element('input');
  Object.assign(repetitions, {id: 'batchRepetitions', type: 'number', min: 1, max: 5, step: 1, value: 1});
  const revision = element('input');
  Object.assign(revision, {id: 'batchModelRevision', type: 'text', maxLength: 100,
    placeholder: '例如 lab-20261117', autocomplete: 'off'});
  const reference = element('select');
  reference.id = 'batchReferencePolicy';
  for (const [title, control] of [['每个人口种子的重复次数', repetitions], ['通用政策对照参考条件', reference],
    ['模型修订标记（自行填写）', revision]]) {
    const label = element('label', title);
    label.append(control);
    controls.append(label);
  }
  fields.append(controls);
  fields.append(element('p', '模型修订标记为自行填写的记录标签，服务端实际模型版本需由部署方确认。', 'repeats-note'));
  fields.append(element('p', '不同条件按相同人口种子和重复编号配对。区间按人口种子估计，重复次数与人口种子数分别统计。', 'repeats-note'));
  fields.append(element('p', '项目种子同时控制人口初始化与程序环境随机事件；同种子重复固定这些程序随机流。', 'repeats-note'));
  fields.append(element('p', '教师与拒学策略对照默认参考仅观察或无专项干预，GM 对照默认参考关闭，强度对照默认参考列表中的首个值。', 'repeats-note'));
  const repeatSettings = element('details', undefined, 'wb-disclosure');
  repeatSettings.append(element('summary', '重复、参考条件与模型版本'), fields);
  seedInput.closest('label').after(repeatSettings);

  function updateReferences() {
    const selected = reference.value;
    const available = [...policyControls.querySelectorAll('input:checked')].map(input => input.value);
    reference.replaceChildren(new Option('自动选择参考条件', ''));
    for (const value of available) reference.add(new Option(labels[value] || value, value));
    reference.value = available.includes(selected) ? selected : '';
  }

  const originalCount = updateBatchCount;
  updateBatchCount = () => {
    originalCount();
    const conditions = policyControls.querySelectorAll('input:checked').length;
    const seeds = seedInput.value.split(/[,，]/).map(value => value.trim()).filter(Boolean).length;
    const repeats = Number(repetitions.value);
    const validRepeats = Number.isInteger(repeats) && repeats >= 1 && repeats <= 5;
    const count = policyControls.querySelector(':scope > p');
    if (count) count.textContent = '当前政策组合 ' + conditions + ' 政策 × ' + seeds + ' 人口种子 × '
      + (validRepeats ? repeats : '待设置') + ' 次重复 = '
      + (validRepeats ? conditions * seeds * repeats : '—') + ' 次运行';
  };
  policyControls.addEventListener('change', () => { updateReferences(); updateBatchCount(); });
  seedInput.addEventListener('input', () => updateBatchCount());
  repetitions.addEventListener('input', () => updateBatchCount());
  updateReferences();
  updateBatchCount();
  const originalOptions = sharedOptions;
  sharedOptions = (...args) => {
    const result = {...originalOptions(...args), repetitions: Number(repetitions.value)};
    if (reference.value) result.reference_policy = reference.value;
    if (revision.value.trim()) result.model_revision = revision.value.trim();
    return result;
  };

  const views = new Map();
  const originalRender = renderRuns;
  renderRuns = () => {
    originalRender();
    const batches = latestData.batches.filter(batch => batch.status === 'complete' && !hiddenNames.has(batch.name));
    const visible = new Set(batches.map(batch => batch.name));
    for (const [name, view] of views) {
      if (visible.has(name)) continue;
      view.version++;
      view.controller?.abort();
      view.host.remove();
      views.delete(name);
    }
    for (const batch of batches) {
      let view = views.get(batch.name);
      if (!view) {
        const host = element('section', undefined, 'repeats-report');
        host.setAttribute('aria-label', batch.name + '的配对重复分析');
        const button = element('button', '查看政策差异');
        const content = element('div');
        const status = element('p', undefined, 'repeats-note');
        status.setAttribute('role', 'status');
        status.setAttribute('aria-live', 'polite');
        host.append(button, status, content);
        view = {host, button, status, content, version: 0, controller: null};
        views.set(batch.name, view);
        button.onclick = async () => {
          const version = ++view.version;
          view.controller?.abort();
          view.controller = new AbortController();
          view.button.disabled = true;
          view.status.textContent = '正在读取已完成批次的配对差异…';
          try {
            const response = await fetch('/api/batches/' + encodeURIComponent(batch.name) + '/paired',
              {signal: view.controller.signal});
            const document = await response.json();
            if (version !== view.version || !view.host.isConnected || hiddenNames.has(batch.name)) return;
            if (!response.ok) throw Error(document.error || '无法读取配对分析');
            render(view.content, document, batch.name, batch.scenario, batch.comparison_axis);
            view.status.textContent = '';
          } catch (error) {
            if (version !== view.version || error.name === 'AbortError' || !view.host.isConnected) return;
            view.status.textContent = '配对分析读取失败。' + error.message;
          } finally {
            if (version === view.version) view.button.disabled = false;
          }
        };
      }
      const target = CampusWorkspace.batchDetails(batch.name);
      if (target && view.host.parentElement !== target) target.append(view.host);
    }
  };
  renderRuns();
})();
