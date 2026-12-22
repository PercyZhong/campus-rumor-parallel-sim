/* Support process diagnostics are computed from recorded experiment evidence. */
(() => {
  const periods = {day: '全天', morning: '上午', afternoon: '下午', evening: '晚上'};
  const actions = {
    attend: '上课', rest: '休息', peer: '同伴交流', request: '提交求助',
    accept_support: '接受支持'
  };
  const reasons = {
    service_closed: '服务未开放', queue_turn: '尚未轮到该学生',
    capacity_full: '服务名额已满', service_attempt_today: '该时段已尝试服务',
    no_pending_request: '没有待处理求助', already_pending: '已有待处理求助',
    already_supported: '已获得支持', policy_unavailable: '当天没有求助机会',
    chose_other_action: '选择其他行动', service_available_not_selected: '服务可用时选择其他行动',
    availability_unknown: '服务可用性记录不足', no_decision_record: '缺少决策记录'
  };

  function element(tag, text, className) {
    const result = document.createElement(tag);
    if (text !== undefined) result.textContent = text;
    if (className) result.className = className;
    return result;
  }

  function number(value, digits = 0) {
    return typeof value === 'number' && Number.isFinite(value)
      ? value.toFixed(digits) : '资料不足';
  }

  function percentage(value) {
    return typeof value === 'number' && Number.isFinite(value)
      ? (value * 100).toFixed(1) + '%' : '资料不足';
  }

  function table(headers, rows, label) {
    const scroll = element('div', undefined, 'support-table-scroll');
    const result = element('table');
    result.setAttribute('aria-label', label);
    const head = element('thead'), titles = element('tr');
    for (const title of headers) {
      const cell = element('th', title);
      cell.scope = 'col';
      titles.append(cell);
    }
    head.append(titles);
    const body = element('tbody');
    for (const values of rows) {
      const row = element('tr');
      for (const value of values) row.append(element('td', String(value ?? '资料不足')));
      body.append(row);
    }
    result.append(head, body);
    scroll.append(result);
    return scroll;
  }

  function disclosure(title, content) {
    const result = element('details', undefined, 'support-disclosure');
    result.append(element('summary', title), content);
    return result;
  }

  function renderMetrics(section, metrics, stages) {
    const requested = stages.find(stage => stage.id === 'requested')?.count;
    const list = element('dl', undefined, 'support-metrics');
    for (const [label, value] of [
      ['全体学生求助率', percentage(metrics.requested_rate)],
      ['全体学生获得支持率', percentage(metrics.supported_rate)],
      ['求助者获得支持率', requested === 0 ? '—' : percentage(metrics.supported_among_requested)],
      ['期末仍在等待', number(metrics.pending_count) + ' 人']
    ]) {
      const item = element('div');
      item.append(element('dt', label), element('dd', value));
      list.append(item);
    }
    section.append(list);
    section.append(element('p', '模型回答解析回落 ' + number(metrics.parse_fallback_decisions)
      + ' 次，涉及行动按程序回落选项解释。', 'support-note'));
    section.append(table(['等待指标', '天数'], [
      ['已完成服务的平均等待', number(metrics.completed_wait_mean, 2)],
      ['期末等待学生的平均已等待', number(metrics.pending_wait_mean, 2)],
      ['期末等待学生的最长已等待', number(metrics.pending_wait_max)]
    ], '等待天数'));
  }

  function renderWaiting(section, data) {
    section.append(element('h4', '等待与未完成原因'));
    const entries = data.waiting_reasons || [];
    if (entries.length) {
      section.append(table(['记录的原因', '次数', '涉及学生'], entries.map(item => [
        item.label || reasons[item.code] || item.code,
        number(item.count) + ' ' + (item.unit || ''),
        (item.actors || []).join('、') || '资料不足'
      ]), '等待与未完成原因'));
    } else {
      section.append(element('p', '当前证据中没有可列出的等待原因记录。', 'support-note'));
    }

    for (const student of data.pending_students || []) {
      const content = element('div');
      content.append(element('p', '第 ' + number(student.requested_day) + ' 天提交求助，期末已等待 '
        + number(student.wait_days) + ' 天。'));
      const decisions = student.decisions || [];
      if (decisions.length) {
        content.append(table(['模拟日', '时段', '选择行动', '记录的原因', '来源事件'],
          decisions.map(item => [
            number(item.day), periods[item.period] || item.period || '资料不足',
            actions[item.action] || item.action || '资料不足',
            reasons[item.reason] || item.reason || '资料不足', item.source_event_id
          ]), student.actor + ' 的等待期间决策'));
      } else {
        content.append(element('p', '缺少该学生等待期间的决策记录。', 'support-note'));
      }
      section.append(disclosure(student.actor + ' 的等待期间决策', content));
    }
  }

  function render(host, data) {
    host.replaceChildren();
    if (!data) return;
    const section = element('section', undefined, 'support-process');
    section.setAttribute('aria-label', '支持与求助过程诊断');
    section.append(element('h3', '支持与求助过程诊断'));
    if (data.status === 'unavailable') {
      section.append(element('p', '现有记录不足以生成过程诊断。', 'support-note'));
      for (const note of data.notes || []) section.append(element('p', note, 'support-note'));
      host.append(section);
      return;
    }

    section.append(element('p', '共 ' + number(data.population) + ' 名学生，观察 '
      + number(data.days) + ' 天。各阶段按独立学生计数。', 'support-note'));
    section.append(table(['过程阶段', '学生人数', '比较分母', '比例'],
      (data.stages || []).map(stage => [
        stage.label, number(stage.count),
        number(stage.denominator) + ' 人 · ' + (stage.denominator_label || '分母未记录'),
        stage.denominator === 0 ? '—' : percentage(stage.rate)
      ]), '支持过程阶段人数与分母'));
    renderMetrics(section, data.metrics || {}, data.stages || []);
    renderWaiting(section, data);

    if ((data.daily || []).length) {
      section.append(disclosure('逐日请求、服务与队列', table(
        ['模拟日', '新增求助', '完成服务', '日末等待', '排班与政策名额上限', '已用服务名额'],
        data.daily.map(day => [number(day.day), number(day.requested), number(day.completed),
          number(day.pending), number(day.available_slots), number(day.used_slots)]),
        '逐日请求、服务与队列')));
    }

    const coverage = data.coverage || {};
    const sources = {
      recorded_observations: '实际观察记录',
      legacy_model_decisions: '已有 LLM 决策记录',
      missing: '缺少观察记录'
    };
    section.append(element('p', '决策证据覆盖 ' + number(coverage.observed_decisions) + ' / '
      + number(coverage.expected_decisions) + '，来源为 '
      + (sources[coverage.source] || '资料不足') + '。', 'support-note'));
    if ((data.notes || []).length) {
      const notes = element('div');
      for (const note of data.notes) notes.append(element('p', note, 'support-note'));
      section.append(disclosure('统计口径与资料范围', notes));
    }
    host.append(section);
  }

  window.CampusSupport = {render};
})();
