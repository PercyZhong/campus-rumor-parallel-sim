/* Display the server-resolved intervention protocol for previews and completed runs. */
(() => {
  const kindLabels = {governance: '治理干预', exposure: '情境暴露', context: '背景机制'};
  const sourceLabels = {
    preview: '当前配置预览',
    frozen_export: '实验保存的协议',
    recorded_config: '根据实验记录配置生成'
  };

  function element(tag, text, className) {
    const result = document.createElement(tag);
    if (text !== undefined) result.textContent = text;
    if (className) result.className = className;
    return result;
  }

  function valueText(value) {
    if (value === null || value === undefined) return '未设置';
    if (typeof value === 'boolean') return value ? '启用' : '关闭';
    if (Array.isArray(value)) return value.map(valueText).join('、');
    if (typeof value === 'object') return JSON.stringify(value);
    return String(value);
  }

  function list(values) {
    const result = element('ul');
    for (const value of values || []) result.append(element('li', valueText(value)));
    return result;
  }

  function field(result, label, value) {
    const row = element('div');
    row.append(element('dt', label), element('dd', valueText(value)));
    result.append(row);
  }

  function parametersTable(parameters, label) {
    const scroll = element('div', undefined, 'protocol-table-scroll');
    const table = element('table');
    table.setAttribute('aria-label', label + '的参数含义');
    const head = element('thead'), titles = element('tr');
    for (const title of ['参数', '当前值', '含义']) {
      const cell = element('th', title);
      cell.scope = 'col';
      titles.append(cell);
    }
    head.append(titles);
    const body = element('tbody');
    for (const parameter of parameters) {
      const row = element('tr'), name = element('th', parameter.label || parameter.key);
      name.scope = 'row';
      row.append(name, element('td', valueText(parameter.value)),
        element('td', parameter.meaning || '资料不足'));
      body.append(row);
    }
    table.append(head, body);
    scroll.append(table);
    return scroll;
  }

  function renderSection(section) {
    const article = element('article', undefined, 'protocol-section');
    const heading = element('h4', section.label);
    heading.append(element('span', kindLabels[section.kind] || '实验条件', 'protocol-kind'));
    article.append(heading);
    const parameters = section.parameters || [];
    if (parameters.length) {
      const current = element('dl', undefined, 'protocol-current');
      for (const parameter of parameters) field(current, parameter.label || parameter.key, parameter.value);
      article.append(current);
    }
    const details = element('details', undefined, 'protocol-details');
    details.append(element('summary', '查看对象、执行规则与指标'));
    const definitions = element('dl', undefined, 'protocol-definitions');
    for (const [label, value] of [['干预或暴露对象', section.target],
      ['触发条件', section.trigger], ['执行方式', section.execution]]) {
      field(definitions, label, value);
    }
    details.append(definitions);
    if (section.constraints?.length) {
      details.append(element('h5', '资源与执行约束'), list(section.constraints));
    }
    if (section.outcomes?.length) {
      details.append(element('h5', '主要观察指标'), list(section.outcomes));
    }
    if (parameters.length) details.append(parametersTable(parameters, section.label));
    article.append(details);
    return article;
  }

  function render(host, document) {
    host.replaceChildren();
    if (!document) return;
    const section = element('section', undefined, 'intervention-protocol');
    section.setAttribute('aria-label', '干预协议与参数说明');
    section.append(element('h3', '干预协议与参数说明'));
    if (document.status === 'unavailable') {
      section.append(element('p', '协议所需的实验配置记录不完整。', 'protocol-note'));
    } else {
      const title = [document.scenario?.label, document.condition?.label].filter(Boolean).join(' · ');
      if (title) section.append(element('p', title, 'protocol-caption'));
      for (const item of document.sections || []) section.append(renderSection(item));
      const comparison = document.comparison || {};
      if (comparison.fixed?.length || comparison.varied?.length) {
        const details = element('details', undefined, 'protocol-details');
        details.append(element('summary', '对照实验条件'));
        if (comparison.fixed?.length) details.append(element('h5', '配对时固定的条件'), list(comparison.fixed));
        if (comparison.varied?.length) details.append(element('h5', '按所选对照改变的条件'), list(comparison.varied));
        section.append(details);
      }
    }
    if (document.notes?.length) {
      const notes = element('details', undefined, 'protocol-details');
      notes.append(element('summary', '协议口径与记录来源'), list(document.notes));
      section.append(notes);
    }
    const source = sourceLabels[document.source] || '协议记录';
    section.append(element('p', [source, document.version].filter(Boolean).join(' · '), 'protocol-note'));
    host.append(section);
  }

  window.CampusProtocol = {render};

  const scenario = document.getElementById('scenario');
  const config = scenario?.closest('.box');
  const scene = scenario?.closest('fieldset');
  if (!config || !scene) return;
  const preview = element('details', undefined, 'protocol-preview');
  preview.id = 'interventionProtocolPreview';
  const status = element('p', undefined, 'protocol-note');
  status.setAttribute('role', 'status');
  status.setAttribute('aria-live', 'polite');
  const content = element('div');
  const update = element('button', '更新协议预览');
  update.type = 'button';
  preview.append(element('summary', '干预协议预览'), status, content, update);
  document.getElementById('wb-settings').append(preview);
  preview.addEventListener('toggle', () => { if (preview.open) schedulePreview(); });
  let requestVersion = 0;
  let controller;
  let timer;

  async function refreshPreview() {
    const version = ++requestVersion;
    controller?.abort();
    controller = new AbortController();
    preview.setAttribute('aria-busy', 'true');
    content.replaceChildren();
    status.textContent = '正在读取干预协议与参数说明…';
    try {
      const options = sharedOptions();
      delete options.api_key;
      const data = {...options, condition: document.getElementById('condition').value,
        seed: Number(document.getElementById('seed').value)};
      const response = await fetch('/api/intervention-protocol', {
        method: 'POST', headers: {'Content-Type': 'application/json'},
        body: JSON.stringify(data), signal: controller.signal
      });
      const protocol = await response.json();
      if (version !== requestVersion) return;
      if (!response.ok) throw Error(protocol.error || '读取协议失败');
      render(content, protocol);
      status.textContent = '';
    } catch (error) {
      if (version !== requestVersion || error.name === 'AbortError') return;
      status.textContent = '干预协议与参数说明待更新。' + error.message;
    } finally {
      if (version === requestVersion) preview.removeAttribute('aria-busy');
    }
  }

  function schedulePreview() {
    if (!preview.open) return;
    clearTimeout(timer);
    ++requestVersion;
    controller?.abort();
    content.replaceChildren();
    status.textContent = '参数已更改，正在更新协议预览…';
    timer = setTimeout(refreshPreview, 300);
  }

  function changed(event) {
    if (!event.target.matches('input,select') || event.target.type === 'password') return;
    schedulePreview();
  }
  config.addEventListener('change', changed);
  config.addEventListener('input', changed);
  update.addEventListener('click', () => {
    clearTimeout(timer);
    refreshPreview();
  });
  const originalModels = renderModels;
  renderModels = (...args) => {
    originalModels(...args);
    schedulePreview();
  };
  schedulePreview();
})();
