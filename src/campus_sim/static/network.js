/* Configure contact opportunities and inspect recorded network development. */
(() => {
  const element = (tag, text) => {
    const node = document.createElement(tag);
    if (text !== undefined) node.textContent = text;
    return node;
  };
  const panel = element('details');
  panel.append(element('summary', '校园人口、关系网络与长期互动'));
  const fields = {};
  function number(name, title, value, min, max, step = 1) {
    const label = element('label', title), input = element('input');
    Object.assign(input, {type: 'number', value, min, max, step});
    input.setAttribute('aria-label', title);
    label.append(input); panel.append(label); fields[name] = input;
    return input;
  }
  const classSize = number('class_size', '每班学生人数', 5, 1, 100);
  classSize.id = 'networkClassSize';
  classSize.addEventListener('input', updateModelBudget);
  const label = element('label', '联系结构'), topology = element('select');
  topology.setAttribute('aria-label', '联系结构');
  topology.add(new Option('环形联系', 'ring'));
  topology.add(new Option('班级、宿舍、社团与跨班朋友', 'campus'));
  topology.value = 'campus';
  label.append(topology); panel.append(label);
  number('dorm_size', '每间宿舍人数', 4, 1, 12);
  number('club_count', '社团数量（0 表示不添加社团联系）', 3, 0, 30);
  number('cross_class_friends', '每人额外选择的跨班朋友数', 1, 0, 5);
  number('formation_contacts', '建立稳定联系所需完成交流次数', 2, 1, 20);
  number('estrangement_days', '连续未交流多少天标记疏远', 7, 1, 90);
  number('daily_decay', '未交流时的每日关系强度衰减', 0.015, 0, 0.2, 0.005);
  number('support_recontact_days', '获得支持后再次申请的间隔天数', 7, 1, 90);
  panel.append(element('p', '校园结构按共享班级、宿舍和社团建立稀疏联系机会，并添加跨班连接。稳定联系与疏远根据完成交流记录计算。新生人设按原模板生成，结果页提供分组行为分布。'));
  function update() {
    for (const [name, input] of Object.entries(fields)) input.disabled = name !== 'class_size' && topology.value !== 'campus';
  }
  const scenario = document.getElementById('scenario');
  let previousTopology = topology.value;
  function updateScenario() {
    const transfer = ['transfer_integration', 'intergroup_bias'].includes(scenario.value);
    if (transfer === topology.disabled) return;
    if (transfer) {
      previousTopology = topology.value;
      topology.value = 'campus';
    } else {
      topology.value = previousTopology;
    }
    topology.disabled = transfer;
    update();
  }
  scenario.addEventListener('change', updateScenario);
  topology.addEventListener('change', update);
  update();
  updateScenario();
  document.getElementById('wb-settings').append(panel);
  const previous = sharedOptions;
  sharedOptions = (...args) => {
    for (const input of Object.values(fields)) {
      if (!input.disabled && (!input.value.trim() || !input.checkValidity())) throw Error('请检查人口与网络参数');
    }
    const network = topology.value === 'campus' ? {topology: 'campus'} : {};
    if (topology.value === 'campus') {
      for (const [name, input] of Object.entries(fields)) if (name !== 'class_size') network[name] = Number(input.value);
    }
    return {...previous(...args), class_size: Number(classSize.value), network_config: network};
  };
  Object.assign(ACTION_LABELS, {relationship_formed: '建立稳定联系', relationship_estranged: '关系疏远',
    relationship_decay: '关系强度衰减', rumor_correction_received: '收到同伴澄清', support_recontact_available: '再次求助间隔已满'});
  const selector = document.getElementById('eventAction');
  if (selector) {
    for (const name of ['relationship_formed', 'relationship_estranged', 'relationship_decay', 'rumor_correction_received', 'support_recontact_available']) {
      selector.add(new Option(ACTION_LABELS[name], name));
    }
  }
  const sensitivity = [...document.querySelectorAll('select')].find(node => node.getAttribute('aria-label') === '本次变化的参数');
  if (sensitivity) sensitivity.add(new Option('校园关系网络结构', 'network_profile'));
  function table(host, headings, rows) {
    const scroll = element('div'), result = element('table'), head = element('thead'), title = element('tr'), body = element('tbody');
    scroll.className = 'repeats-table-scroll';
    for (const text of headings) { const cell = element('th', text); cell.scope = 'col'; title.append(cell); }
    head.append(title);
    for (const values of rows) { const row = element('tr'); for (const value of values) row.append(element('td', String(value ?? '资料不足'))); body.append(row); }
    result.append(head, body); scroll.append(result); host.append(scroll);
  }
  function renderNetwork(host, summary) {
    const network = summary.network;
    if (!network) return;
    const section = element('details'); section.append(element('summary', '人口、网络演变与人设行为分布'));
    section.append(element('p', `${summary.class_count} 个班级，每班上限 ${network.class_size} 人；联系机会 ${network.opportunity_edges ?? '资料不足'} 条，跨班 ${network.cross_class_edges ?? '资料不足'} 条，孤立学生 ${network.isolated_students ?? '资料不足'} 人。`));
    section.append(element('p', network.interpretation));
    table(section, ['模拟日', '已形成且未标记疏远的联系数'], network.daily_active_relationships.map(row => [row.day, row.count]));
    table(section, ['人设模板组', '学生人数', '行动记录数', '行动与状态计数'], network.persona_action_distributions.map(row => [row.template, row.n_students, row.n_action_records, JSON.stringify(row.action_status_counts)]));
    table(section, ['已有经历', '可申请支持的决策数', '选择申请次数', '选择率'], network.memory_conditioned_requests.map(row => [row.history, row.request_opportunities, row.selected_request, row.request_choice_rate.toFixed(3)]));
    table(section, ['事件引用', '日期', '主体', '变化', '记录依据'], network.transitions.slice(0, 200).map(row => [row.event_id, row.day, row.actor, ACTION_LABELS[row.action], JSON.stringify(row.detail)]));
    section.append(element('p', `共 ${network.transitions.length} 条变化，页面展示前 200 条，完整记录保存在事件日志与 summary.json。`));
    host.append(section);
  }
  window.CampusNetwork = {render: renderNetwork};
})();
