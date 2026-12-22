/* Mechanism sensitivity and independent measurements use the existing workbench. */
(() => {
  const byId = id => document.getElementById(id);
  const el = (tag, text) => { const node = document.createElement(tag); if (text) node.textContent = text; return node; };
  const field = (host, title, node) => { const label = el('label', title); node.setAttribute('aria-label', title); label.append(node); host.append(label); return node; };
  const input = (type, value) => Object.assign(el('input'), {type, value});
  const button = (host, title, action) => { const node = el('button', title); node.type = 'button'; node.onclick = action; host.append(node); return node; };
  const status = host => { const node = el('p'); node.setAttribute('role', 'status'); host.append(node); return node; };
  const number = value => typeof value === 'number' ? value.toFixed(4) : '资料不足';
  const parameters = {
    support_stress_relief: {label: '接受辅导支持后的压力减量', initial: 0.1},
    rest_stress_relief: {label: '休息后的压力减量', initial: 0.025},
    peer_connection_gain: {label: '同伴交流发起方的联结增益系数', initial: 0.045},
    discipline_restorative_trust_gain: {label: '接受修复性计划后的教师信任增益系数', initial: 0.06,
      scene: 'discipline', arms: ['restorative_plan'], help: '作用于剩余信任空间。建议检验 0、0.03、0.06、0.12。'},
    discipline_warning_trust_loss: {label: '收到书面警告后的教师信任损失比例', initial: 0.06,
      scene: 'discipline', arms: ['written_warning'], help: '作用于当前信任值。建议检验 0、0.03、0.06、0.12。'},
    integrity_education_effect_scale: {label: '诚信教育课程的直接效果倍数', initial: 1,
      max: 2, step: 0.05, scene: 'academic_integrity', arms: ['integrity_education', 'education_practice'],
      help: '同时调整规则清晰度与合规求助熟悉度的课程增益，合规微练习按原规则生效。建议检验 0、0.5、1、2。'}
  };
  async function api(path, data) {
    const response = await fetch(path, data ? {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(data)} : {});
    const result = await response.json();
    if (!response.ok) throw Error(result.error || '请求失败');
    return result;
  }
  function table(host, headers, rows) {
    const scroll = el('div'), result = el('table'), head = el('thead'), body = el('tbody'), heading = el('tr');
    scroll.className = 'repeats-table-scroll';
    for (const text of headers) { const th = el('th', text); th.scope = 'col'; heading.append(th); }
    head.append(heading);
    for (const values of rows) { const row = el('tr'); for (const value of values) row.append(el('td', String(value ?? '资料不足'))); body.append(row); }
    result.append(head, body); scroll.append(result); host.append(scroll);
  }
  const mechanism = el('details');
  mechanism.append(el('summary', '高级验证 · 机制效果参数'));
  mechanism.append(el('p', '用于检验政策结论对程序效果假设的敏感性。每次只调整一个参数，并使用相同政策、种子和重复设置运行多个批次。'));
  const controls = {};
  for (const [key, {label, initial, max = 0.2, step = 0.005, help}] of Object.entries(parameters)) {
    const control = input('number', initial);
    Object.assign(control, {min: 0, max, step, id: key});
    controls[key] = field(mechanism, label, control);
    if (help) {
      const note = el('small', `范围 0–${max}。${help}`);
      note.id = `${key}-help`;
      control.setAttribute('aria-describedby', note.id);
      control.parentElement.append(note);
    }
  }
  mechanism.append(el('p', '通用参数的范围为 0–0.2。压力减量在对应行动成功时生效。联结增量为系数 × 接触次数的平方根倒数 ×（1 − 当前联结）。'));
  byId('wb-settings').append(mechanism);
  const scenario = byId('scenario');
  const applicable = key => !parameters[key].scene || parameters[key].scene === scenario.value;
  function updateMechanismControls() {
    for (const [key, control] of Object.entries(controls)) {
      control.disabled = !applicable(key);
      control.parentElement.hidden = control.disabled;
    }
  }
  scenario.addEventListener('change', updateMechanismControls);
  updateMechanismControls();
  const originalOptions = sharedOptions;
  sharedOptions = (...args) => {
    const settings = {};
    for (const [key, control] of Object.entries(controls)) {
      if (!applicable(key)) continue;
      if (!control.value.trim() || !control.checkValidity()) throw Error('请检查机制效果参数的范围');
      const value = Number(control.value);
      if (value !== parameters[key].initial) settings[key] = value;
    }
    return {...originalOptions(...args), mechanism_parameters: settings};
  };

  const sensitivity = el('section'); sensitivity.append(el('h3', '机制敏感性核验'));
  sensitivity.append(el('p', '选择 2–5 个已完成批次。程序核对其他配置、初始人口和版本，比较政策配对差的方向与范围。'));
  const parameter = el('select');
  for (const [key, {label}] of Object.entries(parameters)) parameter.add(new Option(label, key));
  field(sensitivity, '本次变化的参数', parameter);
  const batchChoices = el('fieldset'); batchChoices.append(el('legend', '选择批次')); sensitivity.append(batchChoices);
  const sensitivityStatus = status(sensitivity), sensitivityResult = el('div');
  const compare = button(sensitivity, '核验并比较敏感性', async () => {
    const batches = [...batchChoices.querySelectorAll('input:checked')].map(node => node.value);
    sensitivityResult.replaceChildren();
    if (batches.length < 2 || batches.length > 5) {
      sensitivityStatus.textContent = '请选择 2–5 个批次。';
      return;
    }
    compare.disabled = true; parameter.disabled = true; batchChoices.disabled = true;
    sensitivityStatus.textContent = '正在核对批次…';
    try {
      const report = await api('/api/sensitivity', {parameter: parameter.value, batches});
      sensitivityStatus.textContent = report.label + ' · 参考条件 ' + report.reference_condition;
      const variantLabel = value => {
        if (report.parameter !== 'network_profile') return value;
        const structure = JSON.parse(value);
        return `${structure.topology} · 宿舍 ${structure.dorm_size} · 社团 ${structure.club_count} · 跨班 ${structure.cross_class_friends}`;
      };
      table(sensitivityResult, ['条件', '参考条件', '指标', '参数值', '政策配对差', '种子均值差 95% 区间', '有效种子', '各参数值方向一致'],
        report.metrics.flatMap(metric => metric.estimates.map(row => [metric.condition,
          metric.reference_condition ?? report.reference_condition, metric.label, variantLabel(row.value),
          number(row.mean_difference), row.confidence_interval ? number(row.confidence_interval.lower) + ' 至 ' + number(row.confidence_interval.upper) : '资料不足', row.n_valid_seeds,
          metric.direction_consistent === null ? '资料不足' : metric.direction_consistent ? '是' : '否'])));
      for (const note of report.notes) sensitivityResult.append(el('p', note));
      button(sensitivityResult, '下载敏感性报告', () => {
        const url = URL.createObjectURL(new Blob([JSON.stringify(report, null, 2)], {type: 'application/json'}));
        const link = Object.assign(el('a'), {href: url, download: 'mechanism-sensitivity.json'});
        link.click(); setTimeout(() => URL.revokeObjectURL(url), 1000);
      });
    } catch (error) { sensitivityStatus.textContent = error.message; }
    finally { compare.disabled = false; parameter.disabled = false; batchChoices.disabled = false; }
  });
  sensitivity.append(sensitivityResult);
  const advanced = el('details'); advanced.append(el('summary', '高级验证 · 跨批次敏感性'), sensitivity);
  byId('wb-batches').append(advanced);
  let displayedBatches = null;
  function updateBatchChoices() {
    const spec = parameters[parameter.value];
    const eligible = latestData.batches.filter(batch => {
      if (batch.status !== 'complete' || hiddenNames.has(batch.name)) return false;
      if (!spec?.scene) return true;
      if (batch.scenario !== spec.scene || batch.comparison_axis !== spec.scene) return false;
      const declared = Array.isArray(batch.conditions) ? batch.conditions : [];
      const recorded = declared.length ? declared : Object.keys(batch.by_condition || {});
      const values = recorded.length ? recorded : (batch.executions || []).map(item => item.condition);
      const conditions = new Set(values.filter(value => typeof value === 'string' && value));
      return conditions.size >= 2 && spec.arms.some(arm => conditions.has(arm));
    });
    const names = eligible.map(batch => batch.name);
    if (displayedBatches?.length === names.length && displayedBatches.every((name, i) => name === names[i])) return;
    const chosen = new Set([...batchChoices.querySelectorAll('input:checked')].map(node => node.value));
    batchChoices.replaceChildren(el('legend', '选择批次'));
    for (const name of names) {
      const check = input('checkbox', name);
      check.checked = chosen.has(name);
      field(batchChoices, name, check);
    }
    if (!names.length) batchChoices.append(el('p', '暂无符合所选参数要求的已完成批次。'));
    displayedBatches = names;
  }
  parameter.addEventListener('change', () => {
    sensitivityStatus.textContent = '';
    sensitivityResult.replaceChildren();
    updateBatchChoices();
  });

  const measurement = el('section'); measurement.append(el('h3', '独立测量 · Rater / Surveyor'));
  measurement.append(el('p', 'Rater 编码已记录对话。Surveyor 根据冻结角色快照回答 RSES，由程序计分。测量文件保存后可核验原文引用和计分；引擎内部心理状态可在“结果与轨迹”中另行查看。'));
  const run = field(measurement, '已完成实验', el('select'));
  const role = field(measurement, '测量任务', el('select'));
  role.add(new Option('行为对话 Rater', 'rater')); role.add(new Option('初末 RSES Surveyor', 'surveyor'));
  const actor = field(measurement, 'Surveyor 学生编号', input('text', 's000'));
  actor.disabled = true; role.onchange = () => { actor.disabled = role.value !== 'surveyor'; };
  const packets = field(measurement, '最多测量证据包（初末问卷需要 2 包）', input('number', 2));
  Object.assign(packets, {min: 1, max: 100});
  const calls = field(measurement, '独立调用预算', input('number', 20)); Object.assign(calls, {min: 1, max: 500});
  const tag = field(measurement, '测量编号（重用可恢复，独立重测请换编号）', input('text', 'web-check'));
  const revision = field(measurement, '模型修订标记', input('text', 'unversioned'));
  const key = field(measurement, '本地模型 API 密钥', input('password', '')); key.autocomplete = 'off';
  key.placeholder = '可使用服务环境中已配置的密钥';
  const message = status(measurement), output = el('div');
  let job = null, version = 0;
  const request = action => ({action, name: run.value, role: role.value, actor: actor.value.trim(),
    max_packets: Number(packets.value), max_calls: Number(calls.value), measurement_id: tag.value.trim(),
    model_revision: revision.value.trim(), ...(action === 'start' && key.value ? {api_key: key.value} : {})});
  const previewButton = button(measurement, '预览测量范围与调用数', async () => {
    const current = ++version; message.textContent = '正在核验测量输入…';
    try { const result = await api('/api/measurements', request('preview'));
      if (current === version) message.textContent = '已选 ' + result.selected_packets + ' / ' + result.total_packets + ' 个证据包；预计新调用 ' + result.required_calls + ' 次，缓存命中 ' + result.cache_hits + '，建议预算 ' + result.recommended_max_calls + '。';
    } catch (error) { if (current === version) message.textContent = error.message; }
  });
  const launch = button(measurement, '开始独立测量', async () => {
    launch.disabled = true; run.disabled = true; previewButton.disabled = true;
    try {
      const result = await api('/api/measurements', request('start'));
      job = result.job; key.value = ''; cancel.disabled = false; message.textContent = '独立测量进行中…'; poll();
    } catch (error) { message.textContent = error.message; unlock(); }
  });
  const cancel = button(measurement, '终止测量', async () => {
    try { await api('/api/measurement-cancel', {job}); message.textContent = '正在终止测量…'; }
    catch (error) { message.textContent = error.message; }
  }); cancel.disabled = true;
  const reportChoice = field(measurement, '已有测量报告', el('select'));
  async function listReports() {
    const current = ++version, name = run.value;
    reportChoice.replaceChildren(); output.replaceChildren();
    if (!name) return;
    const result = await api('/api/measurements?name=' + encodeURIComponent(name));
    if (current !== version || name !== run.value) return;
    for (const report of result.reports) reportChoice.add(new Option(report.role + ' · ' + report.file, report.file));
  }
  button(measurement, '刷新报告列表', () => listReports().catch(error => { message.textContent = error.message; }));
  button(measurement, '核验并查看报告', async () => {
    if (!run.value || !reportChoice.value) { message.textContent = '请先选择已完成实验及测量报告。'; return; }
    const current = ++version; message.textContent = '正在核验来源、引用与计分…'; output.replaceChildren();
    try {
      const report = await api('/api/measurements?name=' + encodeURIComponent(run.value) + '&file=' + encodeURIComponent(reportChoice.value));
      if (current !== version) return;
      message.textContent = '已核验 · ' + report.status + ' · 模型 ' + report.model.model + ' · ' + report.prompt_version;
      output.append(el('p', '报告：' + report.file + '；已选 ' + report.scope.selected_packets + ' / ' + report.scope.total_packets + ' 个证据包。'));
      output.append(el('p', '覆盖状态 ' + JSON.stringify(report.status_counts)));
      if (report.role === 'surveyor') {
        table(output, ['学生', '初始 RSES', '末日 RSES', '变化'], report.statistics.paired_initial_final.map(row => [row.actor, row.baseline, row.final, row.delta]));
        output.append(el('p', '完整初末配对 ' + report.statistics.n_paired + ' 人，平均变化 ' + number(report.statistics.mean_paired_delta)));
      } else table(output, ['行为维度', '有证据评分数', '均值'], Object.entries(report.statistics).map(([name, row]) => [name, row.n_scored, number(row.mean)]));
      for (const note of report.limitations) output.append(el('p', note));
      const detail = el('details'); detail.append(el('summary', '查看已核验的逐项回答与引用（最多展示 200 项）'));
      const pre = el('pre', JSON.stringify(report.rows.slice(0, 200), null, 2)); pre.style.whiteSpace = 'pre-wrap'; pre.style.overflowWrap = 'anywhere'; detail.append(pre); output.append(detail);
    } catch (error) { if (current === version) message.textContent = error.message; }
  });
  function unlock() { launch.disabled = false; run.disabled = false; previewButton.disabled = false; cancel.disabled = true; }
  async function poll() {
    try {
      const result = await api('/api/measurement-job?job=' + job);
      if (['running', 'cancelling'].includes(result.status)) { cancel.disabled = !result.can_cancel; setTimeout(poll, 2500); return; }
      message.textContent = '任务 ' + result.status + (result.result ? ' · ' + (result.result.file || result.result.error_code || result.result.status) : '');
      unlock(); await listReports();
    } catch (error) { message.textContent = error.message; unlock(); }
  }
  run.onchange = () => { version++; message.textContent = ''; listReports().catch(error => { message.textContent = error.message; }); };
  measurement.append(output); byId('wb-analysis').append(measurement);
  window.CampusMeasurements = {
    host: measurement,
    select(name) {
      if (!run.disabled && name && run.value !== name) {
        run.value = name;
        run.onchange();
      }
    }
  };
  const oldRender = renderRuns;
  renderRuns = () => {
    oldRender();
    updateBatchChoices();
    const selected = run.value;
    run.replaceChildren(new Option('请选择已完成实验', ''));
    for (const item of latestData.runs.filter(row => row.run_status === 'complete' && !hiddenNames.has(row.name) && !hiddenNames.has(row.name.split('/')[0]))) run.add(new Option(item.name, item.name));
    run.value = selected;
    if (selected && run.value !== selected) { version++; output.replaceChildren(); reportChoice.replaceChildren(); }
  };
  renderRuns();
})();
