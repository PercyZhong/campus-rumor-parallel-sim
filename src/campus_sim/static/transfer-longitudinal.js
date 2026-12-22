/* Compare the same campus cohorts through successive simulation stages. */
(() => {
  const axis = 'transfer_longitudinal';
  const byId = id => document.getElementById(id);
  const labelFor = {orientation: '常规迎新', peer_mentor: '同伴导师配对'};
  const phaseNames = {welcome: '迎新融入', cross_class_project: '跨班小组任务', academic_pressure: '课程压力'};
  const groupNames = {direct: '直接参与导师交流', via_peer: '经一次同伴接触', unreached: '未触达'};
  const element = (tag, text) => {
    const node = document.createElement(tag);
    if (text !== undefined) node.textContent = text;
    return node;
  };

  function table(title, headings, rows) {
    const scroll = element('div');
    scroll.className = 'wb-table-scroll repeats-table-scroll';
    scroll.tabIndex = 0;
    scroll.setAttribute('role', 'region');
    scroll.setAttribute('aria-label', title);
    const result = element('table');
    result.createCaption().textContent = title;
    const head = result.createTHead().insertRow();
    for (const heading of headings) {
      const cell = element('th', heading);
      cell.scope = 'col';
      head.append(cell);
    }
    const body = result.createTBody();
    for (const [label, ...values] of rows) {
      const row = body.insertRow();
      const cell = element('th', label);
      cell.scope = 'row';
      row.append(cell);
      for (const value of values) row.insertCell().textContent = value;
    }
    scroll.append(result);
    return scroll;
  }

  const number = value => value == null ? '—' : Number.isInteger(value) ? value : value.toFixed(3);
  const rate = value => value == null ? '—' : `${(value * 100).toFixed(1)}%`;

  function render(output, report, batch) {
    if (!report.pairs.length) {
      output.replaceChildren(element('p', '暂无完整的配对结果。'));
      return;
    }
    const select = element('select');
    const label = element('label', '人口种子与重复 ');
    label.append(select);
    for (const [index, pair] of report.pairs.entries()) {
      select.add(new Option(`种子 ${pair.seed} · 第 ${pair.repetition} 次重复`, index));
    }
    const panel = element('div');
    const showPair = () => {
      const {arms} = report.pairs[Number(select.value)];
      const headings = arms.map(arm => labelFor[arm.strategy] || arm.strategy);
      const results = arms.map(arm => arm.result);
      const stageRows = results[0].stages.map(stage => [
        `第 ${stage.start_day}–${stage.end_day} 天 · ${phaseNames[stage.key]}`,
        ...results.map(({stages}) => {
          const row = stages.find(item => item.key === stage.key);
          return `${number(row.cross_class_contacts)} ／ ${number(row.active_cross_class_ties)} ／ ${number(row.mean_stress)} ／ ${number(row.mean_belonging)}`;
        })
      ]);
      const stages = table('分阶段结果（跨班接触次数／阶段末活跃联系数／阶段末压力／阶段末归属感）',
        ['阶段', ...headings], stageRows);
      const metrics = table('课程压力期结束时的结果', ['指标', ...headings], [
        ['新生平均压力', ...results.map(({metrics}) => number(metrics.newcomer_final_mean_stress))],
        ['新生平均归属感', ...results.map(({metrics}) => number(metrics.newcomer_final_mean_belonging))],
        ['其他学生平均压力', ...results.map(({metrics}) => number(metrics.non_newcomer_final_mean_stress))],
        ['其他学生平均归属感', ...results.map(({metrics}) => number(metrics.non_newcomer_final_mean_belonging))]
      ]);
      const retained = table('第 14 天活跃跨班联系的持续保留', ['指标', ...headings], [
        ['第 14 天活跃联系数', ...results.map(({tie_retention: ties}) => number(ties.day14_ties))],
        ['第 21 天保留数与比率', ...results.map(({tie_retention: ties}) =>
          `${number(ties.day21_retained)} · ${rate(ties.day21_rate)}`)],
        ['最终保留数与比率', ...results.map(({tie_retention: ties}) =>
          `${number(ties.final_retained)} · ${rate(ties.final_rate)}`)]
      ]);
      const byExposure = element('details');
      byExposure.append(element('summary', '查看不同触达历程的学生状态'), element('p',
        '根据截至第 14 天的导师交流及参与者后续同伴接触划分所有学生，后续沿用同一分组。组间结果为描述性统计。'));
      const groupRows = [];
      for (const stage of results[0].stages) {
        for (const [group, name] of Object.entries(groupNames)) {
          groupRows.push([`${phaseNames[stage.key]} · ${name}`, ...results.map(({stages}) => {
            const row = stages.find(item => item.key === stage.key).groups?.[group];
            return row ? `${row.n_students} ／ ${number(row.mean_stress)} ／ ${number(row.mean_belonging)}` : '—';
          })]);
        }
      }
      byExposure.append(table('每组人数／阶段末压力／阶段末归属感', ['阶段和分组', ...headings], groupRows));
      const daily = element('details');
      daily.append(element('summary', '查看逐日变化'));
      const dailyRows = results[0].daily_trajectory.map((point, index) => [
        `第 ${point.day} 天 · ${phaseNames[point.stage]}`, ...results.map(({daily_trajectory}) => {
          const row = daily_trajectory[index];
          return `${number(row.cross_class_contacts)} ／ ${number(row.active_cross_class_ties)} ／ ${number(row.mean_stress)} ／ ${number(row.mean_belonging)}`;
        })
      ]);
      daily.append(table('逐日变化（跨班接触次／活跃跨班联系条／压力／归属感）', ['模拟日', ...headings], dailyRows));
      const actions = element('div');
      actions.className = 'wb-record-actions';
      for (const [index, arm] of arms.entries()) {
        const open = element('button', `${headings[index]} · 查看运行`);
        open.type = 'button';
        open.addEventListener('click', () => show(`${batch}/${arm.run}`));
        actions.append(open);
      }
      panel.replaceChildren(stages, metrics, retained, byExposure, daily, actions);
    };
    select.addEventListener('change', showPair);
    output.replaceChildren(label, panel);
    showPair();
  }

  function attach(host, runName) {
    const details = element('details');
    const status = element('p');
    status.setAttribute('role', 'status');
    const output = element('div');
    details.append(element('summary', '查看跨阶段融入结果'), status, output);
    host.append(details);
    let loading = false;
    let loaded = false;
    details.addEventListener('toggle', async () => {
      if (!details.open || loading || loaded) return;
      loading = true;
      status.textContent = '正在读取跨阶段结果…';
      try {
        const response = await fetch(`/api/batches/${encodeURIComponent(runName)}/transfer-longitudinal`);
        const report = await response.json();
        if (!response.ok) throw Error(report.error || '无法读取结果');
        render(output, report, runName);
        status.textContent = '';
        loaded = true;
      } catch (error) {
        status.textContent = error.message;
      } finally {
        loading = false;
      }
    });
  }

  window.CampusTransferLongitudinal = {attach};

  const scenario = byId('scenario');
  const message = byId('batchMessage');
  const section = element('details');
  section.append(element('summary', '跨阶段融入对照'));
  const stages = element('ol');
  for (const label of ['第 1–14 天 · 比较常规迎新与同伴导师配对',
    '第 15–21 天 · 两组均开展跨班小组任务', '第 22 天起 · 两组进入同等课程压力期']) {
    stages.append(element('li', label));
  }
  const start = element('button', '启动跨阶段融入对照');
  start.type = 'button';
  section.append(stages, element('p',
    '同一种子生成相同的初始校园，各组连续追踪同一批学生。规则与 LLM 行动驱动共用活动邀请机制。'), start);
  message.before(section);
  const update = () => { section.hidden = scenario.value !== 'transfer_integration'; };
  scenario.addEventListener('change', update);
  update();

  start.addEventListener('click', async () => {
    start.disabled = true;
    try {
      const tokens = byId('batchSeeds').value.split(/[,，]/).map(value => value.trim());
      if (tokens.some(value => !/^\d+$/.test(value))) throw Error('请输入用逗号分隔的整数种子');
      const data = {...sharedOptions(), comparison_axis: axis, condition: byId('condition').value,
        seeds: tokens.map(Number)};
      if (data.days < 28) throw Error('请在实验设计中将运行天数设为至少 28 天');
      message.textContent = '正在启动跨阶段融入对照…';
      const response = await fetch('/api/batches', {method: 'POST',
        headers: {'Content-Type': 'application/json'}, body: JSON.stringify(data)});
      const result = await response.json();
      if (!response.ok) throw Error(result.error || '启动失败');
      byId('apiKey').value = '';
      message.dataset.pendingBatch = result.name;
      message.textContent = '已启动 ' + result.name;
      refresh();
    } catch (error) {
      message.textContent = error.message;
    } finally {
      start.disabled = false;
    }
  });
})();
