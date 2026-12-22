/* Inspect the waiting cohort from a shared simulation checkpoint. */
(() => {
  const byId = id => document.getElementById(id);
  const labels = {
    none: '延续原安排', random_waiting: '随机提醒', prioritize_long_wait: '优先提醒长等待学生'
  };
  const el = (tag, text) => {
    const element = document.createElement(tag);
    if (text !== undefined) element.textContent = text;
    return element;
  };
  const format = value => value == null ? '—' : Number.isInteger(value) ? value : value.toFixed(2);

  function table(caption, columns, rows) {
    const result = el('table');
    result.createCaption().textContent = caption;
    const header = result.createTHead().insertRow();
    for (const text of columns) {
      const cell = el('th', text);
      cell.scope = 'col';
      header.append(cell);
    }
    const body = result.createTBody();
    for (const [title, ...values] of rows) {
      const row = body.insertRow();
      const heading = el('th', title);
      heading.scope = 'row';
      row.append(heading);
      for (const value of values) row.insertCell().textContent = value;
    }
    const scroll = el('div');
    scroll.className = 'wb-table-scroll repeats-table-scroll';
    scroll.tabIndex = 0;
    scroll.setAttribute('role', 'region');
    scroll.setAttribute('aria-label', caption);
    scroll.append(result);
    return scroll;
  }

  function render(host, report, batch) {
    const selector = el('select');
    const label = el('label', '查看同种子同重复的三组结果 ');
    label.append(selector);
    report.pairs.forEach((pair, index) => selector.add(new Option(
      `种子 ${pair.seed} · 第 ${pair.repetition} 次重复`, index)));
    const output = el('div');
    const showPair = () => {
      const pair = report.pairs[Number(selector.value)];
      const arms = pair.arms;
      const count = arms[0].students.length;
      const caption = `第 ${report.checkpoint_day} 天末的共同队列 · ${count} 人`;
      const titles = ['指标', ...arms.map(arm => labels[arm.strategy])];
      const metrics = table(caption, titles, Object.entries(report.metric_labels).map(
        ([key, title]) => [title, ...arms.map(arm => format(arm.metrics[key]))]));
      const daily = table('逐日变化（当日提醒／当日原队列获得支持／日末原队列仍等待）',
        ['模拟日', ...titles.slice(1)], arms[0].daily.map((row, index) => [`第 ${row.day} 天`,
          ...arms.map(({daily}) => {
            const day = daily[index];
            return `${day.reminded} ／ ${day.checkpoint_supported} ／ ${day.checkpoint_pending}`;
          })]));
      const details = el('details');
      details.append(el('summary', '查看原队列学生轨迹与运行记录'));
      if (count) {
        details.append(table('提醒与获得支持日期', ['学生', '原求助日', ...titles.slice(1)],
          arms[0].students.map((student, index) => [
            student.actor + (student.long_wait ? '（长等待）' : ''), `第 ${student.requested_day} 天`,
            ...arms.map(({students}) => {
              const row = students[index];
              const support = row.supported_day ? `第 ${row.supported_day} 天获支持` : '期末仍等待';
              return row.reminder_event ? `已提醒 · ${support}` : support;
            })
          ])));
      } else details.append(el('p', '共同检查点没有未处理的求助，本次配对没有发送提醒。'));
      const links = el('ul');
      for (const arm of arms) {
        const item = el('li');
        const button = el('button', labels[arm.strategy] + ' · 查看运行');
        button.type = 'button';
        button.onclick = () => show(`${batch}/${arm.run}`);
        item.append(button);
        links.append(item);
      }
      details.append(links, el('p', `共同历史校验值 ${pair.prefix_sha256}`));
      output.replaceChildren(metrics, daily, details);
    };
    selector.onchange = showPair;
    host.replaceChildren(el('p', `两种提醒组各最多联系 ${report.reminder_limit} 人。长等待指第 ${report.reminder_day} 天开始时已等待至少 ${report.long_wait_days} 天。等待统计累计到获得支持或观察期末。`), label, output);
    showPair();
  }

  function attach(host, name) {
    const details = el('details');
    const output = el('div');
    output.setAttribute('aria-live', 'polite');
    details.append(el('summary', '查看同一检查点的等候提醒结果'), output);
    host.append(details);
    let loaded = false;
    let loading = false;
    details.addEventListener('toggle', async () => {
      if (!details.open || loaded || loading) return;
      loading = true;
      output.textContent = '正在读取等候提醒结果…';
      try {
        const response = await fetch(`/api/batches/${encodeURIComponent(name)}/support-reminder`);
        const report = await response.json();
        if (!response.ok) throw Error(report.error);
        render(output, report, name);
        loaded = true;
      } catch (error) {
        output.textContent = error.message;
      } finally {
        loading = false;
      }
    });
  }

  window.CampusSupportReminder = {attach};
  const section = el('details');
  section.append(el('summary', '等候提醒分支实验'), el('p',
    '从第 4 天末的同一队列出发，比较延续原安排、随机提醒和优先提醒长等待学生。两种提醒用同样名额，原有的服务容量和排队规则照常运行。'));
  const label = el('label', '第 5 天提醒名额（每组） ');
  const limit = el('input');
  Object.assign(limit, {type: 'number', min: 1, max: 100, step: 1, value: 3, required: true});
  label.append(limit);
  const launch = el('button', '启动等候提醒分支');
  launch.type = 'button';
  section.append(label, launch);
  byId('batchMessage').before(section);
  const update = () => { section.hidden = byId('scenario').value !== 'support_access'; };
  byId('scenario').addEventListener('change', update);
  update();
  launch.onclick = async () => {
    const message = byId('batchMessage');
    launch.disabled = true;
    try {
      if (!limit.reportValidity()) return;
      const seeds = byId('batchSeeds').value.split(/[,，]/).map(value => value.trim());
      if (seeds.some(value => !/^\d+$/.test(value))) throw Error('请输入整数种子');
      const data = {...sharedOptions(), comparison_axis: 'support_reminder',
        condition: byId('condition').value, seeds: seeds.map(Number), support_reminder_limit: Number(limit.value)};
      if (data.days < 5) throw Error('请在设计实验中将运行天数设为至少 5 天');
      message.textContent = '正在启动等候提醒分支…';
      const response = await fetch('/api/batches', {method: 'POST',
        headers: {'Content-Type': 'application/json'}, body: JSON.stringify(data)});
      const result = await response.json();
      if (!response.ok) throw Error(result.error);
      byId('apiKey').value = '';
      message.dataset.pendingBatch = result.name;
      message.textContent = '已启动 ' + result.name;
      refresh();
    } catch (error) {
      message.textContent = error.message;
    } finally {
      launch.disabled = false;
    }
  };
})();
