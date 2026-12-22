/* GM controls use the same bounded server configuration as CLI experiments. */
(() => {
  const node = (tag, text) => {
    const element = document.createElement(tag);
    if (text !== undefined) element.textContent = text;
    return element;
  };
  const section = node('fieldset');
  section.id = 'gmSettings';
  section.append(node('legend', '情境机制与高级验证'));
  section.append(node('p', '主实验采用受约束 LLM GM。同组政策对照共用情境模型、规则和生成协议，随各组实际经历推进情境。'));
  const advanced = node('details');
  advanced.id = 'gmAdvanced';
  advanced.append(node('summary', '高级验证设置'));
  section.append(advanced);
  const mode = node('select');
  mode.id = 'gmMode';
  mode.add(new Option('规则情境', 'off'));
  mode.add(new Option('LLM 情境（需 LLM 行动驱动）', 'llm'));
  mode.value = 'llm';
  const modeStatus = node('p', '当前情境机制 · 受约束 LLM GM');
  modeStatus.setAttribute('role', 'status');
  section.append(modeStatus);
  mode.addEventListener('change', () => {
    modeStatus.textContent = mode.value === 'llm'
      ? '当前情境机制 · 受约束 LLM GM' : '当前情境机制 · 规则情境验证';
  });
  let actionUsesLLM = Boolean(selectedActionProvider());
  actionDrivers.addEventListener('change', () => {
    const usesLLM = Boolean(selectedActionProvider());
    if (usesLLM === actionUsesLLM) return;
    actionUsesLLM = usesLLM;
    mode.value = usesLLM ? 'llm' : 'off';
    mode.dispatchEvent(new Event('change'));
  });
  const label = node('label', '验证用情境来源 ');
  label.append(mode);
  advanced.append(label);
  const inputs = {};
  for (const [key, title, value, min, max] of [
    ['gm_max_calls', 'GM 独立调用上限', 60, 1, 1000],
    ['gm_max_output_tokens', 'GM 输出上限', 2048, 512, 8192],
    ['gm_request_timeout', 'GM 超时（秒）', 180, 1, 600]
  ]) {
    const input = node('input');
    Object.assign(input, {type: 'number', value, min, max});
    inputs[key] = input;
    const field = node('label', title + ' ');
    field.append(input);
    advanced.append(field);
  }
  const identity = node('p', 'GM 使用服务端本地模型配置。行动提供商选择 local 时，共用上方运行 API 密钥，留空则读取服务启动环境；选择其他行动提供商时，GM 读取服务启动环境中的本地模型密钥。');
  section.append(identity, node('small', '普通政策对照保持 GM 条件一致。每个模拟日需要一次 GM 请求，请预留重试预算。'));
  document.getElementById('message').before(section);
  const protocol = node('div');
  protocol.id = 'policyProtocol';
  protocol.setAttribute('aria-live', 'polite');
  document.getElementById('batchPolicies').before(protocol);
  function updateProtocol() {
    const scenario = document.getElementById('scenario').value;
    const guidance = {
      support_access: '支持政策比较信息触达对象与求助门槛，观察求助、服务获得和等待情况。',
      school_bullying: '教师策略对照改变当天事件的响应方式，观察后续事件、自尊、安全感和归属感。',
      school_refusal: '拒学策略对照改变教师关怀与同伴邀请，观察主动回避、实际缺课与焦虑轨迹。',
      social_competition: '恶性竞争干预通过合作规范和透明选举约束行为，观察合作、恶性竞争、选举与心理轨迹。',
      family_economic_pressure: '经济压力强度对照检验场景暴露，观察社交选择、自尊和社会比较。',
      romantic_rejection: '拒绝概率对照检验规则专项下的场景暴露，观察拒绝后应对、自尊与情绪。',
      peer_pressure: '同伴压力强度对照检验场景暴露，观察从众、抵抗、退出及负面评价担忧。',
      rumor_spread: '流言强度对照检验场景暴露，观察转发、澄清、忽略、信任和孤独感。',
      transfer_integration: '融入方案对照固定目标学生与初始网络，比较第 14 天稳定联结率、归属感和课程参与。',
      intergroup_bias: '群际对照固定分组和配对测量。以常规同组交流为参考，比较跨组交流与跨组共同任务，在同组和跨组邀请的接纳差上观察变化。',
      discipline: '纪律处理对照固定初始插话事件，比较仅记录、修复性会谈和书面警告对后续课堂行为与教师信任的影响。',
      academic_integrity: '诚信干预对照固定评估机会与可选行为，比较规则说明、诚信教育以及教育加合规微练习。'
    };
    protocol.replaceChildren(node('p', guidance[scenario]));
  }
  document.getElementById('scenario').addEventListener('change', updateProtocol);
  updateProtocol();
  const originalOptions = sharedOptions;
  sharedOptions = () => {
    if (mode.value === 'llm' && !selectedActionProvider()) {
      advanced.open = true;
      throw Error('LLM GM 需要 LLM 行动驱动。规则行动验证请在高级验证设置中选择规则情境。');
    }
    const result = {...originalOptions(), game_master: mode.value,
      gm_max_output_tokens: Number(inputs.gm_max_output_tokens.value),
      gm_request_timeout: Number(inputs.gm_request_timeout.value),
      gm_max_calls: mode.value === 'llm' ? Number(inputs.gm_max_calls.value) : 0};
    return result;
  };
  fetch('/api/models').then(response => response.json()).then(models => {
    const local = models.local;
    identity.textContent += ' ' + local.models.join('、') + ' · ' + local.base_url;
  }).catch(() => {});

  function table(headers, rows) {
    const result = node('table'), head = node('tr');
    for (const title of headers) head.append(node('th', title));
    result.append(head);
    for (const values of rows) {
      const row = node('tr');
      for (const value of values) row.append(node('td', String(value ?? '—')));
      result.append(row);
    }
    return result;
  }
  const originalShow = show;
  show = async (name, selectedDay) => {
    await originalShow(name, selectedDay);
    if (selectedRun !== name) return;
    const host = node('details');
    document.getElementById('detail').append(host);
    host.append(node('summary', '情境与关联决策'));
    const day = node('input');
    day.setAttribute('aria-label', '情境模拟日');
    Object.assign(day, {type: 'number', min: 1, value: Math.max(1, selectedDay ?? 1)});
    const actor = node('input');
    actor.placeholder = '全部角色，或输入 s000 / t000 / c000';
    actor.setAttribute('aria-label', '筛选角色');
    const button = node('button', '查看情境'), content = node('div');
    let requestVersion = 0;
    host.append(node('label', '模拟日 '), day, actor, button, content);
    button.onclick = async () => {
      const version = ++requestVersion;
      content.textContent = '正在核验已导出的情境…';
      try {
        const params = new URLSearchParams({day: day.value});
        if (actor.value.trim()) params.set('actor', actor.value.trim());
        const data = await j('/api/runs/' + name + '/gm?' + params);
        if (version !== requestVersion || selectedRun !== name || !host.isConnected) return;
        content.replaceChildren();
        if (data.mode === 'off') {
          content.textContent = '本次运行使用规则情境。';
          return;
        }
        day.max = data.days;
        content.append(node('p', '已核验 GM 导出。以下展示可见机会及角色收到的引用，行动是否成功请结合行动轨迹查看。'));
        for (const event of data.events) {
          const details = node('details');
          details.append(node('summary', event.id + ' · ' + event.title));
          details.append(node('p', event.text), node('p', '接收角色 ' + event.recipients.join('、')));
          details.append(table(['事实 ID', '来源', '程序事实'],
            (event.grounded_facts || []).map(fact => [fact.id, fact.source, fact.text])));
          content.append(details);
        }
        content.append(table(['角色', '时段', '选择行动', 'GM 观察 ID'],
          data.decisions.map(item => [item.actor, item.period, item.action, item.gm_observation_ids.join('、')])));
      } catch (error) {
        if (version === requestVersion) content.textContent = '无法读取情境 ' + error.message;
      }
    };
    host.addEventListener('toggle', () => {
      if (host.open && !host.dataset.loaded) {
        host.dataset.loaded = 'true';
        day.value = Math.max(1, CampusReplay.currentDay() ?? selectedDay ?? 1);
        button.click();
      }
    });
  };

  const validation = node('details');
  validation.id = 'gmComparisonAdvanced';
  validation.append(node('summary', '高级验证 · GM 开／关对照'));
  validation.append(node('p', '用于检查情境机制对结果的敏感性。固定行动驱动、模型、政策、人数和天数，按同一种子配对。'));
  const compare = node('button', '启动 GM 开／关对照');
  const output = node('div');
  output.setAttribute('role', 'status');
  output.setAttribute('aria-live', 'polite');
  validation.append(compare, output);
  document.getElementById('batchMessage').before(validation);
  compare.onclick = async () => {
    try {
      if (!selectedActionProvider()) throw Error('请先选择 LLM 行动驱动');
      const seeds = document.getElementById('batchSeeds').value.split(/[,，]/).map(value => value.trim());
      if (seeds.some(value => !/^\d+$/.test(value))) throw Error('请输入整数种子');
      const data = {...sharedOptions(), game_master: 'llm',
        gm_max_calls: Number(inputs.gm_max_calls.value),
        condition: document.getElementById('condition').value,
        comparison_axis: 'game_master', seeds: seeds.map(Number)};
      const response = await fetch('/api/batches', {method: 'POST',
        headers: {'Content-Type': 'application/json'}, body: JSON.stringify(data)});
      const result = await response.json();
      if (!response.ok) throw Error(result.error);
      document.getElementById('apiKey').value = '';
      output.textContent = '已启动 ' + result.name + '，固定上方行动模型、政策与参数，仅切换 GM。';
      refresh();
    } catch (error) {output.textContent = error.message;}
  };
  const originalRender = renderRuns;
  const comparisonViews = new Map();
  renderRuns = () => {
    originalRender();
    for (const batch of latestData.batches.filter(item => !hiddenNames.has(item.name) && item.comparison_axis === 'game_master' && item.status === 'complete')) {
      if (comparisonViews.has(batch.name)) {
        const target = CampusWorkspace.batchDetails(batch.name), view = comparisonViews.get(batch.name);
        if (target && view.parentElement !== target) target.append(view);
        continue;
      }
      const host = node('div'), button = node('button', '查看 GM 开关差异');
      comparisonViews.set(batch.name, host);
      host.append(button);
      CampusWorkspace.batchDetails(batch.name)?.append(host);
      button.onclick = async () => {
        try {
          const result = await j('/api/batches/' + batch.name + '/gm');
          host.replaceChildren(button);
          host.append(node('p', 'LLM GM 相对规则情境的配对差。相同种子不能固定 LLM 采样，差异用于描述本次模拟。'));
          host.append(table(['指标', '平均差', '逐种子差'], result.metrics.map(item =>
            [item.label, item.value.mean, JSON.stringify(item.value.by_seed)])));
          for (const pair of result.pairs) {
            host.append(node('p', '种子 ' + pair.seed + '，重复 ' + (pair.repetition || 1) + '，匹配决策 ' + pair.compared + '，选择不同 ' + pair.changed));
            for (const [mode, runName] of Object.entries(pair.runs)) {
              const open = node('button', '打开 ' + mode + ' 逐日回放');
              open.onclick = () => show(batch.name + '/' + runName);
              host.append(open);
            }
            const dailyRows = [];
            for (let index = 0; index < pair.daily.off.length; index++) {
              const off = pair.daily.off[index], llm = pair.daily.llm[index];
              dailyRows.push([off.day, off.mean_stress, llm.mean_stress,
                off.mean_mood, llm.mean_mood]);
            }
            host.append(table(['天', '规则情境压力', 'LLM 情境压力', '规则情境心情', 'LLM 情境心情'], dailyRows));
            host.append(table(['学生', '天', '时段', '规则情境', 'LLM 情境'],
              pair.examples.map(item => [item.actor, item.day, item.period, item.off, item.llm])));
          }
        } catch (error) {host.append(node('p', error.message));}
      };
    }
  };
})();
