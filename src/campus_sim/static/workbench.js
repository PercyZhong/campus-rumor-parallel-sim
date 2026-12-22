/* Layout composition keeps the existing controls and their event handlers alive. */
(() => {
  const node = (tag, className, text) => {
    const result = document.createElement(tag);
    if (className) result.className = className;
    if (text) result.textContent = text;
    return result;
  };
  const byId = id => document.getElementById(id);
  const config = byId('scenario').closest('.box');
  const comparison = byId('batchSeeds').closest('.box');
  const runs = byId('runs').closest('.box');
  const analysis = byId('analysisProvider').closest('.box');
  const batches = byId('batches').closest('.box');
  const results = byId('detail').closest('.box');
  const timeline = byId('events').closest('.box');
  const skip = node('a', 'wb-skip', '跳转到主要内容');
  skip.href = '#wb-main';
  const top = node('header', 'wb-top');
  const bar = node('div', 'wb-bar');
  const brand = node('a', 'wb-brand', 'CampusSimulation');
  brand.href = '#wb-config';
  bar.append(brand);
  const nav = node('nav');
  nav.setAttribute('aria-label', '实验平台导航');
  const destinations = [
    [config, 'wb-config', '设计实验'], [runs, 'wb-runs', '实验记录'],
    [results, 'wb-results', '观察与回放'], [batches, 'wb-batches', '政策对照']
  ];
  for (const [section, id, title] of destinations) {
    section.id = id;
    section.tabIndex = -1;
    const link = node('a', '', title);
    link.href = '#' + id;
    nav.append(link);
  }
  bar.append(nav);
  top.append(bar);
  const main = node('main', 'wb-main');
  main.id = 'wb-main';
  main.tabIndex = -1;
  const header = node('header', 'wb-header');
  const oldTitle = document.querySelector('body > h1');
  const notice = oldTitle.nextElementSibling;
  oldTitle.id = 'wb-page-title';
  main.setAttribute('aria-labelledby', oldTitle.id);
  header.append(oldTitle, notice);
  const trajectory = disclosure('完整行动轨迹', [timeline]);
  trajectory.id = 'wb-trajectory';
  trajectory.hidden = true;
  results.append(trajectory);
  timeline.querySelector('h2').className = 'wb-visually-hidden';
  timeline.querySelector('h2 + p').remove();
  main.append(header, config, runs, results, comparison, batches, analysis);
  document.body.prepend(skip, top, main);
  comparison.id = 'wb-comparison';
  analysis.id = 'wb-analysis';
  const views = new Map([
    ['#wb-config', {title: '设计校园实验', sections: [config]}],
    ['#wb-comparison', {title: '设计政策对照', sections: [comparison], nav: '#wb-batches'}],
    ['#wb-runs', {title: '实验记录', sections: [runs]}],
    ['#wb-results', {title: '观察与回放', sections: [results]}],
    ['#wb-batches', {title: '政策对照', sections: [batches]}],
    ['#wb-analysis', {title: 'LLM 分析报告', sections: [analysis], nav: '#wb-results'}]
  ]);
  const sections = [config, comparison, runs, results, batches, analysis];
  for (const section of sections) section.querySelector('h2').classList.add('wb-visually-hidden');
  let activeView = '#wb-config';
  function updateView(focus = false) {
    const requested = location.hash;
    if (views.has(requested)) activeView = requested;
    else if (requested && requested !== '#wb-main') {
      activeView = '#wb-config';
      history.replaceState(null, '', activeView);
    }
    const view = views.get(activeView);
    for (const section of sections) section.hidden = !view.sections.includes(section);
    oldTitle.textContent = view.title;
    document.title = view.title + ' · CampusSimulation';
    for (const link of nav.querySelectorAll('a')) {
      if (link.hash === (view.nav || activeView)) link.setAttribute('aria-current', 'page');
      else link.removeAttribute('aria-current');
    }
    if (focus) {
      main.focus({preventScroll: true});
      window.scrollTo(0, 0);
    }
  }
  window.addEventListener('hashchange', () => {
    const previousView = activeView;
    updateView(true);
    if (previousView === '#wb-results' && activeView !== '#wb-results') {
      if (selectedLive) {
        stopLivePolling();
        selectionVersion++;
      }
      CampusReplay.pause();
    } else if (previousView !== '#wb-results' && activeView === '#wb-results' && selectedLive && selectedRun) {
      showLive(selectedRun);
    }
  });
  updateView();

  function group(title, ids, twoColumns = false, target = config) {
    const fieldset = node('fieldset', 'wb-group');
    const fields = node('div', 'wb-fields' + (twoColumns ? ' wb-two' : ''));
    fieldset.append(node('legend', '', title), fields);
    for (const id of ids) {
      const control = byId(id);
      if (control) fields.append(control.closest('label'));
    }
    target.append(fieldset);
    return fieldset;
  }
  function disclosure(title, children) {
    const details = node('details', 'wb-disclosure');
    details.append(node('summary', '', title), ...children);
    return details;
  }
  const originalChildren = [...config.children];
  const scene = group('场景与政策', ['scenario', 'condition', 'competitionIntervention', 'bullyingStrategy',
    'familyLevel', 'romanceRate', 'schoolRefusalStrategy', 'peerPressureLevel', 'rumorLevel', 'transferStrategy', 'intergroupStrategy', 'disciplineStrategy', 'integrityStrategy'], true);
  scene.classList.add('wb-scene');
  const research = node('p', 'wb-research-question');
  const questions = {
    support_access:'有多少学生获得了支持？', social_competition:'学生的联结如何变化？',
    school_bullying:'学生的安全感如何变化？', family_economic_pressure:'学生的归属感如何变化？',
    romantic_rejection:'学生的心情如何变化？', school_refusal:'学生的归属感如何变化？',
    peer_pressure:'学生对负面评价的担忧如何变化？', rumor_spread:'学生之间的信任如何变化？',
    transfer_integration:'到第 14 天，有多少新生或转专业学生建立了稳定联结？',
    intergroup_bias:'跨组接触与共同任务会改变学生对不同组同伴的接纳吗？',
    discipline:'不同纪律处理如何影响后续课堂行为与学生对教师的信任？',
    academic_integrity:'诚信教育和合规练习会改变学生完成独立评估的方式吗？'
  };
  const updateQuestion = () => { research.textContent = questions[byId('scenario').value]; };
  byId('scenario').addEventListener('change', updateQuestion);
  updateQuestion();
  scene.before(research);
  const policy = config.querySelector('.policy-guide');
  const policyNote = node('small', 'wb-policy-note');
  policyNote.id = 'wb-policy-description';
  byId('condition').setAttribute('aria-describedby', policyNote.id);
  const policyNotes = Object.fromEntries([...policy.querySelectorAll('li')].map(item => {
    const code = item.querySelector('code').textContent;
    return [code, item.textContent.slice(code.length + 1)];
  }));
  function updatePolicy() { policyNote.textContent = policyNotes[byId('condition').value] || ''; }
  byId('condition').addEventListener('change', updatePolicy);
  updatePolicy();
  scene.append(policyNote);
  policy.remove();
  const guideIds = ['scenarioGuide', 'bullyingGuide', 'familyGuide', 'romanceGuide', 'schoolRefusalGuide', 'peerPressureGuide', 'rumorGuide', 'transferGuide', 'intergroupGuide', 'disciplineGuide', 'integrityGuide'];
  const scenarioGuide = disclosure('场景说明', guideIds.map(byId));
  group('实验规模', ['nStudents', 'nStaff', 'days']).classList.add('wb-scale');
  const settings = disclosure('高级设置', [scenarioGuide]);
  settings.id = 'wb-settings';
  config.append(settings);
  group('运行与服务参数', ['seed', 'capacity', 'openEvery', 'barrier', 'outreachDay'], false, settings);
  settings.before(byId('actionDrivers'));
  const modelDetails = disclosure('模型与调用设置', []);
  modelDetails.id = 'actionCallSettings';
  group('模型与调用设置', ['temperature', 'maxCalls'], true, modelDetails);
  const budgetHint = originalChildren.find(element => element.tagName === 'P' && element.querySelector('button'));
  if (budgetHint) modelDetails.append(budgetHint);
  settings.append(modelDetails);
  if (byId('gmSettings')) settings.append(byId('gmSettings'));
  const start = config.querySelector('button[onclick="launch()"]');
  start.classList.add('wb-primary');
  start.textContent = '检查并运行';
  const actions = node('div', 'wb-actions');
  const compare = node('a', '', '配置对照实验');
  compare.href = '#wb-comparison';
  document.querySelector('#wb-comparison > p').textContent =
    '沿用设计页的场景和实验规模。每个条件使用同一组人口种子。';
  const newComparison = node('a', 'wb-link-button', '新建对照');
  newComparison.href = compare.href;
  const batchList = byId('batches');
  batches.insertBefore(newComparison, batchList);
  const batchIntro = batches.querySelector('p');
  batchIntro.textContent = '用相同的人口种子比较政策与干预。';
  const compareBack = node('a', 'wb-back', '返回设计实验');
  compareBack.href = '#wb-config';
  comparison.prepend(compareBack);
  actions.append(start, compare);
  // Retain the original help text in a single expandable area.
  const remaining = originalChildren.filter(element => element.parentElement === config &&
    element.tagName !== 'H2' && !['message', 'actionDrivers'].includes(element.id));
  if (remaining.length) settings.append(disclosure('参数与角色说明', remaining));
  config.append(actions, byId('message'));

  const toolbar = node('div', 'wb-toolbar');
  const refreshButton = byId('refreshRuns');
  const clearButton = runs.querySelector('button[onclick="clearDisplayed()"]');
  toolbar.append(refreshButton, disclosure('管理记录', [byId('hiddenCount'), clearButton]), byId('runsRefreshStatus'));
  runs.prepend(toolbar);
  runs.lastElementChild.remove();
  for (const id of ['message', 'batchMessage', 'hiddenCount', 'eventStatus', 'runAnalysisReport', 'batchAnalysisReport']) {
    byId(id).setAttribute('aria-live', 'polite');
    byId(id).setAttribute('role', 'status');
  }
  const chart = byId('chart');
  chart.setAttribute('role', 'img');
  chart.setAttribute('aria-label', '逐日平均压力曲线，具体指标见选中运行和每日状态记录');
  if (!selectedRun) chart.parentElement.hidden = true;
  const originalReset = resetSelected;
  resetSelected = () => { originalReset(); chart.parentElement.hidden = true; resetTrajectory(); };

  function resetTrajectory() {
    trajectory.open = false;
    trajectory.hidden = true;
    delete trajectory.dataset.loaded;
  }
  trajectory.addEventListener('toggle', () => {
    if (trajectory.open && !trajectory.hidden && selectedRun && !selectedLive && !trajectory.dataset.loaded) {
      trajectory.dataset.loaded = selectedRun;
      loadEvents(0);
    }
  });
  const analysisBack = node('a', 'wb-back', '返回观察与回放');
  analysisBack.href = '#wb-results';
  analysis.prepend(analysisBack);
  const analysisSettings = disclosure('分析模型与密钥', [
    ...[...analysis.children].filter(item => ['LABEL', 'DATALIST', 'P'].includes(item.tagName))
  ]);
  analysisBack.after(analysisSettings);
  const analysisFields = {run: byId('analysisRun').closest('fieldset'), batch: byId('analysisBatch').closest('fieldset')};
  function chooseAnalysis(kind, name) {
    analysisBack.href = kind === 'batch' ? '#wb-batches' : '#wb-results';
    analysisBack.textContent = kind === 'batch' ? '返回政策对照' : '返回观察与回放';
    analysisSettings.hidden = kind === 'measurement';
    for (const [key, section] of Object.entries(analysisFields)) section.hidden = key !== kind;
    if (window.CampusMeasurements) {
      CampusMeasurements.host.hidden = kind !== 'measurement';
      if (kind === 'measurement') CampusMeasurements.select(name);
    }
    const analysisView = views.get('#wb-analysis');
    analysisView.title = kind === 'measurement' ? '独立测量' : 'LLM 分析报告';
    analysisView.nav = analysisBack.hash;
    if (kind !== 'measurement') {
      byId(kind === 'run' ? 'analysisRun' : 'analysisBatch').value = name;
      selectAnalysis(kind);
    }
    location.hash = 'wb-analysis';
    updateView(true);
  }
  function toolButton(label, action) {
    const button = node('button', '', label);
    button.onclick = action;
    return button;
  }
  window.CampusWorkspace = {
    chooseRunLink() {
      const link = node('a', 'wb-link-button', '从实验记录选择');
      link.href = '#wb-runs';
      return link;
    },
    openTimeline(day, actor) {
      if (trajectory.hidden) return;
      byId('eventDay').value = day > 0 ? day : '';
      byId('eventActor').value = actor || '';
      byId('eventAction').value = '';
      trajectory.dataset.loaded = selectedRun;
      trajectory.open = true;
      loadEvents(0);
      trajectory.querySelector('summary').focus();
    },
    runTools(name) {
      const box = node('div', 'wb-result-tools');
      box.append(toolButton('生成分析报告', () => chooseAnalysis('run', name)),
        toolButton('独立测量', () => chooseAnalysis('measurement', name)));
      return box;
    },
    batchDetails(name) {
      return [...batchList.querySelectorAll('[data-batch-details]')].find(item => item.dataset.batchDetails === name);
    },
    batchReport(name) { return toolButton('生成分析报告', () => chooseAnalysis('batch', name)); }
  };

  byId('detail').replaceChildren(CampusWorkspace.chooseRunLink());
  const dialog = node('dialog', 'wb-confirm');
  const title = node('h2', '', '确认实验');
  title.id = 'wb-confirm-title';
  dialog.setAttribute('aria-labelledby', title.id);
  const launchSummary = node('dl', 'wb-confirm-facts');
  const dialogActions = node('div', 'wb-actions');
  const back = toolButton('返回修改', () => dialog.close());
  const confirmLaunch = toolButton('启动实验', submit);
  confirmLaunch.classList.add('wb-primary');
  dialogActions.append(back, confirmLaunch);
  dialog.append(title, launchSummary, dialogActions);
  document.body.append(dialog);
  const originalLaunch = launch;
  launch = () => {
    if (dialog.open || start.disabled) return;
    const invalid = [...config.querySelectorAll('input,select')].find(control =>
      !control.disabled && !control.closest('[hidden]') && !control.checkValidity());
    if (invalid) {
      for (let current = invalid.parentElement; current && current !== config; current = current.parentElement) {
        if (current.tagName === 'DETAILS') current.open = true;
      }
      invalid.focus();
      invalid.reportValidity();
      byId('message').textContent = '请检查标出的参数后再启动。';
      return;
    }
    try { sharedOptions(); }
    catch (error) {
      settings.open = true;
      byId('message').textContent = error.message;
      return;
    }
    byId('message').textContent = '';
    const choice = id => byId(id).selectedOptions[0]?.textContent || '—';
    launchSummary.replaceChildren();
    for (const [key, value] of [
      ['场景', choice('scenario')], ['政策', choice('condition')],
      ['实验规模', byId('nStudents').value + ' 名学生 · ' + byId('nStaff').value + ' 名辅导员 · ' + byId('days').value + ' 天'],
      ['每日决策时段', '早上、下午、晚上'],
      ['行动驱动', selectedActionModel() || '规则驱动'],
      ['情境来源', byId('gmMode').value === 'llm' ? '受约束 LLM GM' : '规则情境'], ['随机种子', byId('seed').value]
    ]) launchSummary.append(node('dt', '', key), node('dd', '', value));
    dialog.showModal();
    back.focus();
  };
  async function submit() {
    dialog.close();
    start.disabled = true;
    start.setAttribute('aria-busy', 'true');
    start.textContent = '正在提交…';
    try { await originalLaunch(); }
    finally {
      start.disabled = false;
      start.removeAttribute('aria-busy');
      start.textContent = '检查并运行';
    }
  }
  const originalShow = show;
  show = async (name, day) => {
    resetTrajectory();
    await originalShow(name, day);
    if (selectedRun === name) {
      trajectory.hidden = false;
      location.hash = 'wb-results';
      updateView(true);
    }
  };
  const originalShowLive = showLive;
  showLive = async name => {
    resetTrajectory();
    const navigate = !location.hash || location.hash === '#wb-results' ||
      byId('message').dataset.pendingRun === name || document.activeElement?.closest('button');
    await originalShowLive(name);
    if (navigate && selectedRun === name && selectedLive) {
      location.hash = 'wb-results';
      updateView();
      results.focus({preventScroll: true});
    }
  };
  const originalHide = hideRun;
  hideRun = async name => {
    if (confirm('永久移除“' + name + '”的网页显示记录？实验文件和日志仍保留。')) await originalHide(name);
  };
  const originalClear = clearDisplayed;
  clearDisplayed = async () => {
    if (!latestData.runs.length && !latestData.jobs.length && !latestData.batches.length) return;
    if (confirm('永久清空当前运行和批次的网页显示记录？实验文件和日志仍保留。')) await originalClear();
  };
  let counter = 0, lastBatch;
  function enhance() {
    document.querySelectorAll('input,select').forEach(control => {
      if (!control.id) control.id = 'wb-control-' + (++counter);
      if (!control.name) control.name = control.id;
      if (control.tagName === 'INPUT' && !control.hasAttribute('autocomplete')) control.autocomplete = 'off';
      if (control.type === 'number') control.inputMode = 'decimal';
      if (!control.labels.length && !control.hasAttribute('aria-label')) {
        const previous = control.previousElementSibling;
        if (previous?.tagName === 'LABEL' && !previous.querySelector('input,select')) previous.htmlFor = control.id;
        else control.setAttribute('aria-label', control.placeholder || '模拟日');
      }
    });
    document.querySelectorAll('button:not([type])').forEach(button => { button.type = 'button'; });
    document.querySelectorAll('th:not([scope])').forEach(cell => { cell.scope = 'col'; });
    document.querySelectorAll('progress:not([aria-label])').forEach(progress => {
      progress.setAttribute('aria-label', '模拟运行进度');
    });
    for (const [selector, label] of [['.replay-chart', '可横向滚动的指标曲线'],
      ['.replay-network', '可滚动的角色互动图'], ['.replay-actions', '可滚动的行动记录']]) {
      document.querySelectorAll(selector + ':not([tabindex])').forEach(region => {
        region.tabIndex = 0;
        region.setAttribute('role', 'region');
        region.setAttribute('aria-label', label);
      });
    }
    document.querySelectorAll('table').forEach(table => {
      if (table.parentElement.classList.contains('wb-table-scroll')) return;
      const wrapper = node('div', 'wb-table-scroll');
      wrapper.tabIndex = 0;
      wrapper.setAttribute('role', 'region');
      wrapper.setAttribute('aria-label', '可横向滚动的数据表');
      table.before(wrapper);
      wrapper.append(table);
    });
    scenarioGuide.hidden = !guideIds.some(id => !byId(id).hidden);
    const submitted = byId('batchMessage').dataset.pendingBatch;
    if (activeView === '#wb-comparison' && submitted && submitted !== lastBatch) {
      lastBatch = submitted;
      location.hash = 'wb-batches';
    }
  }
  enhance();
  let scheduled = false;
  new MutationObserver(() => {
    if (scheduled) return;
    scheduled = true;
    requestAnimationFrame(() => { scheduled = false; enhance(); });
  }).observe(main, {childList: true, subtree: true});
})();
