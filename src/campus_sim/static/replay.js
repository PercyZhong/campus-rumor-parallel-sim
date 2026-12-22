/* Daily replay uses recorded snapshots only; it never calls a model. */
window.CampusReplay = (() => {
  let active = null;
  const labels = {
    stress:'压力',mood:'心情',connection:'联结',belonging:'归属感',self_esteem:'自尊',safety:'安全感',
    academic_engagement:'学业投入',self_efficacy:'自我效能',help_seeking_belief:'求助信念',
    social_avoidance:'社交回避',family_pressure:'家庭经济压力',social_comparison:'社会比较',
    positive_affect:'积极情绪',negative_affect:'消极情绪',school_anxiety:'社交焦虑相关状态',
    low_mood:'低心情状态',evaluation_fear:'负面评价担忧',trust:'信任',loneliness:'孤独感'
  };
  const statuses = {completed:'完成',rejected:'拒绝',accepted:'接受',declined:'婉拒',
    offered:'已邀请',received:'已收到',observed:'已观察',observed_only:'仅观察',
    none:'无',seen:'已接触',share:'转发',correct:'澄清',ignore:'忽略',
    cooperate:'合作',compete:'竞争',undermine:'恶性竞争',supportive:'正向影响',harmful:'负向影响',
    cast:'已投票',expressed:'已表达',seek_support:'尝试寻求支持',reflect:'自我反思',
    withdraw:'退缩',connect:'主动联结',status_compete:'地位竞争',avoided:'主动回避',
    available:'可参与',skipped:'跳过',independent:'独立完成',authorized_help:'合规求助后提交',unauthorized_help:'违规求助后提交',not_completed:'未完成',interrupted_turn:'插话',respected_turns:'遵守发言顺序',issued:'已送达',not_met:'未达成',recorded:'已登记',contributed:'参与分工',passed:'未参与分工',incomplete:'未共同完成',exposed:'受到压力',conform_risky:'冒险从众',resist:'拒绝从众',no_pressure:'无压力'};
  const extraActions = {club_copresence:'社团共同活动',student_state:'日末状态',
    school_refusal_intervention:'教师拒学场景关怀'};
  const interventionLabels = {private_check_in:'私下关怀', classroom_norms:'班级反欺凌规范',
    safety_plan:'保护计划', teacher_check_in:'教师私下关怀', teacher_peer_plan:'教师关怀与同伴联结邀请',
    check_in:'学业关怀', study_plan:'学习计划'};
  const roleLabels = {student:'学生',student_adviser:'辅导员',teacher:'教师'};
  const finite = value => typeof value === 'number' && Number.isFinite(value);
  const actionName = code => extraActions[code] || (typeof actionLabel === 'function' ? actionLabel(code) : code);
  const statusName = (code, action) => action==='integrity_choice' && code==='withdraw'
    ? '退出评估' : statuses[code] || code;
  const el = (tag, text, className) => {
    const node = document.createElement(tag);
    if (text !== undefined) node.textContent = text;
    if (className) node.className = className;
    return node;
  };
  const svgEl = (tag, attrs = {}, text) => {
    const node = document.createElementNS('http://www.w3.org/2000/svg', tag);
    for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, value);
    if (text !== undefined) node.textContent = text;
    return node;
  };
  const actorName = actor => (roleLabels[actor.role] || '主体') + ' ' + actor.id + (actor.committee ? '（心理委员）' : '') + (actor.transfer_newcomer ? '（融入观察对象）' : '') + (actor.intergroup_team ? '（'+actor.intergroup_team+' 组）' : '');
  const format = (key, value) => !finite(value) ? '未记录' : key.endsWith('_rate') ? (100*value).toFixed(1)+'%' : value.toFixed(3);

  // Match executed interventions and scene outcomes to the state variables they can affect.
  const trendRules = {
    request: ['发起求助', {completed:'requested_rate help_seeking_belief'}],
    accept_support: ['获得辅导员支持', {completed:'supported_rate stress mood'}],
    staff_follow_up: ['辅导员跟进', {completed:'stress mood'}],
    outreach_information: ['送达支持服务信息', {completed:'requested_rate supported_rate'}],
    academic_check_in: ['教师学业关怀', {completed:'academic_engagement self_efficacy'}],
    peer_support_offer: ['接受心理委员支持', {accepted:'connection'}],
    bullying_incident: ['发生欺凌事件', {observed:'self_esteem safety belonging stress mood'}],
    bullying_support: ['教师欺凌干预', {received:'self_esteem safety belonging stress'}],
    school_refusal_intervention: ['教师拒学关怀', {offered:'school_anxiety low_mood social_avoidance stress mood'}],
    school_refusal_peer_offer: ['接受同伴联结邀请', {accepted:'school_anxiety social_avoidance connection belonging'}],
    family_pressure_exposure: ['家庭经济压力暴露', {completed:'family_pressure stress self_esteem social_comparison'}],
    family_social_choice: ['家庭压力下的社交选择', {
      connect:'self_esteem social_comparison belonging stress', withdraw:'self_esteem social_comparison belonging stress',
      status_compete:'self_esteem social_comparison belonging stress'
    }],
    social_choice: ['社交竞争选择', {
      cooperate:'connection belonging mood stress', compete:'self_efficacy stress',
      undermine:'belonging mood stress social_avoidance'
    }],
    social_impact: ['同伴行为影响', {
      supportive:'connection belonging mood stress', harmful:'belonging mood stress social_avoidance'
    }],
    romantic_outcome: ['恋爱邀请结果', {
      accepted:'self_esteem positive_affect negative_affect mood stress',
      rejected:'self_esteem positive_affect negative_affect mood stress'
    }],
    romantic_coping: ['被拒绝后的应对', {
      seek_support:'help_seeking_belief', reflect:'negative_affect positive_affect self_esteem stress',
      withdraw:'negative_affect positive_affect self_esteem belonging'
    }],
    peer_pressure_choice: ['同伴压力下的选择', {
      conform_risky:'evaluation_fear self_esteem stress mood academic_engagement',
      resist:'evaluation_fear self_esteem stress', withdraw:'evaluation_fear self_esteem stress social_avoidance'
    }],
    rumor_exposure: ['接触流言', {seen:'trust'}],
    rumor_response: ['流言回应', {share:'stress', correct:'trust loneliness'}],
    transfer_exchange: ['完成融入交流', {completed:'connection belonging transfer_belonging'}],
    integrity_lesson: ['完成学习活动', {completed:'integrity_assessment_cheating_rate integrity_post_cheating_rate integrity_rule_clarity'}],
    integrity_practice: ['完成合规微练习', {completed:'integrity_assessment_cheating_rate integrity_post_cheating_rate integrity_authorized_help_rate'}],
    discipline_warning: ['送达书面警告', {issued:'discipline_teacher_trust discipline_reoffense_rate'}],
    discipline_repair_plan: ['接受修复约定', {accepted:'discipline_teacher_trust discipline_reoffense_rate'}],
    discipline_plan_review: ['完成修复约定', {completed:'discipline_reoffense_rate'}],
    discipline_incident: ['观察到后续插话', {observed:'discipline_reoffense_rate'}],
    intergroup_contact: ['完成活动交流', {completed:'intergroup_cross_acceptance_rate intergroup_same_acceptance_rate intergroup_exclusion_rate connection belonging'}],
    intergroup_joint_task: ['完成共同任务', {completed:'intergroup_cross_acceptance_rate intergroup_exclusion_rate'}],
    relationship_formed: ['形成稳定联结', {completed:'transfer_stable_contact_rate transfer_active_contact_rate intergroup_active_tie_rate'}],
    relationship_estranged: ['稳定联结疏远', {completed:'transfer_active_contact_rate intergroup_active_tie_rate'}],
  };
  function trendActions(frame, key, student = '') {
    const metric = key.replace(/^mean_/, '');
    return (frame.events || []).filter(event => {
      const fields = trendRules[event.action]?.[1][event.status]?.split(' ');
      if (!fields?.includes(metric)) return false;
      if (event.action==='discipline_incident' && event.detail?.index_incident) return false;
      if (event.action.startsWith('discipline_') && student) return event.subjects?.includes(student);
      if (event.action.startsWith('relationship_')) {
        const relevant = metric === 'intergroup_active_tie_rate' ? event.detail?.cross_group_tie : event.detail?.transfer_contact;
        if (!relevant) return false;
      }
      if (event.action==='intergroup_contact' && metric==='intergroup_cross_acceptance_rate' &&
          event.detail?.group_relation!=='cross') return false;
      if (event.action==='intergroup_contact' && metric==='intergroup_same_acceptance_rate' &&
          event.detail?.group_relation!=='same') return false;
      if (['transfer_exchange','intergroup_contact'].includes(event.action) && student) return event.subjects?.includes(student);
      if (event.action === 'academic_check_in'  && metric === 'self_efficacy' &&
          event.detail?.approach !== 'study_plan') return false;
      // A teacher records this intervention on behalf of its recipient.
      const recipient = event.action === 'school_refusal_intervention' ? event.detail?.student_id : event.actor;
      return !student || recipient === student;
    });
  }
  const actionSummary = events => {
    const counts = new Map();
    for (const {action} of events) counts.set(action,(counts.get(action)||0)+1);
    return [...counts].map(([action,count])=>trendRules[action][0]+' '+count+' 条').join('、');
  };

  function stop() { if (active) active.pause(); active = null; }

  function mount(host, data, context = {}) {
    stop();
    if (data.schema_version !== 1 || data.frames.length !== data.last_day+1 ||
        data.frames.some((frame,index)=>frame.day !== index)) throw Error('回放时间点不完整');
    const app = {day:data.live_status?data.last_day:Math.max(0,Math.min(data.last_day,context.day??data.last_day)),follow:Boolean(data.live_status),timer:null,pause(){if(this.timer!==null)clearTimeout(this.timer);this.timer=null;play.textContent='播放';}};
    active = app;
    host.replaceChildren();host.className='campus-replay';
    const viewHeader=el('header',undefined,'replay-header');
    const heading=el('h3'),question=el('p',undefined,'replay-question');
    const mainMetric=el('div',undefined,'replay-primary-metric');
    viewHeader.append(heading,question,mainMetric);host.append(viewHeader);
    const scenario=data.scenario||context.scenario||'support_access';
    const condition=data.condition||context.condition;
    const conditionNames={baseline:'基线',outreach:'全体外展',easier_access:'降低求助门槛',targeted_outreach:'定向外展'};
    const isSupport=scenario==='support_access';
    const research={
      social_competition:['学生的联结如何变化？','mean_connection'],
      school_bullying:['学生的安全感如何变化？','mean_safety'],
      family_economic_pressure:['学生的归属感如何变化？','mean_belonging'],
      romantic_rejection:['学生的心情如何变化？','mean_mood'],
      school_refusal:['学生的归属感如何变化？','mean_belonging'],
      peer_pressure:['学生对负面评价的担忧如何变化？','mean_evaluation_fear'],
      rumor_spread:['学生之间的信任如何变化？','mean_trust'],
      transfer_integration:['有多少目标学生已经形成稳定联结？','transfer_stable_contact_rate'],
      intergroup_bias:['有多少学生接受了等价的跨组邀请？','intergroup_cross_acceptance_rate'],
      discipline:['观察到再次违纪的学生比例如何变化？','discipline_reoffense_rate'],
      academic_integrity:['干预后有多少评估机会出现了作弊？','integrity_post_cheating_rate']
    };
    const [researchQuestion,primaryKey]=isSupport?['有多少学生获得了支持？','supported_rate']:
      (research[scenario]||['学生的压力如何变化？','mean_stress']);
    question.textContent=researchQuestion;
    const population=data.n_students??context.n_students??data.actors.filter(row=>row.role==='student').length;
    const liveBanner=el('div',undefined,'replay-live-status'),liveProgress=el('progress'),liveText=el('small');liveProgress.max=100;liveBanner.append(liveProgress,liveText);host.append(liveBanner);
    const warnings=el('details',undefined,'replay-warning');host.append(warnings);
    function updateWarnings(){warnings.hidden=!data.warnings.length;warnings.replaceChildren(el('summary','数据说明（'+data.warnings.length+' 项）'));const list=el('ul');for(const warning of data.warnings)list.append(el('li',warning));warnings.append(list);}
    const controls=el('div',undefined,'replay-controls');
    const first=el('button','回到第 0 天'),prev=el('button','上一天'),play=el('button','播放'),next=el('button','下一天');
    const speed=el('select');speed.setAttribute('aria-label','播放速度');
    for(const [value,text] of [['2000','0.5 天/秒'],['1000','1 天/秒'],['500','2 天/秒']])speed.add(new Option(text,value));speed.value='1000';
    const speedLabel=el('label','速度 ');speedLabel.append(speed);
    const follow=el('input');follow.type='checkbox';follow.checked=app.follow;follow.setAttribute('aria-label','跟随最新完成日');
    const followLabel=el('label','跟随最新完成日 ');const goLive=el('button','回到实时');followLabel.append(follow);controls.append(first,prev,play,next,speedLabel,followLabel,goLive);host.append(controls);
    const time=el('div',undefined,'replay-time'),slider=el('input'),clock=el('output');
    slider.type='range';slider.min='0';slider.max=String(data.last_day);slider.step='1';slider.value=String(app.day);slider.setAttribute('aria-label','回放模拟日');clock.setAttribute('aria-live','polite');time.append(slider,clock);host.append(time);
    const options=el('div',undefined,'replay-options'),actorSelect=el('select'),metricSelect=el('select');
    actorSelect.setAttribute('aria-label','回放主体');actorSelect.add(new Option('全部主体 / 全体均值',''));
    for(const actor of data.actors)actorSelect.add(new Option(actorName(actor),actor.id));
    const actorLabel=el('label','主体 ');actorLabel.append(actorSelect);const metricLabel=el('label','曲线指标 ');metricLabel.append(metricSelect);
    const metrics=new Map();
    function updateMetrics(){
      const selected=metricSelect.value;metrics.clear();metricSelect.replaceChildren();
      const points=data.last_day?data.frames.slice(1):data.frames;
      for(const [key,label] of Object.entries(labels))if((data.last_day||['stress','mood','connection','belonging','academic_engagement','self_efficacy','help_seeking_belief','social_avoidance'].includes(key))&&points.some(frame=>finite(frame.metrics['mean_'+key])))metrics.set('mean_'+key,label);
      for(const [key,label] of [['requested_rate','累计求助率'],['supported_rate','累计获得支持率'],['low_connection_7d_rate','持续低联结率'],
        ['transfer_stable_contact_rate','目标学生累计稳定联结率'],['transfer_active_contact_rate','目标学生当前稳定联结率'],
        ['transfer_belonging','目标学生平均归属感'],['intergroup_cross_acceptance_rate','跨组接纳率'],
        ['intergroup_same_acceptance_rate','同组接纳率'],['intergroup_exclusion_rate','选择性排斥率'],
        ['intergroup_active_tie_rate','仍有跨组稳定联结的比例'],['discipline_reoffense_rate','累计随访再违纪率'],
        ['discipline_attendance_rate','累计随访出勤率'],['discipline_teacher_trust','对本班教师的信任'],['integrity_post_cheating_rate','累计干预后机会作弊率'],
        ['integrity_assessment_cheating_rate','当次机会作弊率'],['integrity_submission_rate','当次提交率'],
        ['integrity_authorized_help_rate','当次合规求助率'],['integrity_rule_clarity','规则清晰度']])if(data.frames.some(frame=>finite(frame.metrics[key])))metrics.set(key,label);
      for(const [key,label] of metrics)metricSelect.add(new Option(label,key));if(metrics.has(selected))metricSelect.value=selected;
    }
    updateMetrics();
    if(metrics.has(primaryKey))metricSelect.value=primaryKey;
    options.append(actorLabel,metricLabel);host.append(options);
    const chartWrap=el('div',undefined,'replay-chart');
    const chart=svgEl('svg',{viewBox:'0 0 1000 285',role:'group'});
    chartWrap.append(chart);
    const chartText=el('small',undefined,'replay-note'),actionGuide=el('small',undefined,'replay-action-key');
    const actionDetails=el('section',undefined,'replay-action-details');
    actionDetails.setAttribute('aria-label','曲线标记对应的行动');
    let markedDay = context.day ?? null;
    const networkPanel=el('div'),statePanel=el('div',undefined,'replay-state');
    networkPanel.className='replay-world';
    const worldTitle=el('div',undefined,'replay-world-title');
    worldTitle.append(el('h4','校园互动'),actorLabel);
    networkPanel.append(worldTitle);
    const feed=el('section',undefined,'replay-feed');feed.setAttribute('aria-label','最新行动');
    const feedTitle=el('h4','最新行动'),feedList=el('div');feed.append(feedTitle,feedList);
    const networkStatus=el('small',undefined,'replay-note');networkStatus.setAttribute('role','status');networkPanel.append(networkStatus);
    const network=el('div',undefined,'replay-network');networkPanel.append(network);
    const legend=el('details',undefined,'replay-legend');
    legend.append(el('summary','图例'),el('p','连线表示所选日发生的互动。同一对角色合并显示。学生颜色反映模拟压力（蓝低、红高、灰色为未记录），紫色边框为心理委员，绿色方框为教师，橙色方框为辅导员。'));
    networkPanel.append(legend);
    const layout=el('div',undefined,'replay-layout'),timeline=el('div',undefined,'replay-transport');
    timeline.append(controls,time);
    layout.append(networkPanel,feed,timeline);host.append(layout);
    const detailsPanel=el('details',undefined,'replay-secondary');
    detailsPanel.open=Number.isInteger(context.day);
    detailsPanel.append(el('summary','指标趋势与主体状态'),options,chartWrap,chartText,actionGuide,actionDetails,statePanel);
    host.append(detailsPanel);
    if(context.name){
      const log=el('button','查看当天完整轨迹','replay-log');
      log.onclick=()=>CampusWorkspace.openTimeline(app.day,actorSelect.value);
      timeline.append(log);
    }

    function changeDay(day) {app.pause();app.follow=false;follow.checked=false;app.day=Math.max(0,Math.min(data.last_day,day));render();}
    function schedule() {
      app.timer=setTimeout(()=>{
        app.day++;render();
        if(app.day>=data.last_day)app.pause();else schedule();
      },Number(speed.value));
    }
    first.onclick=()=>changeDay(0);prev.onclick=()=>changeDay(app.day-1);next.onclick=()=>changeDay(app.day+1);
    slider.oninput=()=>changeDay(Number(slider.value));
    play.onclick=()=>{if(app.timer!==null){app.pause();return}app.follow=false;follow.checked=false;if(app.day===data.last_day)app.day=0;render();play.textContent='暂停';schedule();};
    speed.onchange=()=>{if(app.timer!==null){app.pause();play.textContent='暂停';schedule();}};
    actorSelect.onchange=render;metricSelect.onchange=render;
    follow.onchange=()=>{app.pause();app.follow=follow.checked;if(app.follow)app.day=data.last_day;render();};
    goLive.onclick=()=>{follow.checked=true;follow.onchange();};

    function updateLiveStatus(){
      const live=Boolean(data.live_status);liveBanner.hidden=followLabel.hidden=goLive.hidden=!live;goLive.disabled=app.follow;
      heading.textContent=(live?'校园实时演变':'校园演变回放')+(condition?' · '+(conditionNames[condition]||condition):'');
      if(live){
        const status={cancelled:'实验已终止，保留已提交日',cancelling:'正在终止实验',running:'运行中',finalizing:'模拟日已结束，正在整理结果',complete:'实验已完成',failed:'实验失败，保留已提交日的记录',interrupted:'实验已中断，保留已提交日',export_pending:'模拟日已结束，完整结果待导出',untracked:'旧任务进程状态待核对'}[data.live_status]||data.live_status;
        liveProgress.value=data.progress?.percent||0;liveText.textContent=status+(data.live_status==='running'?' · 正在执行第 '+(data.last_day+1)+' 天':'')+' · 最新提交 '+data.last_day+'/'+data.planned_days+' 天 · '+(app.day?'画面截至第 '+app.day+' 天日末':'画面为第 0 天初始化');
      }
    }

    function valueAt(frame) {
      const key=metricSelect.value;
      if(actorSelect.value && key==='discipline_teacher_trust')return frame.states[actorSelect.value]?.teacher_trust;
      if(actorSelect.value && key.startsWith('mean_'))return frame.states[actorSelect.value]?.[key.slice(5)];
      return frame.metrics[key];
    }
    function trendDifference(key, previous, next) {
      if (!finite(previous)||!finite(next)) return '未记录';
      const rate=key.endsWith('_rate'),delta=(next-previous)*(rate?100:1);
      const rounded=Number(delta.toFixed(rate?1:3));
      return (rounded>0?'+':'')+rounded.toFixed(rate?1:3)+(rate?' 个百分点':'');
    }
    function drawActionDetails(day, events, key, label) {
      actionDetails.replaceChildren();
      actionDetails.hidden=!events.length;
      if(!events.length)return;
      const prior=valueAt(data.frames[day-1]),current=valueAt(data.frames[day]);
      const title=el('h4','第 '+day+' 天 · '+events.length+' 条相关行动');
      const change=el('p',label+' '+format(key,prior)+' → '+format(key,current)+
        '（当日变化 '+trendDifference(key,prior,current)+'）'+
        (day<app.day?' · 次日 '+format(key,valueAt(data.frames[day+1]))+
          '（变化 '+trendDifference(key,current,valueAt(data.frames[day+1]))+'）':''));
      const grouped=new Map();
      for(const event of events){
        if(!grouped.has(event.action))grouped.set(event.action,[]);
        grouped.get(event.action).push(event);
      }
      const groups=el('div',undefined,'replay-action-groups');
      for(const [action,items] of grouped){
        const group=el('details'),list=el('ul');
        group.append(el('summary',trendRules[action][0]+' · '+items.length+' 条'),list);
        for(const event of items){
          const detail=event.detail||{};
          const when={...periods,day_start:'日初'}[detail.period];
          const ids=[...new Set([event.actor,...(event.subjects||[])])].filter(Boolean);
          const people=ids.map(showName).join('、');
          const eventRef=Number.isInteger(event.ordinal)?' #'+event.ordinal:'';
          const intervention=detail.strategy||detail.approach;
          list.append(el('li',[when,statusName(event.status,event.action),people,interventionLabels[intervention]||intervention]
            .filter(Boolean).join(' · ')+eventRef));
        }
        group.open=items.length===1;
        groups.append(group);
      }
      actionDetails.append(title,change,groups);
      if(context.name){
        const log=el('button','查看第 '+day+' 天完整轨迹','replay-log');
        log.onclick=()=>CampusWorkspace.openTimeline(day,actorSelect.value);
        actionDetails.append(log);
      }
    }
    function drawTrend(frame) {
      const focused=chart.contains(document.activeElement)?document.activeElement.dataset.day:null;
      chart.replaceChildren();
      const key=metricSelect.value,label=metrics.get(key)||'暂无指标',actor=data.actors.find(row=>row.id===actorSelect.value);
      const personal=actor&&(key.startsWith('mean_')||key==='discipline_teacher_trust');
      const scope=personal?actorName(actor):key.startsWith('transfer_')?'融入观察对象':key.startsWith('discipline_')?'纪律随访个案':'全体';
      chartText.textContent=scope+' · '+label+' · 当前值 '+format(key,valueAt(frame))+'。';
      chart.setAttribute('aria-label',chartText.textContent);
      const total=data.planned_days||data.last_day,left=75,right=955,top=35,bottom=225;
      const x=day=>left+day*(right-left)/Math.max(1,total),y=value=>bottom-value*(bottom-top);
      chart.style.minWidth=Math.max(620,total*30+100)+'px';
      const axis=(value,px,py,anchor)=>svgEl('text',{x:px,y:py,fill:'#526279','text-anchor':anchor},value);
      for(const value of [0,.25,.5,.75,1]){
        chart.append(svgEl('line',{x1:left,x2:right,y1:y(value),y2:y(value),stroke:'#e0e7ef'}),
          axis(key.endsWith('_rate')?String(100*value)+'%':String(value),left-14,y(value)+5,'end'));
      }
      for(let day=0;day<=total;day++){
        if(day%Math.max(1,Math.ceil(total/10))&&day!==total)continue;
        chart.append(axis(String(day),x(day),bottom+36,'middle'));
      }
      chart.append(axis('模拟日',right+10,bottom+55,'end'));
      const frames=data.frames.slice(0,app.day+1),points=[];
      const marks=new Map();
      let previous=null;
      for(const point of frames){
        const value=valueAt(point),px=x(point.day),py=y(value);
        if(finite(value)){
          points.push((previous===point.day-1?'L':'M')+px+' '+py);
          previous=point.day;
        }else previous=null;
        const events=personal&&actor.role!=='student'?[]:trendActions(point,key,personal?actor.id:'');
        if(events.length)marks.set(point.day,events);
      }
      chart.append(svgEl('line',{x1:x(app.day),x2:x(app.day),y1:top,y2:bottom,
        stroke:'#8fa4be','stroke-dasharray':'4 4'}),
        svgEl('path',{d:points.join(' '),stroke:'#1756a9','stroke-width':2.5,fill:'none'}));
      for(const point of frames){
        const value=valueAt(point);
        if(finite(value))chart.append(svgEl('circle',{cx:x(point.day),cy:y(value),r:point.day===app.day?5:3,fill:'#1756a9'}));
      }
      if(finite(valueAt(frame))){
        const py=y(valueAt(frame));
        chart.append(axis(format(key,valueAt(frame)),x(app.day),
          py<top+24?py+26:py-15,app.day===0?'start':app.day===total?'end':'middle'));
      }
      if(!marks.has(markedDay))markedDay=[...marks.keys()].at(-1)??null;
      for(const [day,events] of marks){
        const value=valueAt(frames[day]),px=x(day),py=finite(value)?y(value):bottom+15;
        const description='第 '+day+' 天 · '+actionSummary(events)+(finite(value)?'':' · 指标未记录');
        const marker=svgEl('g',{role:'button',tabindex:0,'data-day':day,'aria-label':description,
          'aria-pressed':markedDay===day,class:'replay-action-mark'});
        marker.append(svgEl('title',{},description),
          svgEl('circle',{cx:px,cy:py,r:16,fill:'transparent'}),
          svgEl('circle',{cx:px,cy:py,r:8,class:'replay-action-ring'}),
          svgEl('circle',{cx:px,cy:py,r:2.5,fill:'#a95018'}));
        const choose=()=>{
          markedDay=day;
          chart.querySelector('[aria-pressed=true]')?.setAttribute('aria-pressed','false');
          marker.setAttribute('aria-pressed','true');
          drawActionDetails(day,events,key,label);
        };
        marker.onclick=choose;
        marker.onkeydown=event=>{if(event.key==='Enter'||event.key===' '){event.preventDefault();choose();}};
        chart.append(marker);
      }
      actionGuide.textContent=marks.size
        ? '橙圈标出已记录的相关行动。点击查看日末变化。横轴下方的圆圈表示当日指标缺失。时间对齐仅用于观察相关性。'
        : '当前指标和主体在所选日期范围内没有可标注的行动记录。';
      drawActionDetails(markedDay,marks.get(markedDay)||[],key,label);
      if(focused!==null)chart.querySelector('[data-day="'+focused+'"]')?.focus({preventScroll:true});
    }
    function drawNetwork(frame) {
      const focusedActor=network.contains(document.activeElement)?document.activeElement.dataset.actor:null;
      const groups=new Map(),topActors=data.actors.filter(actor=>actor.role==='student_adviser'||actor.role==='teacher'&&!actor.class_id),positions=new Map();
      let unknown=0;
      for(const actor of data.actors.filter(row=>!topActors.includes(row))){const key=actor.class_id||'班级未记录 · 布局组 '+(1+Math.floor(unknown++/8));if(!groups.has(key))groups.set(key,[]);groups.get(key).push(actor);}
      const columns=Math.max(1,Math.min(4,groups.size)),width=Math.max(480,columns*240,Math.min(8,topActors.length)*118+20);
      const topHeight=Math.max(1,Math.ceil(topActors.length/8))*53+7;
      const groupHeight=Math.max(173,...[...groups.values()].map(members=>{
        const students=members.filter(actor=>actor.role==='student').length;
        return students>8?75+Math.ceil(students/4)*53:173;
      }));
      const height=Math.max(250,topHeight+Math.ceil(groups.size/columns)*(groupHeight+12)+7);
      const svg=svgEl('svg',{viewBox:'0 0 '+width+' '+height,role:'group','aria-label':'第 '+app.day+' 天角色互动图'});
      svg.style.width=svg.style.minWidth=width+'px';
      svg.style.marginInline='auto';
      topActors.forEach((actor,index)=>positions.set(actor.id,{x:65+(index%8)*118,y:28+53*Math.floor(index/8)}));
      [...groups].forEach(([name,members],index)=>{
        const x=10+(index%columns)*240,y=topHeight+(groupHeight+12)*Math.floor(index/columns);
        svg.append(svgEl('rect',{x,y,width:225,height:groupHeight,rx:8,fill:'#f7f9fc',stroke:'#dce5ef'}),svgEl('text',{x:x+112,y:y+20,'text-anchor':'middle','font-size':12,fill:'#526279'},name));
        const students=members.filter(actor=>actor.role==='student');
        students.forEach((actor,i)=>{
          if(students.length>8){positions.set(actor.id,{x:x+32+(i%4)*53,y:y+84+Math.floor(i/4)*53});return;}
          const angle=-Math.PI/2+2*Math.PI*i/Math.max(1,students.length);
          positions.set(actor.id,{x:x+112+74*Math.cos(angle),y:y+100+46*Math.sin(angle)});
        });
        members.filter(actor=>actor.role==='teacher').forEach(actor=>positions.set(actor.id,{x:x+112,y:y+(students.length>8?48:100)}));
      });
      function line(a,b,color,width,title) {const from=positions.get(a),to=positions.get(b);if(!from||!to||a===b)return;const edge=svgEl('line',{x1:from.x,y1:from.y,x2:to.x,y2:to.y,stroke:color,'stroke-width':width});edge.append(svgEl('title',{},title));svg.append(edge);}
      networkStatus.textContent=app.day===0?'第 0 天尚未发生交流。':frame.contacts.length?'第 '+app.day+' 天 · '+frame.contacts.length+' 条互动连线':'第 '+app.day+' 天没有交流记录。';
      const highlighted=new Set(frame.events.filter(event=>['request','accept_support'].includes(event.action)).flatMap(event=>event.subjects));
      for(const edge of frame.contacts){
        const selected=actorSelect.value;
        const relevant=selected?[edge.a,edge.b].includes(selected):!isSupport||
          edge.kinds.some(kind=>['accept_support','staff_follow_up','peer_support_offer'].includes(kind));
        line(edge.a,edge.b,relevant?'#1756a9':'#a8bbd0',relevant?Math.min(4,1.7+Math.log1p(edge.count)):1,edge.kinds.map(actionName).join('、')+'（'+edge.count+' 条接触记录）');
      }
      for(const actor of data.actors){const point=positions.get(actor.id);if(!point)continue;const stress=frame.states[actor.id]?.stress,selected=actorSelect.value===actor.id;
        const group=svgEl('g',{role:'button',tabindex:0,'data-actor':actor.id,'aria-pressed':selected,
          'aria-label':actorName(actor)+(actor.role==='student'?'，模拟压力 '+format('stress',stress):'')});
        const fill=actor.role==='teacher'?'#d5f1e3':actor.role==='student_adviser'?'#ffe2aa':finite(stress)?'hsl('+(220-210*stress)+',65%,70%)':'#d6dbe2';
        const attrs={fill,stroke:selected?'#111827':actor.committee?'#8750b2':highlighted.has(actor.id)&&isSupport?'#1756a9':'#8392a5','stroke-width':selected?3:actor.committee?2.5:1};
        group.append(actor.role==='student'?svgEl('circle',{cx:point.x,cy:point.y,r:14,...attrs}):svgEl('rect',{x:point.x-16,y:point.y-12,width:32,height:24,rx:4,...attrs}));
        group.append(svgEl('text',{x:point.x,y:point.y+(actor.role==='student'?29:4),'text-anchor':'middle','font-size':11,fill:'#172337'},actor.id+(actor.committee?' ★':'')),svgEl('title',{},actorName(actor)+'；压力 '+format('stress',stress)));
        const choose=()=>{actorSelect.value=actor.id;render();network.querySelector('[data-actor="'+actor.id+'"]').focus();};group.onclick=choose;group.onkeydown=event=>{if(event.key==='Enter'||event.key===' '){event.preventDefault();choose();}};svg.append(group);
      }
      network.replaceChildren(svg);
      if(focusedActor)network.querySelector('[data-actor="' + CSS.escape(focusedActor) + '"]')?.focus({preventScroll:true});
    }
    function drawState(frame) {
      const actor=data.actors.find(row=>row.id===actorSelect.value);statePanel.replaceChildren(el('h4',actor?actorName(actor)+' 的状态':'全体学生状态'));
      if(actor&&actor.role!=='student'){statePanel.append(el('p','该角色未设置心理状态变量。可查看其当日行动和互动对象。'));return;}
      const state=actor?frame.states[actor.id]:null;
      if(actor&&!state){statePanel.append(el('p','当前日期没有该学生的状态记录。'));return;}
      const table=el('table');let count=0;
      for(const [key,label] of Object.entries(labels)){const value=actor?state[key]:frame.metrics['mean_'+key];if(!metrics.has('mean_'+key)||!finite(value))continue;const row=el('tr');row.append(el('th',label+(actor?'':'均值')),el('td',format(key,value)));table.append(row);count++;}
      if(actor&&state){for(const [key,label] of [['supported','当前支持状态'],['missed_course_streak','连续缺课次数']])if(key in state){const row=el('tr');row.append(el('th',label),el('td',typeof state[key]==='boolean'?(state[key]?'是':'否'):String(state[key])));table.append(row);}}
      statePanel.append(count?table:el('p','当前日期没有可用的心理状态记录。'));
      statePanel.append(el('small',app.day===0?'第 0 天：初始化状态。':'第 '+app.day+' 天日末：当天所有行动完成后的状态。','replay-note'));
    }
    const periods={morning:'上午',afternoon:'下午',evening:'晚上'};
    const showName=id=>data.actors.some(actor=>actor.id===id)?actorName(data.actors.find(actor=>actor.id===id)):id;
    let displayedFeed;
    function drawFeed(frame) {
      const selected=actorSelect.value;
      feedTitle.textContent=selected?showName(selected)+'的行动':'最新行动';
      const records=frame.events.filter(event=>!['gm_observation','model_decision','scenario_trigger','intervention_exposure','staff_shift'].includes(event.action))
        .filter(event=>!selected||event.actor===selected||event.subjects.includes(selected));
      let recent=records.slice(-6).reverse();
      if(isSupport&&!selected){
        const support=records.filter(event=>['request','accept_support','staff_follow_up','peer_support_offer'].includes(event.action));
        if(support.length){
          const relevant=new Set(support.slice(-3));
          recent=records.slice().reverse().filter(event=>relevant.has(event)||recent.includes(event)).slice(0,9);
        }
      }
      if(displayedFeed?.frame===frame&&displayedFeed.selected===selected)return;
      displayedFeed={frame,selected};
      feedList.replaceChildren();
      if(!recent.length){feedList.append(el('p',app.day?'当天没有符合条件的行动记录。':'初始化时尚未发生行动。'));return;}
      for(const event of recent){
        const card=el('article',undefined,'replay-event');
        const when=(periods[event.detail.period]||'第 '+app.day+' 天')+' · '+statusName(event.status,event.action);
        const served=event.action==='accept_support'&&event.status==='completed'&&event.detail.staff_id;
        const title=served?showName(event.detail.staff_id)+'为'+showName(event.actor)+'完成支持服务':
          showName(event.actor)+' · '+actionName(event.action);
        const button=el('button',title,'replay-event-select');button.type='button';
        button.onclick=()=>{actorSelect.value=event.actor;render();actorSelect.focus({preventScroll:true});};
        button.disabled=!data.actors.some(actor=>actor.id===event.actor);
        card.append(el('small',when),button);feedList.append(card);
      }
    }
    function drawPrimary(frame){
      const value=frame.metrics[primaryKey],previous=data.frames[app.day-1]?.metrics[primaryKey];
      let current=format(primaryKey,value);
      if(isSupport&&Number.isInteger(population)&&population>0){
        const exact=frame.metrics.supported_count;
        const derived=Math.round(value*population);
        const count=Number.isInteger(exact)?exact:finite(value)&&Math.abs(derived/population-value)<1e-9?derived:null;
        if(count!==null&&count>=0&&count<=population)current=count+' / '+population+' 人 · '+current;
      }
      let trend='与前一日的差值未记录';
      if(finite(previous)&&finite(value)){
        const change=value-previous;
        trend=change===0?'与前一日持平':(change>0?'+':'')+(primaryKey.endsWith('_rate')?(100*change).toFixed(1)+' 个百分点':change.toFixed(3))+' 较前一日';
      }
      mainMetric.replaceChildren(el('strong',current),el('small',app.day===0?'第 0 天 · 初始化':trend));
    }
    function render() {
      const frame=data.frames[app.day];slider.max=String(data.last_day);slider.value=String(app.day);clock.textContent=app.day===0?'第 0 天 · 初始化':'第 '+app.day+' / '+(data.planned_days||data.last_day)+' 天 · 日末';slider.setAttribute('aria-valuetext',clock.textContent);
      prev.disabled=first.disabled=app.day===0;next.disabled=app.day===data.last_day;play.disabled=data.last_day===0;updateLiveStatus();
      drawPrimary(frame);drawNetwork(frame);drawFeed(frame);
      if(detailsPanel.open){drawTrend(frame);drawState(frame);}
    }
    app.update=nextData=>{
      if(data.run_id&&nextData.run_id!==data.run_id)throw Error('运行标识已改变，请重新选择实验');
      if(nextData.last_day<data.last_day)throw Error('忽略回退的实时快照');
      if(nextData.unchanged){if(nextData.last_day!==data.last_day)throw Error('实时快照缺少新增日期');data={...data,...nextData};if(['complete','failed','cancelled'].includes(data.live_status))app.pause();updateLiveStatus();return;}
      if(nextData.frames?.length!==nextData.last_day+1||nextData.frames.some((frame,index)=>frame.day!==index))throw Error('实时快照日期不完整');
      data=nextData;if(app.follow)app.day=data.last_day;else app.day=Math.min(app.day,data.last_day);
      if(['complete','failed','cancelled'].includes(data.live_status))app.pause();
      updateWarnings();
      if(app.follow){updateMetrics();render();}
      else{
        // Earlier authoritative frames are immutable. Keep open event details and focus in place.
        slider.max=String(data.last_day);
        next.disabled=app.day===data.last_day;
        play.disabled=data.last_day===0;
        updateLiveStatus();
      }
    };
    detailsPanel.addEventListener('toggle',()=>{if(detailsPanel.open){updateMetrics();render();}});
    app.suspend=()=>app.pause();
    updateWarnings();render();return app;
  }
  return {mount,stop,pause:()=>active?.suspend(),currentDay:()=>active?.day,trendActions,actionSummary};
})();
