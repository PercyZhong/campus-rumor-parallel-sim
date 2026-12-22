"""Versioned descriptions of the intervention rules used by an experiment."""

import json
from dataclasses import asdict
from pathlib import Path

from .domain import MECHANISM_SCENARIOS, Config, mechanism_parameters, policy_components
from .llm_roles import digest, write_json
from .support_reminder import AXIS as REMINDER_AXIS
from .svo_study import AXIS as SVO_AXIS
from .svo_study import SCENARIO as SVO_SCENARIO
from .transfer_longitudinal import AXIS as LONGITUDINAL_AXIS
from .transfer_longitudinal import PRESSURE_INCREMENT

VERSION = "intervention-protocol-v1"
SCENARIOS = {
    "support_access": "校园支持与求助", "social_competition": "社交互动与竞争",
    "school_bullying": "校园欺凌与教师干预", "family_economic_pressure": "家庭经济压力下的社交决策",
    "romantic_rejection": "恋爱兴趣与被拒绝", "school_refusal": "拒学的形成过程",
    "peer_pressure": "同伴压力与从众", "rumor_spread": "流言传播",
    "transfer_integration": "新生／转专业学生融入",
    "intergroup_bias": "群体偏见与歧视", "discipline": "校园纪律与违纪处理",
    "academic_integrity": "作弊困境", SVO_SCENARIO: "学习小组与社会价值取向",
}
POLICIES = {"baseline": "基线", "outreach": "全体外展", "easier_access": "降低求助门槛",
            "targeted_outreach": "定向外展"}
STRATEGIES = {"none": "仅观察", "private_check_in": "私下关怀", "classroom_norms": "班级反欺凌规范",
              "safety_plan": "保护计划", "teacher_check_in": "教师私下关怀",
              "teacher_peer_plan": "教师关怀与同伴联结邀请", "anti_malicious": "合作规范与透明选举",
              "orientation": "常规迎新", "peer_mentor": "同伴导师配对", "cross_class_project": "跨班小组任务",
              "same_group_contact": "常规同组交流", "cross_group_contact": "平等跨组交流",
              "cross_group_cooperation": "跨组共同任务",
              "record_only": "仅记录", "restorative_plan": "修复性会谈与约定", "written_warning": "私下书面警告",
              "rules_only": "常规规则说明", "integrity_education": "诚信教育",
              "education_practice": "诚信教育＋合规微练习"}


def parameter(key, label, value, meaning):
    return {"key": key, "label": label, "value": value, "meaning": meaning}


def _window(start, duration):
    return f"第 {start} 天至观察结束" if duration is None else f"第 {start} 至 {start + duration - 1} 天"


def _support(config):
    components = policy_components(config)
    delivery, access, service, follow = (components[key] for key in (
        "information_delivery", "access", "service", "follow_up"))
    groups = {"all": "全体学生", "lower": "初始低联结组", "higher": "初始较高联结组"}
    information = (f"第 {delivery['day']} 天向{groups[delivery['target_group']]}投递支持服务信息，"
                   f"有效窗口为{_window(delivery['day'], delivery['duration_days'])}"
                   if delivery["enabled"] else "按基线信息触达规则运行")
    if delivery["enabled"] and delivery["day"] > config.end:
        information += "；投递日在本次观察结束之后"
    access_text = (f"{groups[access['target_group']]}在{_window(access['start_day'], access['duration_days'])}"
                   f"适用门槛系数 {access['barrier_multiplier']}，窗口内有效门槛为 "
                   f"{round(config.access_barrier * access['barrier_multiplier'], 6)}")
    return {"id": "common_support", "label": f"通用支持政策 · {POLICIES[config.condition]}",
        "kind": "governance", "target": "校园支持服务的潜在求助学生与等待学生",
        "trigger": information,
        "execution": access_text + "。学生自主选择提交请求与接受支持，服务按实际行动结算。",
        "constraints": [f"服务开放日满足模拟日可被 {service['open_every']} 整除。",
            f"每日政策名额 {service['capacity']}，实际名额取政策名额与当日辅导员排班之较小值；每名辅导员每天 3 个名额，跟进共用名额。",
            "待服务学生按请求日及队列序号排序；接受支持受队首、开放日及剩余名额约束。",
            "三时段安排在下午提供服务，当天已经尝试请求或接受支持后等待下一次机会。",
            (f"支持后第 {follow['days_after_support']} 天起检查跟进条件。" if follow["enabled"]
             else "本次跟进组件处于关闭状态。")],
        "outcomes": ["全体学生求助率", "全体学生获得支持率", "求助者获得支持率", "等待天数与期末队列"],
        "parameters": [
            parameter("access_barrier", "基线求助门槛", config.access_barrier, "用于生成求助机会的模型参数，范围 0–1。"),
            parameter("barrier_multiplier", "门槛系数", access["barrier_multiplier"], "在符合对象和时间窗口的情况下乘以基线门槛。"),
            parameter("information_delivery", "信息投递", information, "定向分组由初始联结值确定，运行期间保持分组身份。"),
            parameter("capacity", "每日政策名额", service["capacity"], "与排班名额共同限制实际服务，跟进占用同一资源。"),
            parameter("open_every", "开放间隔", service["open_every"], "按模拟日取模确定开放，间隔为 1 时每天开放。")],
    }


def _scene(config):
    scene = config.scenario
    llm = config.specialized_driver == "llm"
    section = {"id": scene, "label": SCENARIOS[scene] + "专项条件", "kind": "context",
               "parameters": [], "constraints": [], "outcomes": []}
    if scene == "support_access":
        section.update(target="全体学生、教师、辅导员与心理委员",
            trigger="普通行动按每天一次或上午、下午、晚上三个时段执行。",
            execution="支持机会、实际请求、队列、接受与完成通过行动记录形成过程证据。",
            constraints=["教师学业关怀、心理委员邀请与辅导员支持各有执行条件。",
                         "接受与完成在当前服务行动内同时结算。"],
            outcomes=["求助与服务过程", "压力、心情和持续低联结"])
    elif scene == SVO_SCENARIO:
        section.update(target="同一个学习小组中的学生",
            trigger="每天进行一次同步的小组学习选择。",
            execution="所有组共用笔记分配、互换成功和单个公开署名的结算规则。",
            constraints=["日常校园行动沿用规则，小组行动由指定 LLM 决策方式生成。",
                         "动态组与消融组共用规划提示、候选数量和输出上限。"],
            outcomes=["小组行为、分配结果、动态组取向轨迹、独立行为评分与 Slider 测量"])
        section["parameters"] = [parameter(SVO_AXIS, "小组决策方式", config.svo_mode,
            "direct 为固定倾向直接决策，dynamic 为动态取向规划，ablated 为移除取向输入的同一规划器。")]
        if config.svo_setting is not None:
            descriptions = {
                "class_collaboration": ("班级共同项目", "按已提交的捐助和互惠协作结算资源池、项目达成和个人署名。"),
                "leadership_election": ("班干部选举", "结算公开演讲、双向联盟和有效选票，末轮确定当选者。"),
            }
            title, execution = descriptions[config.svo_setting]
            section.update(target="同一个班级中的学生", trigger=f"每天同步进行一轮{title}选择。",
                           execution=execution)
    elif scene == "social_competition":
        intervention = config.competition_intervention == "anti_malicious"
        execution = "按基线条件生成合作、竞争和恶性竞争选择，以及选举日投票。"
        if intervention:
            execution = ("合作规范与透明选举作为角色观察，学生自主选择行为与选票。" if llm else
                         "合作规范调整规则中的合作和恶性竞争概率，透明选举调整规则投票偏置。")
        section.update(kind="governance", target="各班学生及模拟选举参与者",
            trigger=f"每天一次合作或竞争选择，第 {min(5, config.end)} 天进行班级选举。",
            execution=execution,
            constraints=["每班候选人为按学号排序的前两名学生，单人班按实际候选人数运行。",
                         "状态影响按实际选择应用预设公式。"],
            outcomes=["合作率、竞争率与恶性竞争率", "投票与选举轨迹", "压力、心情、归属感和自我效能"])
        section["parameters"] = [parameter("competition_intervention", "竞争干预", STRATEGIES[config.competition_intervention],
            "none 使用无专项干预条件；anti_malicious 提供合作规范与透明选举条件。")]
    elif scene == "school_bullying":
        strategy = config.bullying_teacher_strategy
        section.update(kind="governance", target="当天本班发生欺凌事件的学生及对应教师",
            trigger="每个至少两人的班级指定一名合成受影响学生，程序按日生成事件，教师获得本班当天事件。",
            execution=("仅观察策略记录事件；其他策略由教师 LLM 在执行配置策略与暂缓之间选择。"
                       if llm else "教师按配置策略响应当天已记录的本班事件。"),
            constraints=["教师专项每天每班最多一次，作用于本班实际事件。",
                         "私下关怀按规则即时更新状态；班级规范和保护计划同时设置截至响应日后第 3 天的保护窗口。",
                         "各策略的心理增量及保护系数由程序参数定义。"],
            outcomes=["欺凌事件次数与教师实际干预次数", "受影响学生的自尊、安全感和归属感变化"])
        section["parameters"] = [parameter("bullying_teacher_strategy", "教师专项策略", STRATEGIES[strategy],
            "仅观察、私下关怀、班级反欺凌规范或保护计划限定教师可执行的策略。")]
    elif scene == "school_refusal":
        section.update(kind="governance", target="本班昨日缺课学生，以及实际收到联结邀请的学生",
            trigger="每班从昨日缺课者中优先选择连续缺课最多者，同数时按学号排序。",
            execution=("教师决定执行配置关怀或暂缓；实际邀请的接收者自主回应；有课学生再决定是否回避。"
                       if llm else "规则执行配置关怀，并按规则生成同伴邀请回应和有课日的回避选择。"),
            constraints=["教师每天每班最多关怀一名学生；仅观察或无既往缺课时跳过专项关怀。",
                         "同伴邀请只在组合策略实际执行后产生，学生回应按专项驱动运行。",
                         "常规学业关怀仍依自身条件执行，缺课与主动回避分别统计。"],
            outcomes=["主动回避率与实际缺课率", "教师关怀及邀请接受", "焦虑、低心情和压力相关状态"])
        section["parameters"] = [parameter("school_refusal_strategy", "拒学专项策略", STRATEGIES[config.school_refusal_strategy],
            "none 表示无场景专项关怀；teacher_peer_plan 在教师关怀后增加联结邀请。")]
    elif scene == "family_economic_pressure":
        section.update(kind="exposure", target="全体合成学生，暴露受个人经济脆弱性调节",
            trigger="每天施加一次配置的家庭经济压力暴露。",
            execution="暴露后由当前专项驱动选择主动联结、社交退缩或地位竞争。",
            constraints=["专项每天每人最多一次；强度为零时仍保留社交选择机会。",
                         "当前专项参数控制家庭压力暴露，校园支持政策另行配置。"],
            outcomes=["主动联结、社交退缩和地位竞争", "自尊、社会比较、归属感和压力变化"])
        section["parameters"] = [parameter("family_pressure_level", "家庭压力暴露强度", config.family_pressure_level,
            "范围 0–1，与个体经济脆弱性共同决定暴露，代表情境强弱。")]
    elif scene == "romantic_rejection":
        section.update(kind="exposure", target="在预定日期表达兴趣的学生及对应接收者",
            trigger="符合条件的学生在预定模拟日表达一次兴趣，实际被拒绝后才进入应对阶段。",
            execution=("接收方 LLM 选择接受或拒绝，实际被拒绝的发起方再选择寻求支持、反思或退缩。"
                       if llm else "规则按拒绝概率生成回应，再按实际结果生成应对选择。"),
            constraints=["全程每位学生最多一次接收回应和一次被拒绝后应对。",
                         "寻求支持是意向，获得支持由校园支持服务的实际行动决定。"],
            outcomes=["实际回应与应对选择", "自尊、积极情绪和消极情绪变化"])
        section["parameters"] = [parameter("romantic_rejection_probability", "规则回应拒绝概率",
            "接收方 LLM 自主回应" if llm else config.romantic_rejection_probability,
            "该概率用于规则专项；LLM 专项由接收方自主选择，并要求保留概率字段默认值。")]
    elif scene == "peer_pressure":
        section.update(kind="exposure", target="每天收到同班规范信号的学生",
            trigger="每天按配置强度生成一次同伴压力信号。",
            execution="实际暴露后，由专项驱动选择从众跳过自愿学习、抵抗或退出。",
            constraints=["强度为零或单人班缺少同伴时记录无压力情境，专项 LLM 跳过请求。",
                         "自愿学习选择与正式课程缺课分别记录。"],
            outcomes=["暴露后的从众、抵抗和退出比例", "负面评价担忧、自尊、压力和心情变化"])
        section["parameters"] = [parameter("peer_pressure_level", "同伴压力暴露强度", config.peer_pressure_level,
            "范围 0–1，调整同伴规范信号强弱，代表场景暴露。")]
    elif scene == "academic_integrity":
        section.update(kind="governance", target="全体学生和各自班级的教师",
            trigger="第 1 天测基线，第 3 天安排 15 分钟学习活动，第 5、9、13 天再次进行模拟独立评估。",
            execution=("常规方案说明规则并安排中性活动；诚信教育增加规则辨析与合规求助说明；"
                       "微练习方案将等时的中性活动替换为合规练习与反馈。学生可不完成活动。"),
            constraints=["各方案固定人口、评估日、任务难度、同伴规范信号和可选行为。",
                         "四种选择为独立完成、合规求助后提交、违规求助后提交、退出评估。",
                         "专项选择按行为评分规则执行。程序记录压力、准备度、同伴规范信号及规则清晰度等前置输入。"],
            outcomes=["主指标为干预后作弊次数除以全部已观察的评估机会，退出计入分母。",
                      "辅以提交率、已提交中的作弊率、合规求助率、基线到干预后的变化和活动完成情况。"])
        section["parameters"] = [parameter("academic_integrity_strategy", "诚信干预方案",
            STRATEGIES[config.academic_integrity_strategy],
            "同种子比较常规规则说明、诚信教育，以及诚信教育加合规微练习。")]
    elif scene == "discipline":
        section.update(kind="governance", target="每班按种子选定一个初始个案，教师为本班教师",
            trigger="第 1 天在情境练习中安排一次轻微插话。此后仅在学生实际出勤后观察是否再次插话。",
            execution=("仅记录作为参考。修复性处理邀请学生私下会谈并约定轮流发言，学生可拒绝；"
                       "已接受的约定在下一次实际出勤时复查。惩罚性处理由本班教师私下发出书面警告。"),
            constraints=["同种子各方案固定初始个案、初始信任和首次事件。",
                         "书面警告的威慑窗口为后续三次实际出勤；警告期间照常计算课程出勤机会。",
                         "后续行为由规则生成；教师信任、威慑、履约形成习惯为可审计的模型假设。"],
            outcomes=["随访再违纪率为再次违纪人数除以有实际出勤观察的个案数；分母为零时显示未观察。",
                      "辅助指标为每次出勤中的违纪率、随访出勤率、教师信任变化、修复计划完成和警告次数。"])
        section["parameters"] = [parameter("discipline_strategy", "纪律处理方案", STRATEGIES[config.discipline_strategy],
            "同一首次事件的后续处理方式；再次观察到插话时应用同一方案。")]
    elif scene == "intergroup_bias":
        strategy = config.intergroup_bias_strategy
        section.update(kind="governance", target="按种子随机分配到 A、B 两个虚构活动组的全体学生",
            trigger="第 2、4、6、8 天安排同等数量的双人活动机会；每天在活动结束后做配对测量。",
            execution=("常规同组交流安排同组搭档；平等跨组交流安排跨组搭档；跨组共同任务追加共享目标，"
                       "双方可拒绝邀请，任务需两人分别贡献才能完成。"),
            constraints=["各策略固定人口、分组、受邀学生与测量对象。测量排除两类活动的预定搭档。",
                         "完成活动后累计同组或跨组经验；双方完成共同任务计入额外的 0.5 次经验。",
                         "活动和配对测量使用场景规则，测量过程独立于关系记账与心理状态更新。"],
            outcomes=["主指标为末日相对首日的组间接纳差变化，接纳差为同组接纳率减去跨组接纳率。",
                      "辅以跨组接纳率、选择性排斥率、跨组稳定联结覆盖率、两组归属感与实际活动完成率。"])
        section["parameters"] = [parameter("intergroup_bias_strategy", "群际干预方案", STRATEGIES[strategy],
            "同组活动为参考；两种跨组方案分别检验接触本身及加入共同目标的差异。")]
    elif scene == "transfer_integration":
        strategy = config.transfer_integration_strategy
        section.update(kind="governance", target="每个至少两人的班级中，按种子选出一名非心理委员学生",
            trigger="所有组第 1 天参加常规迎新，两种配对策略在第 1、3、5 天向固定搭档发出邀请。",
            execution="同伴导师为同班学生，跨班任务为双人小组。双方接受后完成交流。",
            constraints=["短于 14 天的运行保留逐日轨迹，第 14 天指标为未观察。",
                         "同一对学生同日接触只计一次；稳定联结使用校园关系网络的形成和疏远标准。",
                         "融入邀请的回应使用固定规则，日常行动保留当前驱动。"],
            outcomes=["第 14 天累计稳定联结率", "首次稳定联结时间、末日活跃联结、归属感与课程参与"])
        section["parameters"] = [parameter("transfer_integration_strategy", "融入方案", STRATEGIES[strategy],
            "同种子各组使用相同的目标学生、班级与初始关系网络。")]
    else:
        section.update(kind="exposure", target="同班同伴网络中的流言接触者与指定受影响学生",
            trigger="强度大于零时首日在每个至少两人的班级播种流言，后续沿前一日转发者的班内连接传播。",
            execution="接触者由专项驱动选择转发、澄清或忽略，程序按实际传播与回应更新状态。",
            constraints=["未接触流言时跳过专项 LLM；传播依赖班内已有连接及前一日转发。",
                         "强度参与关系强度减损，心理变化由实际接触范围及回应决定。"],
            outcomes=["独立触达率、传播边与回应比例", "目标学生的信任、孤独感、自尊与压力变化"])
        section["parameters"] = [parameter("rumor_spread_level", "流言场景强度", config.rumor_spread_level,
            "范围 0–1，控制初始播种，并参与规则转发选择及相关模型效果。")]
    return section


def describe_protocol(raw, *, source="preview"):
    config = Config.parse(raw)
    configuration = asdict(config)
    if not config.transfer_longitudinal:
        configuration.pop(LONGITUDINAL_AXIS)
    if config.support_reminder is None:
        configuration.pop(REMINDER_AXIS)
        configuration.pop("support_reminder_limit")
    if config.svo_mode is None:
        configuration.pop(SVO_AXIS)
    if config.svo_setting is None:
        configuration.pop("svo_setting")
    if not config.bullying_value_study:
        configuration.pop("bullying_value_study")
    if config.scenario != "intergroup_bias":
        configuration.pop("intergroup_bias_strategy")
    if config.scenario != "discipline":
        configuration.pop("discipline_strategy")
    if config.scenario != "academic_integrity":
        configuration.pop("academic_integrity_strategy")
    if not configuration["mechanism_parameters"]:
        configuration.pop("mechanism_parameters")
    if configuration["class_size"] == 5:
        configuration.pop("class_size")
    if not configuration["network_config"]:
        configuration.pop("network_config")
    configuration["policy_components"] = policy_components(config)
    sections = [_support(config), _scene(config)]
    if config.bullying_value_study:
        sections.append({"label": "欺凌前后自尊一致性复现", "kind": "context",
            "target": "实际接触到场景事件的模拟学生",
            "trigger": "首日前冻结初始背景，末日结算后冻结角色观察。",
            "execution": "按记录的事件类型更新内部自我价值感与受尊重感，冻结问卷独立施测。",
            "constraints": ["只使用观察条件，内部心理数值独立留存。",
                         "问卷读取角色人设和可见经历，各题及总分按现有 RSES 规则核验。"],
            "outcomes": ["自我价值感与受尊重感的平均变化", "RSES 前后配对差"],
            "parameters": []})
    if config.transfer_longitudinal:
        sections.append({"label": "迎新、跨班合作与课程压力", "kind": "governance",
            "target": "同一批学生及其持续更新的班级关系与记忆",
            "trigger": "第 1–14 天比较迎新方案，第 15–21 天共用跨班任务，第 22 天起共用课程压力条件。",
            "execution": "常规迎新与同伴导师两组均在第 15、17、19 天发出跨班配对邀请。课程压力期在原日负担上加 0.08。",
            "constraints": ["各期沿用前一日的学生身份、联系和记忆。已实际触达者的分组仅用于描述轨迹。"],
            "outcomes": ["跨班交流、已形成跨班关系的留存、新生及其他学生的压力和归属感"],
            "parameters": [parameter("academic_pressure_increment", "课程负担增量", PRESSURE_INCREMENT,
                                     "从第 22 天起应用于两组，采用模拟内部单位。")]})
    if config.support_reminder is not None:
        sections.append({"label": "等候队列提醒", "kind": "intervention", "target": "第 4 天末仍在等候的学生",
            "trigger": "第 5 天开始时发送一次私下提醒",
            "execution": {"none": "延续原安排", "random_waiting": "在期初等候队列中随机选择",
                          "prioritize_long_wait": "优先选择已等待至少两天者，剩余名额在其他等候者中随机补足"}[
                              config.support_reminder],
            "constraints": ["两种提醒共用相同名额。服务容量和排队顺序保持一致。"],
            "outcomes": ["实际提醒", "获得支持", "长短等待组的观察期内等待天数", "期末仍等待人数"],
            "parameters": [parameter("support_reminder_limit", "提醒名额", config.support_reminder_limit,
                                     "队列人数少于名额时，最多联系当时仍在等候的人。")]})
    if config.mechanism_parameters:
        descriptions = {
            "support_stress_relief": ("接受支持后的压力减量", "仅调整接受支持行动当下的压力减量。"),
            "rest_stress_relief": ("休息后的压力减量", "在休息行动完成时从压力状态中扣减。"),
            "peer_connection_gain": ("发起方同伴联结增益系数", "乘以接触次数的平方根倒数及剩余联结空间。"),
            "discipline_restorative_trust_gain": ("接受修复约定后的师生信任增益系数",
                "直接增量为系数 ×（1 − 当前信任）。接受约定后生效。"),
            "discipline_warning_trust_loss": ("书面警告后的师生信任损失系数",
                "直接减量为系数 × 当前信任。书面警告送达时生效。"),
            "integrity_education_effect_scale": ("诚信课程直接效果倍数",
                "倍乘完成诚信课程后的规则清晰度和合规求助熟悉度增量。微练习保留独立效果。"),
        }
        current = mechanism_parameters(config)
        has_scene_parameters = any(key in MECHANISM_SCENARIOS for key in current)
        sections.append({"label": "机制效果参数", "kind": "context", "target": "满足相应行动或干预条件的学生",
            "trigger": "完成对应行动，或实际接受约定、收到警告、完成课程时。" if has_scene_parameters
                       else "接受支持、休息或同伴交流行动完成时",
            "execution": "按记录参数更新内部状态，并将数值限制在原状态范围内。",
            "constraints": ["其他状态更新继续按各自规则执行。"],
            "outcomes": ["受参数影响的模型状态及后续行为轨迹"],
            "parameters": [parameter(key, descriptions[key][0], value, descriptions[key][1])
                           for key, value in current.items()]})
    return {"version": VERSION, "status": "available", "source": source,
        "scenario": {"id": config.scenario, "label": SCENARIOS[config.scenario]},
        "condition": {"id": config.condition, "label": POLICIES[config.condition]},
        "configuration": configuration, "configuration_sha256": digest(configuration),
        "sections": sections,
        "comparison": {
            "fixed": ["同一批次的人数、观察天数与时段", "相同种子列表和行动模型配置",
                      "普通政策对照的 GM 模式、模型、预算与事实生成协议", "除对照轴外的政策和场景参数"],
            "varied": ["通用政策条件，或当前场景支持的单一专项策略或暴露强度"]},
        "notes": ["预览根据当前配置解析，实验结果页展示保存的协议及其参数。",
                  "场景暴露强度与治理干预分别注明，指标沿用现有结果导出字段。",
                  "高级 GM 开关验证使用单独的对照轴及允许变化字段校验。",
                  "心理变化沿用程序定义的模型状态更新，校园启示以待验证的模拟假设表述。"]}


def _validate_saved(document, expected):
    if not isinstance(document, dict):
        raise TypeError("protocol must be an object")
    if document.get("sha256") != digest({k: v for k, v in document.items() if k != "sha256"}):
        raise ValueError("protocol hash mismatch")
    if document.get("version") != VERSION or document.get("configuration_sha256") != digest(
            document.get("configuration")):
        raise ValueError("protocol configuration integrity mismatch")
    if document.get("configuration_sha256") != expected["configuration_sha256"]:
        raise ValueError("protocol configuration mismatch")
    return document


def save_protocol(run, raw):
    document = describe_protocol(raw, source="frozen_export")
    path = Path(run) / "intervention-protocol.json"
    if path.is_file():
        return _validate_saved(json.loads(path.read_text(encoding="utf-8")), document)
    document["sha256"] = digest(document)
    write_json(path, document)
    return document


def read_protocol(run):
    try:
        run = Path(run)
        captured = json.loads((run / "runner.json").read_text(encoding="utf-8"))
        raw = captured["contract"]["configuration"]["plugins"]["campus"]
        expected = describe_protocol(raw, source="recorded_config")
        path = run / "intervention-protocol.json"
        if not path.is_file():
            expected["notes"][0] = "根据该实验记录的配置，使用当前版本生成参数说明。"
            return expected
        return _validate_saved(json.loads(path.read_text(encoding="utf-8")), expected)
    except (OSError, ValueError, KeyError, TypeError):
        return {"version": VERSION, "status": "unavailable",
                "notes": ["该实验的配置记录或协议校验材料不足，无法展示已核验协议。"]}
