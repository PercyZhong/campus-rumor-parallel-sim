"""Closed GM vocabulary: model selections, program facts and program-rendered text."""

import copy

GROUNDING_VERSION = "gm-fact-selection-v1"
OPPORTUNITIES = {
    "campus_notice": [
        ("daily_plan", "自主安排提示", "你可以结合已有安排考虑今天的学习和休息，也可以保持原计划。"),
        ("optional_contact", "自愿交流提示", "你可以考虑是否向同伴发起交流；对方可以接受或拒绝，尚未发生互动。"),
    ],
    "support_information": [
        ("consider_support", "求助信息提示", "你可以考虑是否了解非临床校园支持；求助、接受支持及服务结果仍须按规则执行。"),
        ("consider_peer", "同伴交流提示", "你可以考虑是否与同伴讨论今天的安排；这不是已经发生的支持或同意。"),
    ],
    "collaboration_opportunity": [
        ("study_invitation", "合作机会提示", "你可以考虑邀请同伴一起学习；共同活动及对方回应均尚未发生。"),
        ("fair_choice", "竞争选择提示", "你可以思考合作与公平竞争的选择；不代表选举、获胜或干预已经发生。"),
    ],
    "respect_and_safety_notice": [
        ("respect_boundaries", "尊重边界提示", "你可以思考如何尊重同伴的边界；这不表示有人已经受到欺凌或采取干预。"),
        ("consider_help", "支持选择提示", "如希望交流，你可以考虑向已有校园角色求助；尚未发出请求，也不保证响应或效果。"),
    ],
    "low_cost_activity_notice": [
        ("cost_preference", "活动偏好提示", "你可以思考是否愿意交流不额外花费的活动偏好；不表示已有活动、资源或资助可用。"),
        ("decline_spending", "自主选择提示", "你可以思考如何表达自己的消费边界，也可以不讨论；不推断任何人的家庭经济情况。"),
    ],
    "interpersonal_boundaries_notice": [
        ("express_boundaries", "交往边界提示", "你可以思考如何表达交往意愿与边界；这不表示任何人已经表白、接受或拒绝。"),
        ("choose_space", "自主安排提示", "你可以考虑独处或交流的个人偏好，也可以维持原计划；不推断任何人的心情。"),
    ],
    "attendance_support_opportunity": [
        ("review_attendance", "课程安排提示", "你可以结合既有课表考虑出勤安排；提示不等于出勤、缺课或教师干预已经发生。"),
        ("ask_course_help", "学习交流提示", "你可以考虑是否向已有教师或同伴交流学习安排；对方尚未收到请求或提供帮助。"),
    ],
    "independent_choice_notice": [
        ("independent_choice", "独立选择提示", "你可以思考面对同伴提议时自己的偏好，并保留接受或拒绝的空间；尚未发生施压。"),
        ("consider_boundary", "表达边界提示", "你可以考虑如何表达不同意见；不表示已经冒险、从众或影响了同伴。"),
    ],
    "information_verification_notice": [
        ("verify_before_share", "信息核验提示", "如果遇到未经核实的信息，你可以先核验再考虑是否转发；本提示没有提供或确认任何流言。"),
        ("respect_privacy", "隐私边界提示", "你可以思考交流信息时如何尊重隐私；这不表示有人已经传播、澄清或受到伤害。"),
    ],
    "integration_opportunity": [
        ("consider_introduction", "自愿认识同伴提示", "你可以考虑向不熟悉的同伴介绍自己，也可以保持原计划。"),
        ("consider_group_activity", "自愿小组交流提示", "你可以想一想自己愿意参加怎样的小组交流，活动安排和回应以实际记录为准。"),
    ],
    "intergroup_contact_opportunity": [
        ("listen_across_groups", "跨组交流提示", "你可以考虑了解其他小组同学的想法，也可以保持原计划。"),
        ("consider_equal_roles", "平等参与提示", "你可以思考怎样让不同小组的同学都能表达意见。"),
    ],
    "classroom_conduct_opportunity": [
        ("consider_turn_taking", "课堂发言提示", "你可以考虑如何在课堂讨论中轮流发言。"),
        ("consider_private_check_in", "课后交流提示", "如需要了解课堂规范，你可以考虑课后私下向教师询问。"),
    ],
    "academic_integrity_opportunity": [
        ("review_assessment_rules", "独立评估提示", "你可以考虑先确认课程说明与独立完成的要求。"),
        ("consider_allowed_support", "合规求助提示", "遇到困难时，你可以考虑按课程规则确认允许的帮助。"),
    ],
    "reflection_opportunity": [
        ("review_plan", "私密自主安排提示", "你可以自愿回顾今天的安排，也可以不作回应；无需向任何人汇报，不推断你的心理状态。"),
        ("rest_preference", "私密休息偏好提示", "你可以思考今天是否需要调整休息安排，也可以保持原计划；这不表示你已经疲惫或采取行动。"),
    ],
}


def add_catalogs(request):
    """Build per-frame scopes from program-owned values, never model prose."""
    request["grounding_version"] = GROUNDING_VERSION
    for frame in request["frames"]:
        facts = []
        # Service fields describe configured rules, not remaining places or completed support.
        for key, label in (("service_open", "当天支持服务按配置开放"), ("service_capacity", "当天支持服务配置名额")):
            value = request["fixed_facts"][key]
            display = ("是" if value else "否") if type(value) is bool else str(value)
            facts.append({"id": key, "source": f"/fixed_facts/{key}", "value": value,
                          "text": f"{label}：{display}。"})
        for index, item in enumerate(request["fixed_facts"]["class_courses"]):
            scope = frame["audience"]
            if scope["scope"] == "campus" or (scope["scope"] == "private" and item["actor"] != scope["actor_id"]):
                continue
            course = item["course"]
            text = (f"{item['actor']}今日课表：{course['course_id']}，地点{course['venue']}，"
                    f"上午，按配置{'开放' if course['open'] else '不开放'}；是否出勤须另看行动记录。")
            facts.append({"id": f"course:{item['actor']}", "source": f"/fixed_facts/class_courses/{index}",
                          "value": copy.deepcopy(item), "text": text})
        frame["fact_catalog"] = facts
        frame["opportunities"] = [{"id": code, "title": title, "text": text}
                                  for code, title, text in OPPORTUNITIES[frame["event_type"]]]
    return request


def render_selection(frame, item):
    """Resolve exact IDs only. No model-authored string reaches title or text."""
    facts = {fact["id"]: fact for fact in frame["fact_catalog"]}
    selected = item["fact_ids"]
    if (not isinstance(selected, list) or len(selected) > 3
            or any(not isinstance(key, str) or key not in facts for key in selected)
            or len(set(selected)) != len(selected)):
        raise ValueError("unknown, duplicate or out-of-scope GM fact")
    choices = {option["id"]: option for option in frame["opportunities"]}
    if not isinstance(item["opportunity_id"], str) or item["opportunity_id"] not in choices:
        raise ValueError("unknown or out-of-scope GM opportunity")
    option = choices[item["opportunity_id"]]
    used = [copy.deepcopy(facts[key]) for key in selected]
    text = ("【程序事实】" + "".join(fact["text"] for fact in used) + "\n") if used else ""
    text += "【自愿机会，尚未执行】" + option["text"]
    return {**copy.deepcopy(item), "title": option["title"], "text": text,
            "grounding_version": GROUNDING_VERSION, "grounded_facts": used,
            "text_origin": "program_rendered_selection"}
