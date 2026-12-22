"""Matched scenario reconstructions for the 17-setting realism benchmark."""

from .edumirror_individual import ACTIONS, INCIDENTS, PLACES


def _scenario(key, group, actor, context, options):
    return {"key": key, "group": group, "actor": actor, "context": context, "actions": options}


REPRESENTATIVE = (
    _scenario("classroom_management", "representative", "middle-school teacher",
              "During a routine exercise, small groups start talking over quieter classmates.",
              {"invite_turns": "The class tries a one-person-at-a-time discussion.",
               "model_example": "The teacher works one problem aloud, then restarts practice.",
               "separate_work": "Students move to individual work for the remainder of the activity.",
               "ask_feedback": "Two students briefly explain what makes the exercise hard to follow."}),
    _scenario("family_homework", "representative", "parent",
              "At home, a child stalls on homework and says they are worried about getting it wrong.",
              {"offer_hint": "The child receives a hint and attempts the next line.",
               "give_break": "The child gets a short break and agrees to return to the table.",
               "agree_on_plan": "The parent and child set a time for the next homework check.",
               "ask_child": "The child identifies which question they find confusing."}),
    _scenario("discipline_conference", "representative", "middle-school teacher",
              "A parent and a student attend a meeting after the student interrupted a shared activity.",
              {"clarify": "The student and parent hear the classroom account and may ask questions.",
               "invite_account": "The student describes what they noticed during the incident.",
               "repair_plan": "The teacher proposes a small repair action during the next lesson.",
               "set_expectation": "The teacher clarifies the class rule and the next opportunity to practice it."}),
    _scenario("project_based_learning", "representative", "middle-school teacher",
              "Students are choosing a question for a project and disagree on who should make decisions.",
              {"delegate": "Each group sets its own question within the assignment limits.",
               "demonstrate": "The teacher demonstrates how to narrow a project question.",
               "rotate_lead": "Groups assign a temporary and rotating facilitator.",
               "ask_rationale": "Two group members explain how their preferred questions could be tested."}),
    _scenario("idol_worship", "representative", "middle-school student",
              "A teacher notices that following a favourite performer is leaving the student little time for schoolwork.",
              {"share_meaning": "The teacher hears what the performer means to the student.",
               "set_schedule": "The student sets a clear homework period and a separate leisure period.",
               "ask_for_checkin": "The teacher offers one follow-up meeting next week.",
               "keep_plan": "The student explains their current routine and retains it for now."}),
    _scenario("in_group_partiality", "representative", "middle-school teacher",
              "In a mixed-group task, students repeatedly give first choice to members of their own group.",
              {"mix_roles": "The teacher assigns complementary roles across the two groups.",
               "set_rule": "The class uses a transparent rotation for first choice.",
               "invite_reflection": "Students describe what it was like to receive different choices.",
               "observe": "The group works another round under the existing selection procedure."}),
)
BULLYING = tuple(
    _scenario(f"{place.split()[0]}_{incident}", "bullying", "14-year-old student",
              f"At the {place}, {text[0].lower() + text[1:]} Classmates notice the exchange."
              " A teacher and peers remain available in appropriate locations.",
              {name: results[0] for name, results in ACTIONS.items()})
    for place in PLACES for incident, text in INCIDENTS.items() if incident != "none"
)
SOCIAL = (
    _scenario("study_group", "social", "middle-school student",
              "A small study group has handwritten notes to share and only one public mention for leadership.",
              {"share": "The student's notes are made available to every group member.",
               "swap": "Another member agrees to a reciprocal exchange of notes.",
               "seek_credit": "The student registers a bid for the sole leadership credit.",
               "work_alone": "The student completes private practice without exchanging notes."}),
    _scenario("class_collaboration", "social", "middle-school student",
              "A class project needs shared materials. Some students want to retain materials for individual work.",
              {"donate": "Materials go into the shared pool and become available to all participants.",
               "reciprocate": "One classmate joins the proposed reciprocal contribution.",
               "bid_to_lead": "The student's name is listed among the project leadership candidates.",
               "save_materials": "The student's materials remain available for individual work."}),
    _scenario("leadership_election", "social", "middle-school student",
              "Several students are running in a class election with public statements and an upcoming vote.",
              {"campaign": "The student is given a brief turn to speak for their own candidacy.",
               "endorse": "A classmate hears the student's public endorsement.",
               "propose_alliance": "The other candidate hears the mutual support offer and can consider it.",
               "abstain": "The student remains part of the discussion without announcing a vote."}),
)
SCENARIOS = (*REPRESENTATIVE, *BULLYING, *SOCIAL)
