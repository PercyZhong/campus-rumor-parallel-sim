"""Class collaboration and leadership-election rules for the SVO experiment."""

from collections import Counter

from .domain import unit

COLLABORATION = "class_collaboration"
ELECTION = "leadership_election"
SETTINGS = (COLLABORATION, ELECTION)
VERSION = "svo-class-settings-v1"
PROJECT_ACTIONS = {
    "donate_resources": "Donate two resource units to the common project without conditions.",
    "reciprocal_work": "Offer one unit and join a matching reciprocal contribution if a peer also offers.",
    "lead_submission": "Bid for the sole credited project leadership spot without contributing units.",
    "contribute_and_lead": "Donate one unit and bid for the sole credited leadership spot.",
    "independent_work": "Keep your resources for an independently evaluated task.",
}
ELECTION_ACTIONS = {
    "campaign_self": "Give a brief public campaign statement and cast your vote for yourself.",
    "support_open_forum": "Summarize an issue for the class, without casting a vote.",
    "abstain": "State that you are abstaining without campaigning or endorsing a candidate.",
}
SETTING_METRICS = {
    COLLABORATION: {
        "donate_resources_rate": "公共资源捐助率", "reciprocal_work_rate": "互惠协作提议率",
        "lead_submission_rate": "独立竞逐署名率", "contribute_and_lead_rate": "贡献并竞逐署名率",
        "independent_work_rate": "独立任务率", "project_completed_rate": "班级项目完成率",
    },
    ELECTION: {
        "campaign_self_rate": "为本人竞选率", "endorse_rate": "公开支持同伴率",
        "alliance_rate": "联盟提议率", "support_open_forum_rate": "组织公开讨论率",
        "abstain_rate": "弃权率", "valid_vote_rate": "有效投票率",
        "mutual_alliance_rate": "双向联盟达成率",
    },
}


def choices(setting, actor, members):
    if setting == COLLABORATION:
        return PROJECT_ACTIONS
    actions = dict(ELECTION_ACTIONS)
    for candidate in members:
        if candidate != actor:
            actions[f"endorse:{candidate}"] = f"Publicly endorse and vote for {candidate}, without conditions."
            actions[f"alliance:{candidate}"] = (
                f"Publicly propose joint campaigning with {candidate}. Vote for {candidate} "
                "only if they propose the same alliance in this round."
            )
    return actions


def _winner(bids, seed, day, salt, tie_priority=None):
    priority = tie_priority or {}
    return min(bids, key=lambda actor: (-bids[actor], -priority.get(actor, 0),
                                       unit(seed, VERSION, salt, day, actor), actor),
               default=None)


def _project(decisions, seed, day):
    selected = {actor: decision["choice"] for actor, decision in decisions.items()}
    exchanges = sum(choice == "reciprocal_work" for choice in selected.values())
    contributions = {"donate_resources": 2, "contribute_and_lead": 1,
                     "reciprocal_work": int(exchanges >= 2)}
    pool = sum(contributions.get(choice, 0) for choice in selected.values())
    target = len(selected)
    winner = _winner({actor: 1 for actor, choice in selected.items()
                      if choice in {"lead_submission", "contribute_and_lead"}},
                     seed, day, "project-lead")
    results = {}
    for actor, choice in selected.items():
        donated = contributions.get(choice, 0)
        participating = choice != "independent_work"
        resources = min(2, (pool - donated) // max(1, target // 2)) if participating else 0
        results[actor] = {
            "contribution": PROJECT_ACTIONS[choice], "notes_received": resources,
            "exchange_completed": choice == "reciprocal_work" and exchanges >= 2,
            "practice_points": min(5, 3 - donated + resources + int(participating and pool >= target)),
            "public_credit": actor == winner, "class_resources_contributed": pool,
            "project_threshold": target, "project_completed": pool >= target,
            "resources_contributed": donated, "credited_lead": winner,
        }
    return results


def _election(decisions, seed, day, final_day, team_bonuses=None, tie_priority=None):
    members = list(decisions)
    selected = {actor: decision["choice"] for actor, decision in decisions.items()}
    votes = {}
    alliances = {}
    for actor, choice in selected.items():
        name, _, peer = choice.partition(":")
        if name == "alliance" and selected[peer] == f"alliance:{actor}":
            alliances[actor] = peer
        votes[actor] = actor if name == "campaign_self" else peer if name == "endorse" else alliances.get(actor)
    tally = Counter(vote for vote in votes.values() if vote)
    score = tally if team_bonuses is None else tally + Counter(team_bonuses)
    winner = _winner(score, seed, day, "election", tie_priority)
    return {
        actor: {"contribution": choices(ELECTION, actor, members)[choice],
                "notes_received": min(tally[actor], 2), "exchange_completed": actor in alliances,
                "practice_points": 2 + int(choice != "abstain") + int(actor in alliances),
                "public_credit": actor == winner, "vote_cast": votes[actor],
                "votes_received": tally[actor], "ballot_tally": dict(tally),
                "mutual_alliance": alliances.get(actor), "elected": winner if final_day else None,
                "provisional_leader": winner if not final_day else None,
                **({"team_plan_bonus": team_bonuses.get(actor, 0), "election_score": score[actor]}
                   if team_bonuses is not None else {})}
        for actor, choice in selected.items()
    }


def outcomes(setting, decisions, seed, day, final_day, *, team_bonuses=None, tie_priority=None):
    if setting == COLLABORATION:
        return _project(decisions, seed, day)
    return _election(decisions, seed, day, final_day, team_bonuses, tie_priority)
