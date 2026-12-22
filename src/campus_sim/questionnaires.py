"""Versioned questionnaires with scoring owned by the program, never the LLM."""

RSES_VERSION = "rses-en-umd-v1"
RSES_SOURCE = "https://socy.umd.edu/about-us/using-rosenberg-self-esteem-scale"
# Use the UMD ordering, not the alternative order beginning with satisfaction.
# Public-domain scale; Rosenberg, M. (1965), Society and the Adolescent Self-Image.
RSES_ITEMS = (
    ("q1", "I feel that I'm a person of worth, at least on an equal plane with others.", False),
    ("q2", "I feel that I have a number of good qualities.", False),
    ("q3", "All in all, I am inclined to feel that I am a failure.", True),
    ("q4", "I am able to do things as well as most other people.", False),
    ("q5", "I feel I do not have much to be proud of.", True),
    ("q6", "I take a positive attitude toward myself.", False),
    ("q7", "On the whole, I am satisfied with myself.", False),
    ("q8", "I wish I could have more respect for myself.", True),
    ("q9", "I certainly feel useless at times.", True),
    ("q10", "At times I think I am no good at all.", True),
)
ANSWERS = {"strongly_disagree": 0, "disagree": 1, "agree": 2, "strongly_agree": 3}


def rses_form():
    """Respondent form deliberately excludes reversal flags and the scoring key."""
    return {"instrument": "RSES", "version": RSES_VERSION, "language": "en",
            "instructions": "Indicate your general feelings about yourself at this frozen time.",
            "options": list(ANSWERS),
            "items": [{"id": key, "text": text} for key, text, _reverse in RSES_ITEMS]}


def score_rses(answers):
    """Require all ten categorical answers for a total; no imputation or cutoffs."""
    if not isinstance(answers, dict):
        raise TypeError("RSES answers must be an object")
    if set(answers) - {key for key, _text, _reverse in RSES_ITEMS}:
        raise ValueError("unknown RSES item")
    points = {}
    for key, _text, reverse in RSES_ITEMS:
        answer = answers.get(key)
        if answer is None:
            points[key] = None
        elif not isinstance(answer, str) or answer not in ANSWERS:
            raise ValueError("invalid RSES answer")
        else:
            value = ANSWERS[answer]
            points[key] = 3 - value if reverse else value
    missing = [key for key, value in points.items() if value is None]
    return {"instrument": "RSES", "version": RSES_VERSION, "range": [0, 30],
            "item_scores": points, "n_answered": 10 - len(missing), "missing_items": missing,
            "total": None if missing else sum(points.values()), "imputation": "none"}
