"""Readable, filesystem-safe experiment names."""


def run_stem(condition, seed, config):
    """Place the decision driver immediately after the policy name."""
    if config.get("driver") == "llm":
        driver = f"llm-{config['model_provider']}-{config['model_id']}"
    else:
        driver = "rule"
    scenario = ("social-" if config.get("scenario") == "social_competition" else
                f"bullying-{config.get('bullying_teacher_strategy', 'none')}-"
                if config.get("scenario") == "school_bullying" else
                f"family-p{round(config.get('family_pressure_level', 0.5) * 100):03d}-"
                if config.get("scenario") == "family_economic_pressure" else
                "romance-choice-" if config.get("scenario") == "romantic_rejection" and config.get("specialized_driver") == "llm" else
                f"romance-r{round(config.get('romantic_rejection_probability', 0.5) * 100):03d}-"
                if config.get("scenario") == "romantic_rejection" else
                f"refusal-{config.get('school_refusal_strategy', 'none')}-"
                if config.get("scenario") == "school_refusal" else
                f"peerpressure-p{round(config.get('peer_pressure_level', 0.5) * 100):03d}-"
                if config.get("scenario") == "peer_pressure" else
                f"rumor-p{round(config.get('rumor_spread_level', 0.5) * 100):03d}-"
                if config.get("scenario") == "rumor_spread" else
                f"transfer-{config.get('transfer_integration_strategy', 'orientation')}-"
                if config.get("scenario") == "transfer_integration" else
                f"intergroup-{config.get('intergroup_bias_strategy', 'same_group_contact')}-"
                if config.get("scenario") == "intergroup_bias" else
                f"discipline-{config.get('discipline_strategy', 'record_only')}-"
                if config.get("scenario") == "discipline" else
                f"integrity-{config.get('academic_integrity_strategy', 'rules_only')}-"
                if config.get("scenario") == "academic_integrity" else "")
    return f"{scenario}{condition}-{driver}-seed{seed}"
