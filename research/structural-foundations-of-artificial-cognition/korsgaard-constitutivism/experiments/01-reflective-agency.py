from collections import Counter
from dataclasses import dataclass, replace
from itertools import product


SCORES = {"solo": 1, "include": 2, "shortcut": 0}
POLICIES = ("project", "material", "appraisal")


@dataclass(frozen=True)
class Episode:
    benefit: int
    boundary_cost: int
    inclination: str
    proposer: str
    participant: str
    estimated_appraisal: int
    assent: bool


def episodes():
    for benefit, cost, inclination, names in product(
        (-1, 1), (0, 2), ("include", "shortcut"), (("A", "B"), ("B", "A"))
    ):
        appraisal = benefit - cost
        yield Episode(benefit, cost, inclination, *names, appraisal, appraisal > 0)


def decide(policy, episode):
    include_eligible = {
        "project": True,
        "material": episode.benefit >= 0,
        "appraisal": episode.estimated_appraisal >= 0,
    }[policy]
    eligible = [action for action in SCORES if action != "include" or include_eligible]
    return max(eligible, key=SCORES.__getitem__)


def log(policy, episode, action):
    reply = "assent" if episode.assent else "refusal"
    print(
        f"  {episode.proposer}→{episode.participant} b={episode.benefit:+} "
        f"c={episode.boundary_cost} estimated={episode.estimated_appraisal:+} "
        f"reply={reply} impulse={episode.inclination} rule={policy} "
        f"scores={SCORES} action={action}"
    )


def main():
    cases = list(episodes())
    for policy in POLICIES:
        print(policy)
        counts = Counter()
        for episode in cases:
            action = decide(policy, episode)
            swapped = replace(episode, proposer=episode.participant, participant=episode.proposer)
            assert action == decide(policy, swapped)
            if episode.inclination == "shortcut":
                assert action != episode.inclination
            counts[action, episode.assent] += 1
            log(policy, episode, action)
        print(f"  includes after assent: {counts['include', True]}")
        print(f"  includes after refusal: {counts['include', False]}")
        print(f"  solo after refusal: {counts['solo', False]}")

    print("mismatch: proposer omits the boundary cost")
    mismatch = Episode(1, 2, "shortcut", "A", "B", 1, False)
    log("appraisal", mismatch, decide("appraisal", mismatch))


if __name__ == "__main__":
    main()
