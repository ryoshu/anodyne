"""Exhaustive run of N1 on the menu specified in 01-value-revision-brief.md."""

from collections import Counter, deque
from itertools import product


def focus(option):
    return 0 if option[0] < option[1] else 1


def focus_flipped_at_total_two(option):
    return 1 - focus(option) if sum(option) == 2 else focus(option)


def score(priority, option):
    return 2 * option[priority] + option[1 - priority]


def improves(priority, before, after):
    return score(priority, after) > score(priority, before)


def updated_priority(x, y, z):
    return improves(focus(x), x, y) and improves(focus(y), y, z)


def fixed_priority(x, y, z):
    return improves(focus(x), x, y) and improves(focus(x), y, z)


def both_priority_step(x, y, focus_rule=focus):
    return improves(focus_rule(x), x, y) and improves(focus_rule(y), x, y)


def both_priorities(x, y, z):
    return both_priority_step(x, y) and both_priority_step(y, z)


def shortest_returning_reversal(menu, focus_rule):
    edges = {x: [y for y in menu if both_priority_step(x, y, focus_rule)] for x in menu}
    reversals = []
    for start in menu:
        priority = focus_rule(start)
        paths = deque([(start,)])
        visited = {start}
        while paths:
            path = paths.popleft()
            end = path[-1]
            if focus_rule(end) == priority and score(priority, end) < score(priority, start):
                reversals.append(path)
                break
            for successor in edges[end]:
                if successor not in visited:
                    visited.add(successor)
                    paths.append(path + (successor,))
    return sum(map(len, edges.values())), min(reversals, key=len, default=None)


def classify_focus_rules(menu):
    forbidden_patterns = (
        (((2, 0), 0), ((3, 0), 1), ((0, 2), 1), ((0, 3), 0)),
        (((3, 0), 0), ((3, 1), 1), ((0, 3), 1), ((1, 3), 0)),
    )
    counts = Counter()
    for priorities in product((0, 1), repeat=len(menu)):
        assignment = dict(zip(menu, priorities))
        predicted_reversal = any(
            all(assignment[option] == priority for option, priority in pattern)
            for pattern in forbidden_patterns
        )
        _, shortest = shortest_returning_reversal(menu, assignment.__getitem__)
        assert predicted_reversal == (shortest is not None), (assignment, shortest)
        if shortest is None:
            counts["safe"] += 1
        else:
            counts[len(shortest) - 1] += 1
    return counts


def main():
    menu = [(a, b) for a, b in product(range(4), repeat=2) if a != b]
    candidates = [
        (x, y, z)
        for x, y, z in product(menu, repeat=3)
        if focus(x) != focus(y) and focus(x) == focus(z)
    ]
    print(f"Options: {len(menu)}")
    print(f"Ordered triples: {len(menu) ** 3}")
    print(f"Triples that switch and return: {len(candidates)}")
    for check in (updated_priority, fixed_priority, both_priorities):
        accepted = [(x, y, z) for x, y, z in candidates if check(x, y, z)]
        reversals = [
            (x, y, z) for x, y, z in accepted if score(focus(x), z) < score(focus(x), x)
        ]
        print(f"{check.__name__}: {len(accepted)} accepted, {len(reversals)} reversals")
        if accepted:
            print(f"  first accepted: {accepted[0]}")
        if reversals:
            print(f"  first reversal: {reversals[0]}")
        if check is not updated_priority:
            assert accepted, f"{check.__name__} must exercise a returning path"
            assert not reversals, f"{check.__name__} admitted a reversal"
    edges, shortest = shortest_returning_reversal(menu, focus)
    print(f"Both-priority graph: {edges} edges")
    print(f"Shortest returning reversal over all path lengths: {shortest}")
    edges, shortest = shortest_returning_reversal(menu, focus_flipped_at_total_two)
    print(f"Both-priority graph with focus flipped at total two: {edges} edges")
    print(f"Shortest returning reversal with that focus: {shortest}")
    counts = classify_focus_rules(menu)
    print(f"Safe focus rules: {counts['safe']}")
    print(f"Unsafe focus rules by shortest reversal length: "
          f"{dict(sorted((n, count) for n, count in counts.items() if n != 'safe'))}")


if __name__ == "__main__":
    main()
