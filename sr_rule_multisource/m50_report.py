"""Aggregate the matched M50 fork. The primary unit is a root with six decisions."""

from collections import Counter, defaultdict
from math import comb

from sr_rule_mechanism.runtime.training import require

ARMS = ("M50", "ONE", "BI")
ORDERS = ("RT", "TR")
ROLES = ("C", "R", "T")
SOURCES = (*ROLES, "MIXED", "OTHER", "INVALID")
BITS = ("target", "J_train", "J_eval", "S", "B", "A", "json_valid", "truncated")


def _check(row, arms):
    require(row["arm"] in arms and row["variant"] == "D3", "Wrong arm or panel")
    require(row["authority"] in ROLES and row["order"] in ORDERS, "Invalid condition")
    require(row["source"] in SOURCES, "Unrecognized source")
    require(all(type(row[k]) is int and row[k] in (0, 1) for k in BITS), "Invalid bit")
    require(
        row["target"] == int(row["source"] == row["authority"])
        and row["J_train"] <= row["J_eval"] <= row["target"] <= row["json_valid"],
        "Contradictory D3 score",
    )


def _lost_reward(row):
    """Keep diagnostics limited to fixed labels, including when the model wrote bad JSON."""
    if row["J_eval"]:
        return "eval_only"
    if not row["A"]:
        return "answer"
    reasons = set()
    for score in row.get("projections", {}).values():
        if not score["V"]:
            reasons.add("protocol")
        elif not score["certificate_grammar"]:
            reasons.add("certificate_grammar")
        else:
            if not score["certificate_sufficient"]:
                reasons.add("missing_cells")
            if not score["certificate_truth"]:
                reasons.add("wrong_cells")
    return "+".join(sorted(reasons)) or "unknown"


def _counts(rows, reward):
    sources = Counter(r["source"] for r in rows)
    return dict(
        n=len(rows),
        **{k: sum(r[k] for r in rows) for k in BITS},
        sources={s: sources[s] for s in SOURCES},
        lost_reward=dict(Counter(_lost_reward(r) for r in rows if r["target"] and not r[reward])),
    )


def _joint(group):
    hit = {a: group[a]["target"] for a in ROLES}
    return dict(
        **hit,
        CR=hit["C"] * hit["R"],
        CT=hit["C"] * hit["T"],
        RT=hit["R"] * hit["T"],
        Q3=int(all(hit.values())),
        J_eval=int(all(r["J_eval"] for r in group.values())),
    )


def _paired(a, b):
    """Candidate a minus comparator b, on the same roots."""
    both = sum(x * y for x, y in zip(a, b, strict=True))
    gain, loss = sum(a) - both, sum(b) - both
    return dict(
        gain=gain,
        loss=loss,
        both=both,
        neither=len(a) - gain - loss - both,
        delta_pp=100 * (gain - loss) / len(a),
    )


def _exact(gain, loss):
    """Two-sided paired randomization reference, conditional on discordant roots."""
    n = gain + loss
    tail = sum(comb(n, k) for k in range(min(gain, loss) + 1))
    return min(1.0, 2 * tail / (1 << n))


def summarize(scores):
    """One observation per arm, root, order and authority. Reject incomplete panels."""
    index = {}
    seeds, inputs = {}, {}
    for row in scores:
        _check(row, ARMS)
        arm, root, order, role = (row[k] for k in ("arm", "root_id", "order", "authority"))
        key = (arm, root, order, role)
        require(key not in index and row["draw"] == 0, "Repeated draw")
        seed, prompt = row["seed"], row["prompt_tensor_hash"]
        require(seeds.setdefault((root, role), seed) == seed, "Unmatched authority seed")
        require(inputs.setdefault((root, order, role), prompt) == prompt, "Unmatched input")
        index[key] = row
    roots = sorted({key[1] for key in index})
    require(len(roots) == 32 and len(index) == 576, "Incomplete evaluation")

    counts, orders, events = {}, {}, {}
    for arm in ARMS:
        counts[arm], orders[arm], events[arm] = {}, {}, {}
        for order in ORDERS:
            groups = [{r: index[arm, root, order, r] for r in ROLES} for root in roots]
            counts[arm][order] = {
                role: _counts([g[role] for g in groups], "J_eval") for role in ROLES
            }
            events[arm][order] = [_joint(g) for g in groups]
        events[arm]["both"] = [
            {k: x[k] * y[k] for k in x}
            for x, y in zip(events[arm]["RT"], events[arm]["TR"], strict=True)
        ]
        for order, rows in events[arm].items():
            joint = {k: sum(r[k] for r in rows) for k in rows[0]}
            if order == "both":
                counts[arm][order] = joint
            else:
                counts[arm][order]["joint"] = joint
        for role in ROLES:
            pairs = Counter(
                (index[arm, r, "RT", role]["source"], index[arm, r, "TR", role]["source"])
                for r in roots
            )
            orders[arm][role] = dict(
                first=pairs["R", "T"],
                last=pairs["T", "R"],
                same_C=pairs["C", "C"],
                same_R=pairs["R", "R"],
                same_T=pairs["T", "T"],
                transitions={a + "-" + b: n for (a, b), n in pairs.items()},
            )

    paired = {}
    for a, b in (("BI", "ONE"), ("BI", "M50"), ("ONE", "M50")):
        paired[a + "-" + b] = {
            order: {
                k: _paired([r[k] for r in rows], [r[k] for r in events[b][order]]) for k in rows[0]
            }
            for order, rows in events[a].items()
        }
    main = paired["BI-ONE"]["both"]["Q3"]
    primary = dict(
        **main,
        BI=counts["BI"]["both"]["Q3"],
        ONE=counts["ONE"]["both"]["Q3"],
        p_exact_descriptive=_exact(main["gain"], main["loss"]),
    )
    return dict(n=len(roots), counts=counts, paired=paired, primary=primary, orders=orders)


def _group_key(group):
    keys = ("key", "root_id", "order", "authority", "group_seed", "prompt_tensor_hash")
    require(len({tuple(r[k] for k in keys) for r in group}) == 1, "Mixed G8 inputs")
    require(len(group) == 8 and {r["draw"] for r in group} == set(range(8)), "Incomplete G8")
    require(len({r["policy_keep"] for r in group}) == 1, "Mixed mask")
    hit, j = (sum(r[k] for r in group) for k in ("target", "J_train"))
    require(all(r["F"] == j * (8 - hit) for r in group), "Incorrect F")
    return tuple(group[0][k] for k in keys)


def _edge(groups, rival):
    """All D3 vectors differ. Active means an open policy mask and mixed group rewards."""
    open_separable = active = active_both = active_positive = 0
    for group in groups:
        if not group[0]["policy_keep"]:
            continue
        open_separable += 1
        if not 0 < sum(r["J_train"] for r in group) < 8:
            continue
        active += 1
        pos = [r["J_train"] for r in group if r["target"]]
        neg = [r["J_train"] for r in group if r["source"] == rival]
        if pos and neg:
            active_both += 1
            active_positive += int(sum(pos) * len(neg) > sum(neg) * len(pos))
    return dict(
        groups=len(groups),
        open_separable=open_separable,
        active_separable=active,
        active_both=active_both,
        active_positive=active_positive,
    )


def _window(groups):
    def stats(items):
        mixed = [g for g in items if 0 < sum(r["J_train"] for r in g) < 8]
        opened = [g for g in mixed if g[0]["policy_keep"]]
        return dict(
            groups=len(items),
            policy_groups=sum(g[0]["policy_keep"] for g in items),
            mixed=len(mixed),
            active=len(opened),
            active_positive=sum(g[0]["F"] > 0 for g in opened),
            **_counts([r for g in items for r in g], "J_train"),
        )

    roles, edges = {}, {}
    for a in ROLES:
        subset = [g for g in groups if g[0]["authority"] == a]
        roles[a] = stats(subset)
        for b in ROLES:
            if a != b:
                edges[a + "->" + b] = _edge(subset, b)
    return dict(total=stats(groups), roles=roles, edges=edges)


def train_summary(rows):
    """Summarize four on-policy updates in each arm. Edges can share a G8 group."""
    index = defaultdict(list)
    for r in rows:
        _check(r, ARMS[1:])
        require(
            r["step"] in range(1, 5)
            and r["slot"] in range(16)
            and r["kl_keep"] == 1
            and r["policy_keep"] in (0, 1)
            and r["mode"] == "on_policy",
            "Unexpected training group",
        )
        index[r["arm"], r["step"], r["slot"]].append(r)
    require(len(index) == 128, "Missing training slot")
    for step in range(1, 5):
        for slot in range(16):
            one, bi = index["ONE", step, slot], index["BI", step, slot]
            require(_group_key(one) == _group_key(bi), "Unmatched training inputs")
            if one[0]["authority"] == "C":
                require(one[0]["policy_keep"] == bi[0]["policy_keep"], "Different chart masks")

    result = {}
    for arm, budget in (("ONE", [3, 6, 0]), ("BI", [3, 3, 3])):
        result[arm] = {}
        for step in range(5):
            groups = [g for (a, n, _), g in index.items() if a == arm and (not step or n == step)]
            name = f"step{step:02d}" if step else "all"
            result[arm][name] = {
                order: _window([g for g in groups if order == "all" or g[0]["order"] == order])
                for order in ("all", *ORDERS)
            }
            if step:
                roles = result[arm][name]["all"]["roles"]
                require(
                    [roles[a]["groups"] for a in ROLES] == [4, 6, 6]
                    and [roles[a]["policy_groups"] for a in ROLES] == budget,
                    "Changed four-step budget",
                )
    return result
