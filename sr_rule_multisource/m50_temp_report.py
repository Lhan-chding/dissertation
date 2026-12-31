"""Compare actual G8 feedback opportunities on matched roots, never update from these."""

from collections import Counter, defaultdict

from sr_rule_mechanism.runtime.training import load_json, object_sha, read_rows, require, sha

from . import dev96
from . import m50_report as report
from . import m50_temp as tmp


def one_group(scores):
    require(len(scores) == 8 and [s["draw"] for s in scores] == list(range(8)), "Incomplete batch")
    a = scores[0]["authority"]
    rival = {"C": "R", "T": "R", "R": "T"}[a]
    require(
        all(
            s["authority"] == a
            and s["target"] == int(s["source"] == a)
            and s["source"] in report.SOURCES
            and 0 <= s["J_train"] <= s["J_eval"] <= 1
            for s in scores
        ),
        "Changed score",
    )
    n = Counter(s["source"] for s in scores)
    j = sum(s["J_train"] for s in scores)
    hit = n[a]

    def beats(*others):
        wins = [s["J_train"] for s in scores if s["source"] == a]
        losses = [s["J_train"] for s in scores if s["source"] in others]
        return int(sum(wins) * len(losses) > sum(losses) * len(wins))

    positive = beats(rival)
    return dict(
        n=8,
        hit=hit,
        J=j,
        J_off_target=sum(s["J_train"] for s in scores if not s["target"]),
        J_eval=sum(s["J_eval"] for s in scores),
        both=int(bool(hit and n[rival])),
        positive=positive,
        hit_group=int(hit > 0),
        J_group=int(j > 0),
        mixed_J=int(0 < j < 8),
        full_J=int(j == 8),
        any_report=beats("R", "T") if a == "C" else 0,
        C_over_T=beats("T") if a == "C" else 0,
        valid=sum(s["json_valid"] for s in scores),
        truncated=sum(s["truncated"] for s in scores),
        **{k: n[k] for k in report.SOURCES},
    )


def summarize(groups):
    index = defaultdict(dict)
    for row in groups:
        key = (row["authority"], row["order"], row["root_id"])
        temp = row["temp"]
        require(temp in tmp.TEMPS and temp not in index[key], "Duplicate temperature")
        index[key][temp] = row
    require(len(index) == 88 and len(groups) == 264, "Incomplete temperature panel")
    for matched in index.values():
        require(
            len(matched) == 3 and len({r["input"] for r in matched.values()}) == 1,
            "Input, seed or recipe changed",
        )
    answer = {}
    for a in "CRT":
        for order in ("TR", "RT", "all"):
            block = [
                g
                for (role, o, _), g in index.items()
                if role == a and (order == "all" or o == order)
            ]
            expected = {"C": 8, "R": 12, "T": 24}[a] * (2 if order == "all" else 1)
            require(len(block) == expected, "Wrong role denominator")
            result = {}
            for t in tmp.TEMPS:
                counts = Counter()
                for g in block:
                    counts.update(g[t]["metrics"])
                result[str(t)] = dict(counts, groups=len(block))
                if t != 1:
                    result[str(t)]["vs_1"] = {
                        k: report._paired(
                            [g[t]["metrics"][k] for g in block],
                            [g[1.0]["metrics"][k] for g in block],
                        )
                        for k in ("positive", "hit_group", "J_group")
                    }
            answer[a + "_" + order] = result
    for temp in tmp.TEMPS:
        a = [
            (r, index[("T", "TR", r)][temp]["metrics"], index[("T", "RT", r)][temp]["metrics"])
            for role, o, r in index
            if role == "T" and o == "TR"
        ]
        answer.setdefault("T_same_roots", {})[str(temp)] = {
            k: sum(bool(x[k] and y[k]) for _, x, y in a)
            for k in ("positive", "hit_group", "J_group")
        }
    return answer


def main():
    out = tmp.OUT
    jobs, spec, _ = tmp.register()
    require(
        spec == load_json(out / "registration.json") and jobs == read_rows(out / "jobs.jsonl"),
        "Different registration",
    )
    scores, groups = [], []
    for i, j in enumerate(jobs):
        d = out / "batches" / f"{i:03d}"
        record = load_json(d / "complete.json")
        require(
            record["sha256"] == sha(d / "raw.jsonl")
            and all(record[k] == v for k, v in tmp.job_id(spec, j).items()),
            "Stale draw",
        )
        raw = read_rows(d / "raw.jsonl")
        tmp.validate(raw, j, spec)
        row = j["row"]
        batch = [
            dict(
                dev96.assess(row, r, record),
                draw=k,
                temp=j["temp"],
                full_text=r["full_text"],
                diagnostic_index=i,
            )
            for k, r in enumerate(raw)
        ]
        scores.extend(batch)
        inputs = {
            object_sha(
                [
                    r["prompt_tensor_hash"],
                    r["input_routing"]["processed_pixel_sha256"],
                    r["group_seed"],
                    r["model_input"],
                    dict(r["sampling_parameters"], temperature=1.0),
                ]
            )
            for r in raw
        }
        require(len(inputs) == 1, "Inputs differ within batch")
        groups.append(
            dict(
                authority=row["authority"],
                order=row["order"],
                root_id=row["root_id"],
                temp=j["temp"],
                input=inputs.pop(),
                metrics=one_group(batch),
            )
        )
    result = summarize(groups)
    dev96.stable(out / "scores.jsonl", scores, True)
    dev96.stable(out / "groups.jsonl", groups, True)
    dev96.stable(out / "summary.json", result)
    print(result["T_TR"])


if __name__ == "__main__":
    main()
