"""Validate ten independent reviews and retain every original point in the report."""
import argparse
import collections
import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = Path(r"C:\Users\poror\AppData\Local\Temp\aie1903-cell30-ten-review-report-20261112")
REQUIRED = {"rank", "title", "kind", "evidence_status", "finding", "competition_value", "metrics",
            "proposal", "minimum_test", "cost_and_quota", "risk_or_dependency", "evidence"}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def load_reviews():
    reviews = []
    for i in range(1, 11):
        path = HERE / f"reviewer_{i:02d}.json"
        if not path.exists():
            continue
        value = read(path)
        assert value["reviewer_id"] == f"R{i:02d}", path
        assert len(value["points"]) == 10, path
        assert sorted(p["rank"] for p in value["points"]) == list(range(1, 11)), path
        assert 3 <= len(value["selected_schemes"]) <= 8, path
        for p in value["points"]:
            assert REQUIRED <= p.keys(), (path, p["rank"], REQUIRED-p.keys())
            assert isinstance(p["metrics"], list) and isinstance(p["evidence"], list)
            assert p["finding"].strip() and p["proposal"].strip()
        for s in value["selected_schemes"]:
            assert {"name", "why_selected", "evidence"} <= s.keys(), path
        reviews.append(value)
    return reviews


def source(label, files, description):
    return {"label": label, "files": files, "evidenceFlow": [{"title": "来源与处理", "detail": description}]}


def markdown(reviews, points, annotation):
    lookup = {p["point_id"]: p for p in points}
    lines = ["# Cell30 十位独立审查员完整报告", "", annotation["summary"], "",
             "## 主智能体建议顺序", "", "|顺序|建议|先做什么|原始意见|", "|---|---|---|---|"]
    for action in annotation["actions"]:
        refs = "、".join(action["point_ids"])
        lines.append(f'|{action["priority"]}|{action["title"]}|{action["action"]}|{refs}|')
    lines += ["", annotation["disagreements"], "", "## 全部100条原始意见", "",
              "以下保留每位审查员的原始排序和意见。重复意见不删除；主智能体的分类、采纳判断及核实结果另列，不替换原文。", ""]
    for review in reviews:
        rid = review["reviewer_id"]
        lines += [f"## {rid}", "", review["overall_assessment"], "", "**独立选中的方案：**", ""]
        for scheme in review["selected_schemes"]:
            lines.append(f'- **{scheme["name"]}**：{scheme["why_selected"]}')
        lines.append("")
        for point in sorted(review["points"], key=lambda p: p["rank"]):
            pid = f'{rid}-{point["rank"]:02d}'
            p = lookup[pid]
            lines += [f'### {pid} · {point["title"]}', "",
                      f'原排序：{point["rank"]}；类型：{point["kind"]}；原证据状态：{point["evidence_status"]}；关注指标：{"、".join(point["metrics"])}。', "",
                      f'**原始意见：** {point["finding"]}', "",
                      f'**比赛价值：** {point["competition_value"]}', "",
                      f'**建议：** {point["proposal"]}', "",
                      f'**最小验证：** {point["minimum_test"]}', "",
                      f'**资源和提交次数：** {point["cost_and_quota"]}', "",
                      f'**风险或依赖：** {point["risk_or_dependency"]}', "",
                      f'**主审判断：{p["root_decision"]}。** {p["root_reason"]}', "",
                      f'主审核实状态：{p.get("root_verified_status", "见原证据状态及上述判断")}。', "", "依据：", ""]
            for evidence in point["evidence"]:
                lines.append(f'- {evidence}')
            lines.append("")
    lines += ["## 评审方式与边界", "", annotation["method_note"], "",
              "原始文件：reviewer_01.json至reviewer_10.json；主审分类：MASTER_ANNOTATIONS.json；事实核对：FACT_CHECKS.json；范围快照：github_inventory.json。", ""]
    text = "\n".join(lines)
    assert sum(line.startswith("### R") for line in lines) == 100
    assert all(text.count(f'### {p["point_id"]} ·') == 1 for p in points)
    (HERE / "REPORT.md").write_text(text, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--complete", action="store_true")
    parser.add_argument("--project-dir", type=Path, default=PROJECT, help="Optional prepared Data report app; skipped if not present")
    args = parser.parse_args()
    reviews = load_reviews()
    annotation_path = HERE / "MASTER_ANNOTATIONS.json"
    annotation = read(annotation_path) if annotation_path.exists() else {}
    annotations = annotation.get("points", {})
    points, schemes, summaries = [], [], []
    for review in reviews:
        rid = review["reviewer_id"]
        for p in sorted(review["points"], key=lambda p: p["rank"]):
            pid = f'{rid}-{p["rank"]:02d}'
            note = annotations.get(pid, {"topic": "待主审归类", "root_decision": "待汇总", "root_reason": "独立意见已保留，主智能体尚未完成综合评议。"})
            points.append({**p, "point_id": pid, "reviewer_id": rid, "metrics_text": "、".join(p["metrics"]), **note})
        for s in review["selected_schemes"]:
            schemes.append({**s, "reviewer_id": rid})
        summaries.append({"reviewer_id": rid, "overall_assessment": review["overall_assessment"], "selected_count": len(review["selected_schemes"])})
    assert len(points) == 10*len(reviews) and len({p["point_id"] for p in points}) == len(points)
    if args.complete:
        assert len(reviews) == 10 and len(points) == 100
        assert set(annotations) == {p["point_id"] for p in points}
        assert all(p["root_decision"] != "待汇总" for p in points)
        for action in annotation["actions"]:
            assert set(action["point_ids"]) <= set(annotations), action
    snapshot = read(HERE / "report_snapshot.json")
    snapshot["report"] = {"asOf": "2026-11-12"}
    snapshot["buildStatus"] = "complete" if args.complete else "creating"
    snapshot["masterSummary"] = annotation.get("summary", f"## 审查进行中\n\n已收到{len(reviews)}位独立审查员的{len(points)}条意见；目标为10位、每位10条。此版本保留已完成意见，主智能体正在核对、归类和排列综合建议，尚未完成最终报告。")
    snapshot["methodNote"] = annotation.get("method_note", "只评价Cell30的GitHub方案；每位审查员自行选方案，未读取其他审查员的意见。重复意见保留。没有训练模型、搜索新参数、提交官网或改变最终提交。")
    snapshot["disagreements"] = annotation.get("disagreements", "")
    history = list(csv.DictReader((HERE.parents[2] / "official_history_20261111/official_submissions.csv").open(encoding="utf-8-sig")))
    variants = [("SECOND_GUARDED", "Second Guarded"), ("R65_", "R65 周末适配"), ("R81_", "R81 周末适配"), ("R83_", "R83 纯因果"), ("SUBSTANTIAL", "Substantial"), ("TRIAL23", "Trial23，纪录参照")]
    comparison = []
    for token, label in variants:
        matches = [r for r in history if r["track"] == "cell30" and token in r["file"].upper()]
        assert len(matches) == 1, (token, matches)
        row = matches[0]
        comparison.append({"version": label, "file": row["file"], "submitted_at": row["submitted_at"], **{k: float(row[k]) for k in ["MAE", "RMSE", "MAPE", "masked_low", "masked_high"]}})
    snapshot["queries"]["official_comparison"] = {"rows": comparison, "source": source("六份具体版本的官网实测", ["official_history_20261111/official_submissions.csv"], "只取已评分Cell30文件，按精确变体对应；五项均越低越好，掩码为30万/100万。")}
    files = [f'reviewer_{r["reviewer_id"][1:]}.json' for r in reviews]
    snapshot["queries"]["review_points"] = {"rows": points, "source": source("独立审查员完整原文与主审单列判断", files+["MASTER_ANNOTATIONS.json"], "每位独立审查员10条排序意见完整载入；主审主题和判断另存，不改原文。重复项不删除；提及次数不代表实验证明。")}
    snapshot["queries"]["selected_schemes"] = {"rows": schemes, "source": source("审查员独立选中的GitHub Cell30方案", files, "保留每位审查员原始方案名及理由；不同变体不视为同一份官网提交。")}
    snapshot["queries"]["reviewer_summaries"] = {"rows": summaries, "source": source("十位审查员原始整体评价", files, "原始overall_assessment与独立选择方案数，未改写为主审意见。")}
    groups = collections.defaultdict(list)
    if annotation:
        for p in points:
            groups[p["topic"]].append(p)
    counts = [{"topic": key, "reviewer_count": len({p["reviewer_id"] for p in value}), "point_count": len(value), "point_ids": [p["point_id"] for p in value]} for key, value in groups.items()]
    counts.sort(key=lambda p: (-p["reviewer_count"], -p["point_count"], p["topic"]))
    snapshot["queries"]["topic_counts"] = {"rows": counts, "source": {**source("主审归类后各主题的提及人数", files+["MASTER_ANNOTATIONS.json"], "每条意见仅归一个主要主题；reviewer_count对同主题的审查员ID去重，最多10人。分类是主审判断，不是统计显著性或预期成绩增益。"), "metricDefinitions": [{"label": "提及审查员人数", "definition": "每主题去重审查员ID的数量，不是独立模型数量或有效概率。", "componentIds": ["review-theme-chart"]}]}}
    actions = [{**a, "point_ids_text": "、".join(a["point_ids"])} for a in annotation.get("actions", [])]
    snapshot["queries"]["master_actions"] = {"rows": actions, "source": source("主智能体的建议顺序", ["MASTER_ANNOTATIONS.json", "FACT_CHECKS.json"], "按可验证的比赛价值、已知事实、实施成本和规则依赖排序，不按提及次数直接投票。")}
    write(HERE / "combined_reviews.json", {"reviews": reviews, "points_with_master_annotations": points, "completed_reviewers": len(reviews), "original_point_count": len(points), "all100_complete": args.complete})
    write(HERE / "report_snapshot.json", snapshot)
    if (args.project_dir / "src").is_dir():
        write(args.project_dir / "src/data.json", snapshot)
    if args.complete:
        markdown(reviews, points, annotation)
    print(json.dumps({"completed_reviewers": len(reviews), "points": len(points), "selected_schemes": len(schemes), "master_annotated": len(annotations), "complete": args.complete}, ensure_ascii=False))


if __name__ == "__main__":
    main()
