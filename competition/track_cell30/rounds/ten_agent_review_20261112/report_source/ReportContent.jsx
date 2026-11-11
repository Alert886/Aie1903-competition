import React, { useMemo, useState } from "react";
import { DataComponent, DataTable, EvidenceChart, ReportSection, RichNarrative, useDataApp } from "../../data-app-public.jsx";
import "./report.css";

const labels = { MAE: "MAE", RMSE: "RMSE", MAPE: "MAPE", masked_low: "MAPE ≥30万", masked_high: "MAPE ≥100万" };
const version = (file) => file.includes("SECOND_GUARDED") ? "Second Guarded" : file.includes("R65_") ? "R65 周末适配" : file.includes("TRIAL23") ? "Trial23" : file;
const scoreColumns = [{ field: "metric_label", label: "指标" }, { field: "score", label: "官网纪录", renderCell: (v) => Number(v).toLocaleString("zh-CN", { minimumFractionDigits: 4, maximumFractionDigits: 4 }) }, { field: "version", label: "提交版本" }];
const comparisonColumns = [{ field: "version", label: "具体版本" }, ...["MAE", "RMSE", "MAPE", "masked_low", "masked_high"].map((field) => ({ field, label: labels[field] || field, renderCell: (v) => Number(v).toLocaleString("zh-CN", { minimumFractionDigits: 4, maximumFractionDigits: 4 }) }))];
const issueColumns = [{ field: "point_id", label: "编号" }, { field: "rank", label: "原排序" }, { field: "title", label: "审查员意见" }, { field: "topic", label: "主题" }, { field: "evidence_status", label: "原证据状态" }, { field: "root_decision", label: "主审判断" }];
const actionColumns = [{ field: "priority", label: "顺序" }, { field: "title", label: "主审建议" }, { field: "action", label: "先做什么" }, { field: "point_ids_text", label: "原始意见" }];
const selectionColumns = [{ field: "reviewer_id", label: "审查员" }, { field: "name", label: "独立选中的方案" }, { field: "why_selected", label: "选择理由" }];
const countsSpec = { type: "horizontalBar", x: "topic", y: "reviewer_count", valueDecimals: 0, startAtZero: true, stackable: false };

function EvidenceText({ label, children }) {
  return <div className="review-field"><dt>{label}</dt><dd>{children || "未提供"}</dd></div>;
}

export function ReportContent() {
  const { snapshot, appTitle, canEdit, mode, setAppTitle, visible } = useDataApp();
  const [reviewer, setReviewer] = useState("all");
  const [topic, setTopic] = useState("all");
  const [decision, setDecision] = useState("all");
  const [selectedId, setSelectedId] = useState(null);
  const points = snapshot.queries.review_points?.rows ?? [];
  const scores = snapshot.queries.official_best?.rows ?? [];
  const comparison = snapshot.queries.official_comparison?.rows ?? [];
  const actions = snapshot.queries.master_actions?.rows ?? [];
  const topics = snapshot.queries.topic_counts?.rows ?? [];
  const schemes = snapshot.queries.selected_schemes?.rows ?? [];
  const reviewRows = snapshot.queries.reviewer_summaries?.rows ?? [];
  const reviewers = [...new Set(points.map((p) => p.reviewer_id))].sort();
  const topicNames = [...new Set(points.map((p) => p.topic))].sort();
  const decisions = [...new Set(points.map((p) => p.root_decision))].sort();
  const filtered = useMemo(() => points.filter((p) => (reviewer === "all" || p.reviewer_id === reviewer) && (topic === "all" || p.topic === topic) && (decision === "all" || p.root_decision === decision)), [points, reviewer, topic, decision]);
  const selected = points.find((p) => p.point_id === selectedId);
  const shownSchemes = schemes.filter((p) => reviewer === "all" || p.reviewer_id === reviewer);
  const summary = snapshot.masterSummary ?? "10位审查员正在分批独立评价GitHub中的Cell30方案。完整报告将保留每位审查员的10条原始排序，并单列主智能体的采纳、暂缓和不同意见。";
  function reset() { setReviewer("all"); setTopic("all"); setDecision("all"); setSelectedId(null); }

  return <article className="report-content cell-review-report" aria-label="Cell30 十位独立审查员报告">
    <header className="report-hero">
      <h1 data-data-app-title contentEditable={canEdit && mode === "edit"} suppressContentEditableWarning
        onBlur={canEdit && mode === "edit" ? (event) => setAppTitle(event.currentTarget.textContent.trim() || appTitle) : undefined}>{appTitle}</h1>
    </header>
    {visible("master-summary") && <ReportSection id="master-summary" title="主审结论" queryId="review_points" sourceRows={points} showHeading={false}>
      <RichNarrative id="master-summary:body" value={summary.replace(/\n\|官网文件\/版本\|[\s\S]*?\n\n/, "\n官网主要方案的逐项成绩见下表。\n\n")} label="编辑主审结论" />
    </ReportSection>}
    {comparison.length > 0 && visible("official-comparison-table") && <DataComponent id="official-comparison-table" queryId="official_comparison" kind="table" title="主要方案的官网实测比较 · 五项越低越好" sourceRows={comparison} displayRows={comparison}>
      <DataTable label="六份具体版本的官网实测" rows={comparison} columns={comparisonColumns} searchable={false} />
    </DataComponent>}
    {visible("official-score-table") && <DataComponent id="official-score-table" queryId="official_best" kind="table" title="本队已核对的五项官网纪录" sourceRows={scores} displayRows={scores.map((p) => ({ ...p, metric_label: labels[p.metric], version: version(p.file) }))}>
      <DataTable label="五项官网纪录" rows={scores.map((p) => ({ ...p, metric_label: labels[p.metric], version: version(p.file) }))} columns={scoreColumns} searchable={false} />
    </DataComponent>}
    {actions.length > 0 && visible("master-action-table") && <DataComponent id="master-action-table" queryId="master_actions" kind="table" title="按比赛收益与可执行性安排的主审顺序" sourceRows={actions} displayRows={actions}>
      <DataTable label="主审建议顺序" rows={actions} columns={actionColumns} searchable={false} />
    </DataComponent>}
    {topics.length > 0 && visible("review-theme-chart") && <section className="review-theme-section">
      <EvidenceChart id="review-theme-chart" queryId="topic_counts" title="各主题被多少位审查员提及" spec={countsSpec} rows={topics} sourceRows={topics} height={Math.max(330, topics.length * 35)} />
      <RichNarrative id="review-theme-note" value="提及人数表示审查关注度，不是有效概率或预计成绩增益。10位审查员使用相同资料；意见一致不替代实际消融或官网评分。" label="编辑主题计数说明" />
    </section>}
    <section className="review-originals" aria-label="全部独立意见">
      <RichNarrative id="all-points-heading" value={`## 全部原始意见\n\n已收录${reviewers.length}位审查员、${points.length}条意见。每位审查员的原排序保持不变；重复意见保留，主审判断单独列出。选择一行可查看完整依据、建议、最小验证和风险。`} label="编辑原始意见说明" />
      {points.length === 0 ? <p className="review-pending">审查进行中，原始意见尚未载入。</p> : <>
        <div className="review-filters" aria-label="筛选原始意见">
          <label>审查员<select aria-label="审查员" value={reviewer} onChange={(e) => { setReviewer(e.target.value); setSelectedId(null); }}><option value="all">全部审查员</option>{reviewers.map((id) => <option key={id} value={id}>{id}</option>)}</select></label>
          <label>主题<select aria-label="主题" value={topic} onChange={(e) => { setTopic(e.target.value); setSelectedId(null); }}><option value="all">全部主题</option>{topicNames.map((id) => <option key={id} value={id}>{id}</option>)}</select></label>
          <label>主审判断<select aria-label="主审判断" value={decision} onChange={(e) => { setDecision(e.target.value); setSelectedId(null); }}><option value="all">全部判断</option>{decisions.map((id) => <option key={id} value={id}>{id}</option>)}</select></label>
          <button className="review-reset" onClick={reset}>重置筛选</button><span className="review-scope-count" aria-live="polite">当前 {filtered.length} / {points.length} 条</span>
        </div>
        {visible("all-review-points") && <DataComponent id="all-review-points" queryId="review_points" kind="table" title={`${points.length}条意见的原排序与主审判断`} sourceRows={filtered} displayRows={filtered}>
          <DataTable label="全部独立审查意见，可搜索和查看详情" rows={filtered} columns={issueColumns} rowKey="point_id" selectedRowKey={selectedId} onRowSelect={(r) => setSelectedId(r.point_id)} rowActionLabel={(r) => `查看 ${r.point_id} ${r.title}`} />
        </DataComponent>}
      </>}
    </section>
    {selected && visible("selected-review-point") && <DataComponent id="selected-review-point" queryId="review_points" kind="narrative" title={`${selected.point_id} · ${selected.title}`} sourceRows={[selected]} displayRows={[selected]} variant="card">
      <div data-reviewed-rows className="review-detail">
        <p className="review-detail-meta">{selected.reviewer_id} · 原排序 {selected.rank} · {selected.evidence_status} · {selected.metrics_text}</p>
        <dl><EvidenceText label="原始意见">{selected.finding}</EvidenceText><EvidenceText label="对比赛的价值">{selected.competition_value}</EvidenceText>
          <EvidenceText label="建议">{selected.proposal}</EvidenceText><EvidenceText label="最小验证">{selected.minimum_test}</EvidenceText>
          <EvidenceText label="资源与提交次数">{selected.cost_and_quota}</EvidenceText><EvidenceText label="风险与依赖">{selected.risk_or_dependency}</EvidenceText>
          <EvidenceText label="主审判断">{`${selected.root_decision}：${selected.root_reason}`}</EvidenceText>
          <EvidenceText label="主审核实">{selected.root_verified_status || "尚未完成主审核实"}</EvidenceText></dl>
        <details><summary>审查员引用的来源</summary><ul>{(selected.evidence ?? []).map((p, i) => <li key={i}>{p.startsWith("https://") || p.startsWith("http://") ? <a href={p} target="_blank" rel="noreferrer">{p}</a> : <code>{p}</code>}</li>)}</ul></details>
      </div>
    </DataComponent>}
    {shownSchemes.length > 0 && visible("reviewed-schemes") && <DataComponent id="reviewed-schemes" queryId="selected_schemes" kind="table" title="每位审查员自行选中的Cell30方案" sourceRows={shownSchemes} displayRows={shownSchemes}>
      <DataTable label="审查员选中方案及理由" rows={shownSchemes} columns={selectionColumns} />
    </DataComponent>}
    {snapshot.disagreements && visible("review-disagreements") && <ReportSection id="review-disagreements" title="分歧与待核实条件" queryId="review_points" sourceRows={points} showHeading={false}>
      <RichNarrative id="review-disagreements:body" value={snapshot.disagreements} label="编辑分歧分析" />
    </ReportSection>}
    {reviewRows.length > 0 && visible("reviewer-assessments") && <ReportSection id="reviewer-assessments" title="十位审查员的整体判断" queryId="reviewer_summaries" sourceRows={reviewRows} showHeading={false}>
      <RichNarrative id="reviewer-assessments:heading" value="## 十位审查员的整体判断" label="编辑审查员总评标题" />
      <div className="reviewer-assessments" data-reviewed-rows>{reviewRows.map((r) => <details key={r.reviewer_id}><summary>{r.reviewer_id} · {r.selected_count}个方案 · 10条意见</summary><p>{r.overall_assessment}</p></details>)}</div>
    </ReportSection>}
    <RichNarrative id="report-method-boundary" value={snapshot.methodNote ?? "本报告只评价Cell30。审查对象覆盖GitHub方法目录、原文和官网实测；审查不会启动训练或提交。官网规则与用户设定的单文件目标分别记录，未知的课程最终评分条件不作假定。"} label="编辑评审边界" />
  </article>;
}
