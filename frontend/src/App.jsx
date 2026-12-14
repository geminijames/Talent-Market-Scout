import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import jsPDF from "jspdf";
import html2canvas from "html2canvas";
import { useState, useEffect, useRef } from "react";
import {
  LayoutDashboard,
  Search,
  FileText,
  Settings,
  Bell,
  ChevronDown,
  Plus,
  ArrowUpRight,
  BriefcaseBusiness,
  Users,
  Wallet,
  TrendingUp,
  MapPin,
  Sparkles,
  Menu,
  X,
  ArrowRight,
  CircleHelp,
  CheckCircle2,
  AlertCircle,
  ExternalLink,
} from "lucide-react";

import {
  AreaChart,
  Area,
  BarChart,
  Bar,
  PieChart,
  Pie,
  Cell,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
} from "recharts";

import {
  startResearch,
  resumeResearch,
} from "./services/api";

import "./App.css";


// --------------------------------------------------
// LIVE DASHBOARD ANALYTICS
// Metrics are calculated only from jobs in saved reports.
// --------------------------------------------------

const SKILL_TERMS = [
  "Python", "Java", "JavaScript", "TypeScript", "React", "Angular",
  "Vue", "Node.js", "FastAPI", "Flask", "Django", "SQL", "MySQL",
  "PostgreSQL", "MongoDB", "Redis", "AWS", "Azure", "GCP",
  "Docker", "Kubernetes", "Terraform", "Linux", "Git", "Jenkins",
  "CI/CD", "Machine Learning", "Deep Learning", "TensorFlow",
  "PyTorch", "LangChain", "REST API", "GraphQL", "HTML", "CSS",
  "C++", "C#", ".NET", "Go", "Rust", "Spark", "Databricks",
  "Power BI", "Tableau", "Excel", "Snowflake", "Airflow"
];

function getAllReportJobs(reports = []) {
  const unique = new Map();

  reports.forEach((report) => {
    (report.jobs || []).forEach((job, index) => {
      const stableId = job.id != null
        ? String(job.id)
        : `${job.url || ""}|${job.title || ""}|${job.company || ""}|${job.location || ""}`;

      if (!unique.has(stableId)) unique.set(stableId, job);
    });
  });

  return Array.from(unique.values());
}

const SKILL_ALIASES = {
  PostgreSQL: ["postgresql", "postgres"],
  "Node.js": ["node.js", "nodejs"],
  "CI/CD": ["ci/cd", "continuous integration", "continuous delivery"],
  "REST API": ["rest api", "restful api"],
  "Machine Learning": ["machine learning", "ml"],
  "Power BI": ["power bi", "powerbi"],
};

function getSkillFrequency(jobs = [], limit = 5) {
  return SKILL_TERMS.map((skill) => {
    const aliases = SKILL_ALIASES[skill] || [skill];
    const patterns = aliases.map((alias) => new RegExp(
      `(^|[^a-z0-9+#.])${alias.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")}([^a-z0-9+#.]|$)`,
      "i"
    ));
    const count = jobs.filter((job) => {
      const text = getJobText(job);
      return patterns.some((pattern) => pattern.test(text));
    }).length;
    return { name: skill, count };
  }).filter((item) => item.count > 0)
    .sort((a, b) => b.count - a.count)
    .slice(0, limit);
}

function getMonthlyJobCounts(jobs = [], limit = 12) {
  const counts = new Map();

  jobs.forEach((job) => {
    const rawDate = job.created || job.created_at || job.posted_at || job.date;
    if (!rawDate) return;

    const date = new Date(rawDate);
    if (Number.isNaN(date.getTime())) return;

    const key = `${date.getFullYear()}-${String(date.getMonth() + 1).padStart(2, "0")}`;
    counts.set(key, (counts.get(key) || 0) + 1);
  });

  const keys = Array.from(counts.keys()).sort();
  if (!keys.length) return [];

  // Include zero-count months between the first and last observed posting month.
  // This prevents the chart from visually skipping gaps in the retrieved data.
  const [firstYear, firstMonth] = keys[0].split("-").map(Number);
  const [lastYear, lastMonth] = keys[keys.length - 1].split("-").map(Number);
  const firstIndex = firstYear * 12 + firstMonth - 1;
  const lastIndex = lastYear * 12 + lastMonth - 1;
  const allMonths = [];

  for (let index = firstIndex; index <= lastIndex; index += 1) {
    const year = Math.floor(index / 12);
    const monthIndex = index % 12;
    const key = `${year}-${String(monthIndex + 1).padStart(2, "0")}`;
    const date = new Date(year, monthIndex, 1);
    allMonths.push({
      month: date.toLocaleDateString("en", { month: "short", year: "2-digit" }),
      jobs: counts.get(key) || 0,
    });
  }

  return allMonths.slice(-limit);
}

function getComparableMedianSalary(jobs = []) {
  const groups = new Map();

  jobs.forEach((job) => {
    const min = job.salary_min == null || job.salary_min === "" ? NaN : Number(job.salary_min);
    const max = job.salary_max == null || job.salary_max === "" ? NaN : Number(job.salary_max);
    if (!Number.isFinite(min) && !Number.isFinite(max)) return;

    const currency = job.currency || job.salary_currency || job.currency_code;
    const period = job.salary_period || job.salary_frequency || job.pay_period;

    // Do not compare salary amounts unless both currency and pay period are known.
    if (!currency || !period) return;

    const low = Number.isFinite(min) ? min : max;
    const high = Number.isFinite(max) ? max : min;
    const key = `${String(currency).toUpperCase()}|${String(period).toLowerCase()}`;
    if (!groups.has(key)) groups.set(key, { currency: String(currency).toUpperCase(), period, values: [] });
    groups.get(key).values.push((low + high) / 2);
  });

  if (groups.size !== 1) return null;

  const group = Array.from(groups.values())[0];
  if (!group.values.length) return null;

  const sorted = group.values.sort((a, b) => a - b);
  const middle = Math.floor(sorted.length / 2);
  const median = sorted.length % 2
    ? sorted[middle]
    : (sorted[middle - 1] + sorted[middle]) / 2;
  const quantile = (values, q) => {
    const position = (values.length - 1) * q;
    const base = Math.floor(position);
    const fraction = position - base;
    return values[base + 1] !== undefined
      ? values[base] + fraction * (values[base + 1] - values[base])
      : values[base];
  };

  return {
    value: median,
    q1: quantile(sorted, 0.25),
    q3: quantile(sorted, 0.75),
    currency: group.currency,
    period: group.period,
    count: group.values.length,
  };
}

function countDistinct(jobs, getter) {
  return new Set(
    jobs.map((job) => String(getter(job) || "").trim().toLowerCase()).filter(Boolean)
  ).size;
}

function getSalaryDisclosureCount(jobs = []) {
  return jobs.filter((job) => {
    const min = job.salary_min == null || job.salary_min === "" ? NaN : Number(job.salary_min);
    const max = job.salary_max == null || job.salary_max === "" ? NaN : Number(job.salary_max);
    return Number.isFinite(min) || Number.isFinite(max);
  }).length;
}

function downloadTextFile(filename, content, mimeType = "text/plain;charset=utf-8") {
  const blob = new Blob([content], { type: mimeType });
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = filename;
  document.body.appendChild(anchor);
  anchor.click();
  anchor.remove();
  URL.revokeObjectURL(url);
}

function getSafeReportName(report) {
  return `${report.role || "market-report"}-${report.location || "location"}`
    .replace(/[^a-z0-9]+/gi, "-")
    .replace(/^-|-$/g, "");
}

function getJobText(job = {}) {
  return [job.title, job.description, job.description_snippet, job.summary, job.skills, job.category]
    .flat()
    .filter(Boolean)
    .join(" ");
}

function jobMentionsSkill(job, skill) {
  const escaped = skill.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
  return new RegExp(`(^|[^a-z0-9+#.])${escaped}([^a-z0-9+#.]|$)`, "i").test(getJobText(job));
}

// --------------------------------------------------
// SIDEBAR
// --------------------------------------------------

function Sidebar({
  view,
  setView,
  mobileOpen,
  setMobileOpen,
}) {
  const navItems = [
    {
      id: "overview",
      label: "Overview",
      icon: LayoutDashboard,
    },
    {
      id: "research",
      label: "New research",
      icon: Search,
    },
    {
      id: "reports",
      label: "Market reports",
      icon: FileText,
    },
  ];

  return (
    <>
      {mobileOpen && (
        <div
          className="mobile-overlay"
          onClick={() => setMobileOpen(false)}
        />
      )}

      <aside
        className={`sidebar ${
          mobileOpen ? "sidebar-open" : ""
        }`}
      >
        <div className="brand">
          <div className="brand-icon">
            <Sparkles size={22} />
          </div>

          <div>
            <h2>
              Scout<span>.</span>
            </h2>
            <p>TALENT INTELLIGENCE</p>
          </div>

          <button
            className="mobile-close"
            onClick={() => setMobileOpen(false)}
            aria-label="Close navigation"
          >
            <X size={20} />
          </button>
        </div>

        <div className="workspace">
          <div className="workspace-avatar">J</div>

          <div className="workspace-info">
            <strong>My Workspace</strong>
            <span>Personal account</span>
          </div>

          <ChevronDown size={16} />
        </div>

        <div className="nav-label">WORKSPACE</div>

        <nav className="navigation">
          {navItems.map(({ id, label, icon: Icon }) => (
            <button
              key={id}
              className={`nav-item ${
                view === id ? "active" : ""
              }`}
              onClick={() => {
                setView(id);
                setMobileOpen(false);
              }}
            >
              <Icon size={19} />
              <span>{label}</span>

              {id === "research" && (
                <span className="nav-plus">
                  <Plus size={15} />
                </span>
              )}
            </button>
          ))}
        </nav>

        <div className="nav-label second-label">
          PREFERENCES
        </div>

        <nav className="navigation">
          <button
            className={`nav-item ${
              view === "settings" ? "active" : ""
            }`}
            onClick={() => {
              setView("settings");
              setMobileOpen(false);
            }}
          >
            <Settings size={19} />
            <span>Settings</span>
          </button>

          <button
            className="nav-item"
            onClick={() =>
              window.open(
                "https://developer.adzuna.com/",
                "_blank"
              )
            }
          >
            <CircleHelp size={19} />
            <span>Help & support</span>
          </button>
        </nav>

        <div className="sidebar-bottom">
          <div className="upgrade-card">
            <div className="upgrade-icon">
              <Sparkles size={18} />
            </div>

            <strong>Talent insights, simplified.</strong>

            <p>
              Turn hiring questions into market intelligence.
            </p>
          </div>

          <div className="profile">
            <div className="profile-avatar">G</div>

            <div className="profile-info">
              <strong>Gemini G</strong>
              <span>Research workspace</span>
            </div>

            <ChevronDown size={16} />
          </div>
        </div>
      </aside>
    </>
  );
}


// --------------------------------------------------
// HEADER
// --------------------------------------------------

function Header({
  title,
  subtitle,
  setMobileOpen,
  backendStatus,
}) {
  return (
    <header className="topbar">
      <div className="page-heading">
        <button
          className="mobile-menu"
          onClick={() => setMobileOpen(true)}
          aria-label="Open navigation"
        >
          <Menu size={22} />
        </button>

        <div>
          <h1>{title}</h1>
          <p>{subtitle}</p>
        </div>
      </div>

      <div className="topbar-actions">
        <span className="system-status">
          <span
            style={{
              background:
                backendStatus === "connected"
                  ? "#16a36a"
                  : backendStatus === "disconnected"
                  ? "#e05252"
                  : "#e5a000",
            }}
          />

          {backendStatus === "connected"
            ? "Agent system ready"
            : backendStatus === "disconnected"
            ? "Backend unavailable"
            : "Checking agent..."}
        </span>

        <button
          className="icon-button"
          aria-label="Notifications"
        >
          <Bell size={19} />
          <i />
        </button>

        <div className="top-avatar">G</div>
      </div>
    </header>
  );
}


// --------------------------------------------------
// STAT CARD
// --------------------------------------------------

function StatCard({
  icon: Icon,
  label,
  value,
  change,
  description,
  color,
}) {
  return (
    <div className="stat-card">
      <div className="stat-top">
        <div className={`stat-icon ${color}`}>
          <Icon size={20} />
        </div>

        <span className="stat-change">
          <ArrowUpRight size={14} />
          {change}
        </span>
      </div>

      <p className="stat-label">{label}</p>
      <h2>{value}</h2>
      <p className="stat-description">{description}</p>
    </div>
  );
}


// --------------------------------------------------
// OVERVIEW DASHBOARD
// --------------------------------------------------

function Overview({ setView, reports }) {
  const [period, setPeriod] = useState("12");
  const [selectedSkill, setSelectedSkill] = useState("");
  const jobs = getAllReportJobs(reports);
  const employers = countDistinct(jobs, (job) => job.company);
  const skills = getSkillFrequency(jobs);
  const monthlyData = getMonthlyJobCounts(jobs, Number(period));
  const salary = getComparableMedianSalary(jobs);
  const skillCount = getSkillFrequency(jobs, SKILL_TERMS.length).length;
  const salaryDisclosed = getSalaryDisclosureCount(jobs);
  const hasJobs = jobs.length > 0;
  const salaryDisclosurePercent = jobs.length ? Math.round((salaryDisclosed / jobs.length) * 100) : 0;
  const filteredSkillJobs = selectedSkill ? jobs.filter((job) => jobMentionsSkill(job, selectedSkill)) : [];
  const dateRange = monthlyData.length
    ? `${monthlyData[0].month} – ${monthlyData[monthlyData.length - 1].month}`
    : "No usable posting dates";

  const salaryLabel = salary
    ? `${salary.currency} ${salary.value.toLocaleString(undefined, { maximumFractionDigits: 0 })}`
    : "Insufficient data";

  return (
    <>
      <div className="welcome-row dashboard-welcome">
        <div>
          <div className="eyebrow"><Sparkles size={14} /> TALENT MARKET INTELLIGENCE</div>
          <h2>Discover the talent market.</h2>
          <p>Explore insights calculated from the job listings retrieved by your completed research.</p>
        </div>
        <button className="primary-button" onClick={() => setView("research")}>
          <Plus size={18} /> New market research
        </button>
      </div>

      <div className="demo-notice">
        <Sparkles size={16} />
        <span>
          Dashboard metrics use unique job listings from your saved research reports.
          {hasJobs ? ` ${jobs.length} unique listings currently included across ${reports.length} reports.` : " Complete a research report to populate live insights."}
        </span>
      </div>

      <div className="stats-grid">
        <StatCard icon={BriefcaseBusiness} label="Jobs discovered" value={jobs.length.toLocaleString()} change="Live" description="Unique listings across saved reports" color="purple" />
        <StatCard icon={Wallet} label="Median salary" value={salaryLabel} change={salary ? "Comparable" : "Unavailable"} description={salary ? `Middle 50%: ${salary.currency} ${salary.q1.toLocaleString(undefined, { maximumFractionDigits: 0 })}–${salary.q3.toLocaleString(undefined, { maximumFractionDigits: 0 })} · ${salary.period} · ${salary.count} listings` : "Requires consistent currency and pay-period data"} color="blue" />
        <StatCard icon={Users} label="Active employers" value={employers.toLocaleString()} change="Live" description="Unique employer names in retrieved listings" color="orange" />
        <StatCard icon={TrendingUp} label="Skills identified" value={skillCount.toLocaleString()} change="From listings" description="Distinct skills found in available job text" color="green" />
      </div>

      <div className="dashboard-evidence-strip">
        <div><span>Salary disclosed</span><strong>{hasJobs ? `${salaryDisclosurePercent}%` : "—"}</strong><small>{salaryDisclosed} of {jobs.length} listings</small></div>
        <div><span>Posting-date coverage</span><strong>{hasJobs ? `${Math.round((jobs.filter((job) => job.created || job.created_at || job.posted_at || job.date).length / jobs.length) * 100)}%` : "—"}</strong><small>Listings with a date field</small></div>
        <div><span>Research reports</span><strong>{reports.length}</strong><small>Saved in this browser</small></div>
        <div><span>Trend date range</span><strong>{dateRange}</strong><small>Based on available posting dates</small></div>
      </div>

      <div className="analytics-grid">
        <section className="panel demand-panel interactive-panel">
          <div className="panel-heading">
            <div><h3>Hiring demand overview</h3><p>Actual retrieved listings grouped by reported posting month · {dateRange}</p></div>
            <label className="period-select-label">
              <span className="sr-only">Trend period</span>
              <select className="period-select" value={period} onChange={(event) => setPeriod(event.target.value)} disabled={!monthlyData.length}>
                <option value="3">Last 3 months</option>
                <option value="6">Last 6 months</option>
                <option value="12">Last 12 months</option>
              </select>
              <ChevronDown size={14} />
            </label>
          </div>
          {monthlyData.length ? (
            <>
              <div className="chart-legend"><span /> Retrieved job postings <small>· observed counts only, not a forecast</small></div>
              <div className="chart-wrap">
                <ResponsiveContainer width="100%" height="100%">
                  <AreaChart data={monthlyData} margin={{ top: 8, right: 10, left: -18, bottom: 0 }}>
                    <defs><linearGradient id="jobGradient" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stopColor="#7663e8" stopOpacity={0.24} /><stop offset="100%" stopColor="#7663e8" stopOpacity={0.015} /></linearGradient></defs>
                    <CartesianGrid strokeDasharray="3 3" vertical={false} stroke="#edf0f5" />
                    <XAxis dataKey="month" axisLine={false} tickLine={false} tick={{ fill: "#9299aa", fontSize: 11 }} />
                    <YAxis allowDecimals={false} axisLine={false} tickLine={false} tick={{ fill: "#9299aa", fontSize: 11 }} />
                    <Tooltip contentStyle={{ borderRadius: 12, border: "1px solid #edf0f5", boxShadow: "0 12px 32px #25243b14" }} />
                    <Area type="stepAfter" dataKey="jobs" name="Job postings" stroke="#7663e8" strokeWidth={2.5} fill="url(#jobGradient)" activeDot={{ r: 5, strokeWidth: 0 }} isAnimationActive={false} />
                  </AreaChart>
                </ResponsiveContainer>
              </div>
            </>
          ) : (
            <div className="dashboard-no-data"><strong>{hasJobs ? "Posting dates are unavailable" : "No live hiring data yet"}</strong><p>{hasJobs ? "The retrieved listings do not contain usable posting dates, so a monthly trend cannot be calculated." : "Complete market research to see job-posting trends from retrieved listings."}</p></div>
          )}
        </section>

        <section className="panel skills-panel interactive-panel">
          <div className="panel-heading"><div><h3>Top requested skills</h3><p>Counted once per listing · select a skill to inspect jobs</p></div></div>
          {skills.length ? (
            <div className="skills-list">
              {skills.map((skill, index) => {
                const percent = jobs.length ? Math.round((skill.count / jobs.length) * 100) : 0;
                return (
                  <button type="button" className={`skill-row skill-row-button ${selectedSkill === skill.name ? "selected" : ""}`} key={skill.name} onClick={() => setSelectedSkill(selectedSkill === skill.name ? "" : skill.name)} aria-pressed={selectedSkill === skill.name}>
                    <span className="skill-meta"><span className="skill-rank">{String(index + 1).padStart(2, "0")}</span><strong>{skill.name}</strong><span className="skill-count">{skill.count} listings · {percent}%</span></span>
                    <span className="skill-track"><span style={{ width: `${percent}%` }} /></span>
                  </button>
                );
              })}
            </div>
          ) : (
            <div className="dashboard-no-data compact"><strong>Skill data unavailable</strong><p>Retrieved listings do not contain enough description or skills text to calculate skill frequency.</p></div>
          )}
          <button className="text-link skills-explore-link" onClick={() => setView("reports")}>Explore market reports <ArrowRight size={16} /></button>
        </section>
      </div>

      {selectedSkill && (
        <section className="panel skill-evidence-panel">
          <div className="panel-heading"><div><h3>{selectedSkill} · supporting listings</h3><p>{filteredSkillJobs.length} unique listings mention this skill in available text.</p></div><button className="secondary-button compact-button" onClick={() => setSelectedSkill("")}>Clear filter <X size={14} /></button></div>
          <div className="skill-evidence-list">
            {filteredSkillJobs.slice(0, 6).map((job, index) => (
              <article className="skill-evidence-item" key={job.id ?? job.url ?? index}>
                <div><strong>{job.title || "Untitled position"}</strong><span>{job.company || "Employer not specified"} · {job.location || "Location not specified"}</span></div>
                {job.url ? <a href={job.url} target="_blank" rel="noreferrer">View job <ExternalLink size={13} /></a> : <span className="job-unavailable">Link unavailable</span>}
              </article>
            ))}
          </div>
        </section>
      )}

      <section className="panel recent-panel">
        <div className="panel-heading"><div><h3>Recent market research</h3><p>Your latest completed talent market explorations</p></div><button className="text-link" onClick={() => setView("reports")}>View all <ArrowRight size={16} /></button></div>
        {reports.length === 0 ? (
          <div className="empty-state"><div className="empty-icon"><Search size={23} /></div><strong>No research reports yet</strong><p>Your completed market research will appear here.</p><button className="secondary-button" onClick={() => setView("research")}>Start your first research <ArrowRight size={16} /></button></div>
        ) : (
          <div className="report-history-list">{reports.slice(0, 3).map((report, index) => (
            <div className="history-item" key={report.thread_id || `${report.role}-${report.location}-${index}`}>
              <div className="history-icon"><FileText size={19} /></div>
              <div className="history-item-main"><strong>{report.role} – {report.location}</strong><p>{report.total_jobs ?? report.jobs?.length ?? 0} jobs retrieved</p><small>{report.created_at ? new Date(report.created_at).toLocaleString() : "Saved report"}</small></div>
              <span className="history-status">Completed</span>
            </div>
          ))}</div>
        )}
      </section>
      <footer className="dashboard-footer"><span>Scout Talent Intelligence</span><span>Built for evidence-backed hiring decisions</span></footer>
    </>
  );
}

// --------------------------------------------------
// RESEARCH PAGE
// --------------------------------------------------

// --------------------------------------------------
// LIVE MARKET ANALYTICS
// All chart values are calculated from retrieved jobs.
// --------------------------------------------------

function countTopValues(items, limit = 6) {
  const counts = {};

  items.forEach((item) => {
    const value = String(item || "").trim();

    if (!value) return;

    counts[value] = (counts[value] || 0) + 1;
  });

  return Object.entries(counts)
    .map(([name, count]) => ({ name, count }))
    .sort((a, b) => b.count - a.count)
    .slice(0, limit);
}

function getExperienceLevel(title = "") {
  const text = title.toLowerCase();

  if (/\b(intern|internship|trainee)\b/.test(text)) {
    return "Intern / Trainee";
  }

  if (/\b(fresher|entry.level|junior|graduate)\b/.test(text)) {
    return "Entry level";
  }

  if (/\b(lead|principal|staff|architect|director|head)\b/.test(text)) {
    return "Lead / Principal";
  }

  if (/\b(senior|sr\.?|manager)\b/.test(text)) {
    return "Senior";
  }

  if (/\b(mid.level|intermediate)\b/.test(text)) {
    return "Mid level";
  }

  return "Not specified";
}

function MarketAnalytics({ jobs = [] }) {
  const companyData = countTopValues(
    jobs.map((job) => job.company || "Not specified")
  );

  const locationData = countTopValues(
    jobs.map((job) => job.location || "Not specified")
  );

  const experienceCounts = {};

  jobs.forEach((job) => {
    const level = getExperienceLevel(job.title || "");
    experienceCounts[level] = (experienceCounts[level] || 0) + 1;
  });

  const experienceData = Object.entries(experienceCounts).map(
    ([name, count]) => ({ name, count })
  );

  const salaryAvailable = jobs.filter((job) => {
    const min = job.salary_min == null || job.salary_min === "" ? NaN : Number(job.salary_min);
    const max = job.salary_max == null || job.salary_max === "" ? NaN : Number(job.salary_max);

    return (
      (job.salary_min != null && Number.isFinite(min)) ||
      (job.salary_max != null && Number.isFinite(max))
    );
  }).length;

  const salaryData = [
    { name: "Salary disclosed", value: salaryAvailable },
    { name: "Not disclosed", value: jobs.length - salaryAvailable },
  ];

  if (!jobs.length) return null;

  return (
    <section className="market-analytics">
      <div className="analytics-section-heading">
        <div>
          <h3>Market analytics</h3>
          <p>
            Insights calculated from {jobs.length} matching job listings.
          </p>
        </div>
        <span className="analytics-live-label">
          <span /> Live dataset
        </span>
      </div>

      <div className="market-analytics-grid">

        <article className="panel analytics-card">
          <div className="analytics-card-heading">
            <h4>Top hiring companies</h4>
            <p>Listings by employer</p>
          </div>

          {companyData.length ? (
            <div className="analytics-chart">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart
                  data={companyData}
                  layout="vertical"
                  margin={{ top: 5, right: 18, left: 12, bottom: 5 }}
                >
                  <CartesianGrid strokeDasharray="3 3" horizontal={false} />
                  <XAxis type="number" allowDecimals={false} />
                  <YAxis
                    type="category"
                    dataKey="name"
                    width={105}
                    tick={{ fontSize: 11 }}
                  />
                  <Tooltip />
                  <Bar
                    dataKey="count"
                    name="Job listings"
                    fill="#7059df"
                    radius={[0, 6, 6, 0]}
                  />
                </BarChart>
              </ResponsiveContainer>
            </div>
          ) : (
            <p className="analytics-empty">Company data unavailable.</p>
          )}
        </article>

        <article className="panel analytics-card">
          <div className="analytics-card-heading">
            <h4>Location distribution</h4>
            <p>Listings by job location</p>
          </div>

          {locationData.length ? (
            <div className="analytics-chart">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart
                  data={locationData}
                  margin={{ top: 10, right: 10, left: -18, bottom: 35 }}
                >
                  <CartesianGrid strokeDasharray="3 3" vertical={false} />
                  <XAxis
                    dataKey="name"
                    interval={0}
                    angle={-20}
                    textAnchor="end"
                    tick={{ fontSize: 10 }}
                  />
                  <YAxis allowDecimals={false} />
                  <Tooltip />
                  <Bar
                    dataKey="count"
                    name="Job listings"
                    fill="#3996d8"
                    radius={[6, 6, 0, 0]}
                  />
                </BarChart>
              </ResponsiveContainer>
            </div>
          ) : (
            <p className="analytics-empty">Location data unavailable.</p>
          )}
        </article>

        <article className="panel analytics-card">
          <div className="analytics-card-heading">
            <h4>Experience level</h4>
            <p>Estimated from job titles, not employer-confirmed</p>
          </div>

          <div className="analytics-chart">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart
                data={experienceData}
                margin={{ top: 10, right: 12, left: -18, bottom: 35 }}
              >
                <CartesianGrid strokeDasharray="3 3" vertical={false} />
                <XAxis
                  dataKey="name"
                  interval={0}
                  angle={-20}
                  textAnchor="end"
                  tick={{ fontSize: 10 }}
                />
                <YAxis allowDecimals={false} />
                <Tooltip />
                <Bar
                  dataKey="count"
                  name="Job listings"
                  fill="#23a88a"
                  radius={[6, 6, 0, 0]}
                />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </article>

        <article className="panel analytics-card">
          <div className="analytics-card-heading">
            <h4>Salary transparency</h4>
            <p>Listings with salary information</p>
          </div>

          <div className="salary-chart-layout">
            <div className="salary-donut">
              <ResponsiveContainer width="100%" height="100%">
                <PieChart>
                  <Pie
                    data={salaryData}
                    dataKey="value"
                    nameKey="name"
                    cx="50%"
                    cy="50%"
                    innerRadius={48}
                    outerRadius={76}
                    paddingAngle={3}
                  >
                    <Cell fill="#7059df" />
                    <Cell fill="#e7e4ef" />
                  </Pie>
                  <Tooltip />
                </PieChart>
              </ResponsiveContainer>
              <div className="salary-donut-center">
                <strong>{jobs.length}</strong>
                <span>Jobs</span>
              </div>
            </div>

            <div className="salary-legend">
              {salaryData.map((item, index) => (
                <div key={item.name}>
                  <span
                    className={`salary-dot salary-dot-${index}`}
                  />
                  <span>{item.name}</span>
                  <strong>{item.value}</strong>
                </div>
              ))}
            </div>
          </div>

          <p className="analytics-footnote">
            Salary values are not combined because listings may use
            different currencies or salary periods.
          </p>
        </article>

      </div>
    </section>
  );
}

function Research({ setView, onReportComplete }) {
  const [form, setForm] = useState({
    role: "",
    location: "",
    experience: "",
    workMode: "Any",
    employment: "Full-time",
    currency: "INR",
  });

  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [result, setResult] = useState(null);
  const reportRef = useRef(null);
  const [threadId, setThreadId] = useState(null);

  const [answers, setAnswers] = useState({
    role: "",
    location: "",
  });

  const update = (key, value) => {
    setForm((old) => ({
      ...old,
      [key]: value,
    }));
  };

  const updateAnswer = (key, value) => {
    setAnswers((old) => ({
      ...old,
      [key]: value,
    }));
  };

  // ----------------------------------------------
  // PROCESS API RESPONSE
  // ----------------------------------------------

  function handleResponse(data) {
    if (data.status === "awaiting_clarification") {
      setThreadId(data.thread_id);

      setAnswers({
        role: form.role,
        location: form.location,
      });

      setResult(data);
      return;
    }

    if (data.status === "completed") {
      setResult(data);
      setThreadId(null);

      onReportComplete?.(data);

      return;
    }

    setError(
      "Unexpected response received from the research agent."
    );
  }

  // ----------------------------------------------
  // START RESEARCH
  // ----------------------------------------------

  async function submit(event) {
    event.preventDefault();

    setLoading(true);
    setError("");
    setResult(null);
    setThreadId(null);

    try {
      const data = await startResearch({
        role: form.role.trim(),
        location: form.location.trim(),
        experience: form.experience || null,
        work_mode: form.workMode,
        employment_type: form.employment,
      });

      handleResponse(data);
    } catch (err) {
      setError(
        err.response?.data?.detail ||
        err.message ||
        "Unable to start market research."
      );
    } finally {
      setLoading(false);
    }
  }

  // ----------------------------------------------
  // RESUME HUMAN-IN-THE-LOOP
  // ----------------------------------------------

  async function submitClarification(event) {
    event.preventDefault();

    if (!threadId) {
      setError("Research session not found. Start again.");
      return;
    }

    setLoading(true);
    setError("");

    try {
      const data = await resumeResearch(threadId, {
        role: answers.role.trim(),
        location: answers.location.trim(),
      });

      setForm((old) => ({
        ...old,
        role: answers.role,
        location: answers.location,
      }));

      handleResponse(data);
    } catch (err) {
      setError(
        err.response?.data?.detail ||
        err.message ||
        "Unable to resume the research agent."
      );
    } finally {
      setLoading(false);
    }
  }

  // ----------------------------------------------
  // RESET RESEARCH
  // ----------------------------------------------
  
  function downloadResearchJSON() {
    if (!result) return;
    downloadTextFile(`Talent-Market-Report-${getSafeReportName(result)}.json`, JSON.stringify(result, null, 2), "application/json;charset=utf-8");
  }

  function downloadResearchMarkdown() {
    if (!result) return;
    const markdown = typeof result.analysis === "string" ? result.analysis : `# ${result.role || "Talent Market Report"} — ${result.location || "Location"}\n\n${JSON.stringify(result.report || {}, null, 2)}`;
    downloadTextFile(`Talent-Market-Report-${getSafeReportName(result)}.md`, markdown, "text/markdown;charset=utf-8");
  }

  async function downloadReportPDF() {
    const reportElement = reportRef.current;

    if (!reportElement) {
      setError("Report is not available for download.");
      return;
    }

    try {
      setError("");

      const canvas = await html2canvas(reportElement, {
        scale: 2,
        useCORS: true,
        backgroundColor: "#ffffff",
        logging: false,
      });

      const pdf = new jsPDF("p", "mm", "a4");

      const pageWidth = pdf.internal.pageSize.getWidth();
      const pageHeight = pdf.internal.pageSize.getHeight();
      const margin = 12;
      const contentWidth = pageWidth - margin * 2;
      const contentHeight = pageHeight - margin * 2;

      const imageHeight =
        (canvas.height * contentWidth) / canvas.width;

      const pageCanvasHeight =
        (contentHeight * canvas.width) / contentWidth;

      let sourceY = 0;
      let pageNumber = 0;

      while (sourceY < canvas.height) {
        const sliceHeight = Math.min(
          pageCanvasHeight,
          canvas.height - sourceY
        );

        const pageCanvas = document.createElement("canvas");
        pageCanvas.width = canvas.width;
        pageCanvas.height = sliceHeight;

        const context = pageCanvas.getContext("2d");

        context.fillStyle = "#ffffff";
        context.fillRect(0, 0, pageCanvas.width, pageCanvas.height);

        context.drawImage(
          canvas,
          0,
          sourceY,
          canvas.width,
          sliceHeight,
          0,
          0,
          canvas.width,
          sliceHeight
        );

        if (pageNumber > 0) {
          pdf.addPage();
        }

        const pageImage = pageCanvas.toDataURL("image/png");

        const renderedHeight =
          (sliceHeight * contentWidth) / canvas.width;

        pdf.addImage(
          pageImage,
          "PNG",
          margin,
          margin,
          contentWidth,
          renderedHeight
        );

        sourceY += sliceHeight;
        pageNumber++;
      }

      // Preserve clickable links in the PDF after rendering the report as images.
      const reportBounds = reportElement.getBoundingClientRect();
      const scaleX = canvas.width / reportBounds.width;
      const scaleY = canvas.height / reportBounds.height;
      const mmPerCanvasPixel = contentWidth / canvas.width;
      const reportLinks = Array.from(reportElement.querySelectorAll("a[href]"));

      reportLinks.forEach((anchor) => {
        const href = anchor.href;
        if (!/^https?:\/\//i.test(href)) return;

        const bounds = anchor.getBoundingClientRect();
        const leftPx = (bounds.left - reportBounds.left) * scaleX;
        const topPx = (bounds.top - reportBounds.top) * scaleY;
        const widthPx = bounds.width * scaleX;
        const heightPx = bounds.height * scaleY;

        if (widthPx <= 0 || heightPx <= 0 || topPx < 0 || topPx >= canvas.height) return;

        const pageIndex = Math.floor(topPx / pageCanvasHeight);
        const pageTopPx = topPx - pageIndex * pageCanvasHeight;
        const visibleHeightPx = Math.min(heightPx, pageCanvasHeight - pageTopPx);

        pdf.setPage(pageIndex + 1);
        pdf.link(
          margin + leftPx * mmPerCanvasPixel,
          margin + pageTopPx * mmPerCanvasPixel,
          widthPx * mmPerCanvasPixel,
          visibleHeightPx * mmPerCanvasPixel,
          { url: href }
        );
      });

      const safeRole = (result?.role || "market-research")
        .replace(/[^a-z0-9]+/gi, "-")
        .replace(/^-|-$/g, "");

      const safeLocation = (result?.location || "location")
        .replace(/[^a-z0-9]+/gi, "-")
        .replace(/^-|-$/g, "");

      pdf.save(`Talent-Market-Report-${safeRole}-${safeLocation}.pdf`);
    } catch (err) {
      console.error("PDF export failed:", err);
      setError("Unable to generate PDF. Please try again.");
    }
  }

  function resetResearch() {
    setResult(null);
    setThreadId(null);
    setError("");

    setForm({
      role: "",
      location: "",
      experience: "",
      workMode: "Any",
      employment: "Full-time",
      currency: "INR",
    });
  }

  const isClarification =
    result?.status === "awaiting_clarification";

  const isCompleted =
    result?.status === "completed";

  return (
    <div className="research-page">

      <div className="welcome-row">
        <div>
          <div className="eyebrow">
            <Sparkles size={14} />
            NEW RESEARCH
          </div>

          <h2>Explore a talent market.</h2>

          <p>
            Tell us who you're hiring. Our AI agent will
            research the market and build an evidence-backed brief.
          </p>
        </div>
      </div>

      {!result && (
        <div className="research-layout">

          <form
            className="panel research-form"
            onSubmit={submit}
          >
            <div className="form-heading">
              <div className="form-heading-icon">
                <Search size={20} />
              </div>

              <div>
                <h3>Hiring requirements</h3>
                <p>
                  Enter the details of the role you're recruiting for.
                </p>
              </div>
            </div>

            <label>Job title</label>

            <input
              placeholder="e.g. Python Developer"
              value={form.role}
              onChange={(e) =>
                update("role", e.target.value)
              }
              disabled={loading}
            />

            <label>Location</label>

            <div className="input-with-icon">
              <MapPin size={17} />

              <input
                placeholder="e.g. Bangalore, India"
                value={form.location}
                onChange={(e) =>
                  update("location", e.target.value)
                }
                disabled={loading}
              />
            </div>

            <div className="form-two-columns">
              <div>
                <label>Experience level</label>

                <select
                  value={form.experience}
                  onChange={(e) =>
                    update("experience", e.target.value)
                  }
                  disabled={loading}
                >
                  <option value="">Select experience</option>
                  <option>Entry level (0–1 years)</option>
                  <option>Junior (1–3 years)</option>
                  <option>Mid-level (3–5 years)</option>
                  <option>Senior (5–8 years)</option>
                  <option>Lead (8+ years)</option>
                </select>
              </div>

              <div>
                <label>Work mode</label>

                <select
                  value={form.workMode}
                  onChange={(e) =>
                    update("workMode", e.target.value)
                  }
                  disabled={loading}
                >
                  <option>Any</option>
                  <option>On-site</option>
                  <option>Remote</option>
                  <option>Hybrid</option>
                </select>
              </div>
            </div>

            <div className="form-two-columns">
              <div>
                <label>Employment type</label>

                <select
                  value={form.employment}
                  onChange={(e) =>
                    update("employment", e.target.value)
                  }
                  disabled={loading}
                >
                  <option>Full-time</option>
                  <option>Part-time</option>
                  <option>Contract</option>
                  <option>Internship</option>
                </select>
              </div>

              <div>
                <label>Salary currency</label>

                <select
                  value={form.currency}
                  onChange={(e) =>
                    update("currency", e.target.value)
                  }
                  disabled={loading}
                >
                  <option value="INR">INR – Indian Rupee</option>
                  <option value="USD">USD – US Dollar</option>
                  <option value="GBP">GBP – British Pound</option>
                  <option value="EUR">EUR – Euro</option>
                </select>
              </div>
            </div>

            <div className="form-note">
              <Sparkles size={16} />

              <span>
                Our AI agent can ask clarification questions
                if your requirements are incomplete.
              </span>
            </div>

            {error && (
              <div className="error-message">
                <AlertCircle size={16} />
                {error}
              </div>
            )}

            <div className="form-actions">
              <button
                type="button"
                className="secondary-button"
                onClick={() => setView("overview")}
                disabled={loading}
              >
                Cancel
              </button>

              <button
                type="submit"
                className="primary-button"
                disabled={loading}
              >
                {loading ? (
                  <>
                    <span className="loading-spinner" />
                    Starting research...
                  </>
                ) : (
                  <>
                    Start market research
                    <ArrowRight size={17} />
                  </>
                )}
              </button>
            </div>
          </form>

          <aside className="research-aside">
            <div className="aside-illustration">
              <Sparkles size={35} />
            </div>

            <h3>
              Smarter hiring starts with market intelligence.
            </h3>

            <p>
              Your research agent gathers job postings and
              analyzes the market across three dimensions.
            </p>

            <div className="aside-feature">
              <BriefcaseBusiness size={18} />
              <div>
                <strong>Demand & volume</strong>
                <span>Job availability and top employers</span>
              </div>
            </div>

            <div className="aside-feature">
              <Wallet size={18} />
              <div>
                <strong>Compensation</strong>
                <span>Salary ranges and pay transparency</span>
              </div>
            </div>

            <div className="aside-feature">
              <TrendingUp size={18} />
              <div>
                <strong>Skills intelligence</strong>
                <span>Most requested technical skills</span>
              </div>
            </div>
          </aside>
        </div>
      )}

      {/* ------------------------------------------ */}
      {/* AGENT LOADING STATE                       */}
      {/* ------------------------------------------ */}

      {loading && (
        <section className="panel agent-loading">
          <div className="loading-spinner large" />

          <h3>Your AI research agent is working</h3>

          <p>
            Gathering job postings, analyzing hiring demand
            and preparing market intelligence.
          </p>

          <div className="agent-steps">
            <span><CheckCircle2 size={15} /> Understanding requirements</span>
            <span><Sparkles size={15} /> Researching the talent market</span>
            <span><TrendingUp size={15} /> Generating market insights</span>
          </div>
        </section>
      )}

      {/* ------------------------------------------ */}
      {/* CLARIFICATION STATE                       */}
      {/* ------------------------------------------ */}

      
      {isClarification && (
        <section className="panel clarification-panel">
          <div className="form-heading">
            <div className="form-heading-icon">
              <Sparkles size={20} />
            </div>

            <div>
              <h3>Additional information needed</h3>
              <p>
                {result.question ||
                  "Please provide more details about your hiring requirements."}
              </p>
            </div>
          </div>

          <form onSubmit={submitClarification}>
            <label>Specific job title</label>

            <input
              required
              placeholder="e.g. Python Developer, Data Engineer, Java Developer"
              value={answers.role}
              onChange={(e) =>
                updateAnswer("role", e.target.value)
              }
              disabled={loading}
            />

            <label>Location</label>

            <input
              required
              placeholder="e.g. Bangalore, India"
              value={answers.location}
              onChange={(e) =>
                updateAnswer("location", e.target.value)
              }
              disabled={loading}
            />

            <div className="form-note">
              <Sparkles size={16} />
              <span>
                Specify the exact job specialization so the AI
                agent can find more relevant job listings.
              </span>
            </div>

            {error && (
              <div className="error-message">
                <AlertCircle size={16} />
                {error}
              </div>
            )}

            <div className="form-actions">
              <button
                type="button"
                className="secondary-button"
                onClick={resetResearch}
                disabled={loading}
              >
                Cancel research
              </button>

              <button
                type="submit"
                className="primary-button"
                disabled={loading || !answers.role.trim() || !answers.location.trim()}
              >
                {loading ? "Resuming agent..." : "Submit and resume research"}
                <ArrowRight size={17} />
              </button>
            </div>
          </form>
        </section>
      )}


      {/* ------------------------------------------ */}
      {/* COMPLETED RESEARCH REPORT                 */}
      {/* ------------------------------------------ */}

      {isCompleted && (
        <section className="panel research-result">

          <div className="result-success">
            <CheckCircle2 size={19} />
            Research completed successfully
          </div>

          <div className="form-heading">
            <div className="form-heading-icon">
              <TrendingUp size={20} />
            </div>

            <div>
              <h3>Market research completed</h3>

              <p>
                {result.role} · {result.location}
              </p>
            </div>
          </div>

          <div className="stats-grid">
            <StatCard
              icon={BriefcaseBusiness}
              label="Jobs retrieved"
              value={result.total_jobs ?? 0}
              change="Live API"
              description="Retrieved job listings"
              color="purple"
            />

            <StatCard
              icon={MapPin}
              label="Research location"
              value={result.location || "N/A"}
              change="Target"
              description="Selected market"
              color="blue"
            />
          </div>

          {/* Live analytics calculated from this research result */}
          <MarketAnalytics jobs={result.jobs || []} />

          <div className="panel-heading report-heading-row">
            <div>
              <h3>Market intelligence report</h3>
              <p>Analysis generated from retrieved job postings</p>
            </div>

            <div className="report-export-actions">
              <button type="button" className="secondary-button" onClick={downloadResearchJSON}>JSON</button>
              <button type="button" className="secondary-button" onClick={downloadResearchMarkdown}>Markdown</button>
              <button type="button" className="primary-button" onClick={downloadReportPDF}><FileText size={17} /> Download PDF</button>
            </div>
          </div>

          <StructuredBrief report={result} />
          <div className="report-content" ref={reportRef}>
            <ReactMarkdown remarkPlugins={[remarkGfm]}>
              {typeof result.analysis === "string"
                ? result.analysis
                : JSON.stringify(result.report, null, 2)}
            </ReactMarkdown>
          </div>

          <div className="jobs-list">
            {(result.jobs || []).map((job, index) => (
              <article
                className="job-card"
                key={job.id ?? index}
              >
                <div className="job-card-top">
                  <div className="job-company-icon">
                    <BriefcaseBusiness size={20} />
                  </div>
                  <span className="job-live-badge">
                    Live listing
                  </span>
                </div>

                <h4>{job.title || "Untitled position"}</h4>

                <p className="job-company">
                  {job.company || "Company not specified"}
                </p>

                <div className="job-details">
                  <span>
                    <MapPin size={15} />
                    {job.location || result.location}
                  </span>

                  {job.salary_min != null && (
                    <span>
                      <Wallet size={15} />
                      {job.salary_min.toLocaleString()}
                      {job.salary_max != null &&
                        ` – ${job.salary_max.toLocaleString()}`}
                      {" "}{job.currency || form.currency}
                    </span>
                  )}
                </div>

                <div className="job-card-footer">
                  <span className="job-source-label">
                    Job opportunity
                  </span>

                  {job.url ? (
                    <a
                      href={job.url}
                      target="_blank"
                      rel="noreferrer"
                      className="job-view-button"
                    >
                      View job
                      <ExternalLink size={15} />
                    </a>
                  ) : (
                    <span className="job-unavailable">
                      Link unavailable
                    </span>
                  )}
                </div>
              </article>
            ))}

          </div>

          {(!result.jobs || result.jobs.length === 0) && (
            <div className="empty-state">
              <Search size={25} />
              <strong>No job listings available</strong>
              <p>
                The research report did not contain usable job postings.
              </p>
            </div>
          )}

          <div className="form-actions">
            <button
              className="secondary-button"
              onClick={() => setView("reports")}
            >
              View all reports
            </button>

            <button
              className="primary-button"
              onClick={resetResearch}
            >
              New research
              <Plus size={17} />
            </button>
          </div>

        </section>
      )}
    </div>
  );
}


// --------------------------------------------------
// STRUCTURED BRIEF VIEW
// Renders Pydantic-style fields when the API supplies them.
// --------------------------------------------------

function StructuredBrief({ report }) {
  const brief = report?.structured_brief || report?.brief || report?.report?.structured_brief || report?.report?.brief || null;
  if (!brief || typeof brief !== "object") {
    return <div className="structured-brief-missing"><strong>Structured brief fields are not included in this API response yet.</strong><span>The current agent response provides a Markdown analysis. Confidence-tagged insight counts, a formal hiring outlook, recommendations, and run notes need to be returned as structured fields by the backend.</span></div>;
  }

  const insights = Array.isArray(brief.insights) ? brief.insights : [];
  const recommendations = brief.recommendations;
  const outlook = brief.hiring_outlook || brief.outlook;
  const runNotes = brief.run_notes || brief.runNotes;

  return (
    <section className="structured-brief">
      {brief.summary && <article className="structured-section"><h3>Market summary</h3><p>{brief.summary}</p></article>}
      {insights.length > 0 && <article className="structured-section"><h3>Evidence-backed insights</h3><div className="structured-insights">{insights.map((insight, index) => <div className="structured-insight" key={insight.id || index}><p>{typeof insight === "string" ? insight : insight.finding || insight.text || insight.insight}</p>{typeof insight === "object" && <div className="insight-meta"><span className={`confidence-tag ${(insight.confidence || "low").toLowerCase()}`}>{insight.confidence || "Confidence not supplied"}</span>{insight.postings_count != null && <span>{insight.postings_count} postings</span>}</div>}</div>)}</div></article>}
      {recommendations && <article className="structured-section"><h3>Recruiter recommendations</h3>{typeof recommendations === "string" ? <p>{recommendations}</p> : <ul>{Object.entries(recommendations).map(([key, value]) => <li key={key}><strong>{key.replaceAll("_", " ")}: </strong>{Array.isArray(value) ? value.join(", ") : String(value)}</li>)}</ul>}</article>}
      {outlook && <article className="structured-section"><h3>Hiring outlook</h3><div className="outlook-row"><strong>{typeof outlook === "string" ? outlook : outlook.label || outlook.rating || "Not provided"}</strong><span>{typeof outlook === "object" ? outlook.reason || outlook.explanation || "" : ""}</span></div></article>}
      {runNotes && <article className="structured-section"><h3>Run notes</h3>{Array.isArray(runNotes) ? <ul>{runNotes.map((note, index) => <li key={index}>{typeof note === "string" ? note : JSON.stringify(note)}</li>)}</ul> : <p>{typeof runNotes === "string" ? runNotes : JSON.stringify(runNotes, null, 2)}</p>}</article>}
    </section>
  );
}

// --------------------------------------------------
// MARKET REPORTS
// --------------------------------------------------

function Reports({ reports, setView, onOpenReport }) {
  return (
    <section className="panel recent-panel">
      <div className="panel-heading">
        <div>
          <h3>Market research history</h3>
          <p>Your completed talent market reports</p>
        </div>
        <button className="primary-button" onClick={() => setView("research")}>
          <Plus size={17} /> New research
        </button>
      </div>

      {reports.length === 0 ? (
        <div className="empty-state">
          <div className="empty-icon"><FileText size={23} /></div>
          <strong>No reports generated yet</strong>
          <p>Complete your first market research to see reports and job listings here.</p>
          <button className="secondary-button" onClick={() => setView("research")}>
            Start your first research <ArrowRight size={16} />
          </button>
        </div>
      ) : (
        <div className="report-history-list">
          {reports.map((report, index) => (
            <article className="history-item" key={report.thread_id || report.created_at || index}>
              <div className="history-icon"><FileText size={20} /></div>
              <div className="history-item-main">
                <button
                  type="button"
                  className="report-title-button"
                  onClick={() => onOpenReport(report)}
                >
                  {report.role || "Market research"} – {report.location || "Location not specified"}
                </button>
                <p>{report.total_jobs ?? report.jobs?.length ?? 0} jobs retrieved</p>
                <span className="history-status"><CheckCircle2 size={14} /> Completed</span>
              </div>
              <button className="secondary-button" onClick={() => onOpenReport(report)}>
                View report <ArrowRight size={15} />
              </button>
            </article>
          ))}
        </div>
      )}
    </section>
  );
}

function ReportAnalysis({ analysis }) {
  const source = typeof analysis === "string" ? analysis : "";
  const headingPattern = /^#{1,3}\s*(?:5[.)]\s*)?(?:most frequently requested skills|most requested technical skills|frequently requested skills).*$/im;
  const match = headingPattern.exec(source);

  if (!match) {
    return <ReactMarkdown remarkPlugins={[remarkGfm]}>{source}</ReactMarkdown>;
  }

  const before = source.slice(0, match.index).trim();
  const afterHeading = source.slice(match.index + match[0].length);
  const nextHeading = /^#{1,3}\s+.+$/m.exec(afterHeading);
  const skillsBlock = (nextHeading ? afterHeading.slice(0, nextHeading.index) : afterHeading).trim();
  const after = nextHeading ? afterHeading.slice(nextHeading.index).trim() : "";
  const lines = skillsBlock.split(/\r?\n/).map(line => line.trim()).filter(Boolean);
  const introLines = [];
  const groups = [];

  for (const line of lines) {
    const clean = line.replace(/^[-*+]\s+/, "").replace(/^\d+[.)]\s+/, "");
    const categoryMatch = clean.match(/^\*\*(.+?)\*\*\s*:\s*(.+)$/) || clean.match(/^([^:]{2,70}):\s*(.+)$/);
    if (categoryMatch) {
      const category = categoryMatch[1].replace(/\*\*/g, "").trim();
      const skills = categoryMatch[2]
        .replace(/\*\*/g, "")
        .split(/[,;|•]/)
        .map(item => item.trim().replace(/[.;]+$/, ""))
        .filter(item => item && item.length < 55);
      groups.push({ category, skills });
    } else if (/^[-*+]\s+/.test(line)) {
      const skills = clean.replace(/\*\*/g, "").split(/[,;|•]/).map(item => item.trim()).filter(Boolean);
      groups.push({ category: "Skills", skills });
    } else {
      introLines.push(line);
    }
  }

  if (!groups.length) {
    return <ReactMarkdown remarkPlugins={[remarkGfm]}>{source}</ReactMarkdown>;
  }

  return (
    <>
      {before && <ReactMarkdown remarkPlugins={[remarkGfm]}>{before}</ReactMarkdown>}
      <section className="report-skills-section">
        <h2>{match[0].replace(/^#{1,3}\s*/, "").replace(/^5[.)]\s*/, "")}</h2>
        {introLines.length > 0 && (
          <div className="report-skills-intro">
            <ReactMarkdown remarkPlugins={[remarkGfm]}>{introLines.join("\n\n")}</ReactMarkdown>
          </div>
        )}
        <div className="report-skills-grid">
          {groups.map((group, index) => (
            <article className="report-skill-group" key={`${group.category}-${index}`}>
              <h3>{group.category}</h3>
              <div className="report-skill-chips">
                {group.skills.map((skill, skillIndex) => (
                  <span className="report-skill-chip" key={`${skill}-${skillIndex}`}>{skill}</span>
                ))}
              </div>
            </article>
          ))}
        </div>
      </section>
      {after && <ReactMarkdown remarkPlugins={[remarkGfm]}>{after}</ReactMarkdown>}
    </>
  );
}

function ReportDetails({ report, setView }) {
  const detailRef = useRef(null);
  const [exporting, setExporting] = useState(false);

  function downloadJSON() {
    downloadTextFile(`Talent-Market-Report-${getSafeReportName(report)}.json`, JSON.stringify(report, null, 2), "application/json;charset=utf-8");
  }

  function downloadMarkdown() {
    const markdown = typeof report.analysis === "string" ? report.analysis : `# ${report.role || "Talent Market Report"} — ${report.location || "Location"}\n\n${JSON.stringify(report.report || {}, null, 2)}`;
    downloadTextFile(`Talent-Market-Report-${getSafeReportName(report)}.md`, markdown, "text/markdown;charset=utf-8");
  }

  async function downloadPDF() {
    if (!detailRef.current || exporting) return;
    setExporting(true);

    try {
      const reportElement = detailRef.current;
      const reportBounds = reportElement.getBoundingClientRect();
      const canvas = await html2canvas(reportElement, {
        scale: 2,
        useCORS: true,
        backgroundColor: "#ffffff",
        logging: false,
        windowWidth: Math.max(reportElement.scrollWidth, reportElement.clientWidth),
        onclone: (clonedDocument) => {
          const style = clonedDocument.createElement("style");
          style.textContent = `
            .report-details-page .research-result { padding: 22px !important; }
            .report-details-page .report-content { max-height: none !important; overflow: visible !important; }
            .report-details-page .structured-section,
            .report-details-page .report-skill-group,
            .report-details-page .job-card,
            .report-details-page .structured-brief-missing { break-inside: avoid !important; page-break-inside: avoid !important; }
            .report-details-page .report-content h1,
            .report-details-page .report-content h2,
            .report-details-page .report-content h3 { break-after: avoid !important; page-break-after: avoid !important; }
            .report-details-page .job-card:hover { transform: none !important; box-shadow: none !important; }
          `;
          clonedDocument.head.appendChild(style);
        },
      });

      const pdf = new jsPDF("p", "mm", "a4");
      const margin = 12;
      const pageWidth = pdf.internal.pageSize.getWidth();
      const pageHeight = pdf.internal.pageSize.getHeight();
      const contentWidth = pageWidth - margin * 2;
      const contentHeight = pageHeight - margin * 2;
      const idealSliceHeight = (contentHeight * canvas.width) / contentWidth;
      const scaleY = canvas.height / reportBounds.height;

      // Prefer page boundaries immediately BEFORE a report section heading.
      // This keeps the heading and its following paragraph/list together and
      // prevents later pages from starting halfway through a section.
      const safeBreakPositions = [];
      reportElement.querySelectorAll(".report-content h1, .report-content h2, .report-content h3")
        .forEach((heading, index) => {
          if (index === 0) return;
          const rect = heading.getBoundingClientRect();
          // Leave a small visual cushion above the heading on the next page.
          safeBreakPositions.push(Math.round((rect.top - reportBounds.top - 10) * scaleY));
        });

      // Non-markdown cards are complete standalone blocks and can safely end a page.
      reportElement.querySelectorAll([
        ".structured-section",
        ".report-skills-section",
        ".structured-brief-missing",
        ".job-card",
        ".empty-state",
        ".market-analytics-grid > *",
      ].join(",")).forEach((element) => {
        const rect = element.getBoundingClientRect();
        safeBreakPositions.push(Math.round((rect.bottom - reportBounds.top) * scaleY));
      });

      const safeBreaks = Array.from(new Set(safeBreakPositions))
        .filter((position) => position > 0 && position < canvas.height)
        .sort((a, b) => a - b);

      const pageSlices = [];
      let sourceY = 0;
      while (sourceY < canvas.height) {
        const remaining = canvas.height - sourceY;
        if (remaining <= idealSliceHeight * 1.08) {
          pageSlices.push({ start: sourceY, height: remaining });
          break;
        }

        const idealEnd = sourceY + idealSliceHeight;
        const minEnd = sourceY + idealSliceHeight * 0.48;
        const maxEnd = Math.min(sourceY + idealSliceHeight, canvas.height);
        const candidates = safeBreaks.filter((position) => position >= minEnd && position <= maxEnd);
        let sliceEnd = candidates.length ? candidates[candidates.length - 1] : idealEnd;

        // Avoid leaving a very short final page: balance the remaining content
        // across the current and final page when a nearby safe break allows it.
        const afterThisPage = canvas.height - sliceEnd;
        if (afterThisPage > 0 && afterThisPage < idealSliceHeight * 0.42) {
          const balancedTarget = sourceY + (remaining / 2);
          const balancedCandidates = safeBreaks.filter(
            (position) => position >= sourceY + idealSliceHeight * 0.55 &&
              position <= Math.min(idealEnd, balancedTarget + idealSliceHeight * 0.12)
          );
          if (balancedCandidates.length) sliceEnd = balancedCandidates[balancedCandidates.length - 1];
        }

        if (sliceEnd <= sourceY) sliceEnd = idealEnd;
        pageSlices.push({ start: sourceY, height: sliceEnd - sourceY });
        sourceY = sliceEnd;
      }

      pageSlices.forEach((slice, index) => {
        if (index > 0) pdf.addPage();
        const pageCanvas = document.createElement("canvas");
        pageCanvas.width = canvas.width;
        pageCanvas.height = Math.ceil(slice.height);
        const context = pageCanvas.getContext("2d");
        if (!context) throw new Error("Could not create PDF page canvas.");
        context.fillStyle = "#ffffff";
        context.fillRect(0, 0, pageCanvas.width, pageCanvas.height);
        context.drawImage(canvas, 0, slice.start, canvas.width, slice.height, 0, 0, canvas.width, slice.height);

        const renderedHeight = (slice.height * contentWidth) / canvas.width;
        pdf.addImage(pageCanvas.toDataURL("image/jpeg", 0.95), "JPEG", margin, margin, contentWidth, renderedHeight);
        pdf.setFontSize(8);
        pdf.setTextColor(125, 132, 145);
        pdf.text(`Talent Market Scout  •  ${index + 1} / ${pageSlices.length}`, pageWidth / 2, pageHeight - 5, { align: "center" });
      });

      // Keep external job links clickable and align each annotation to its page.
      const scaleX = canvas.width / reportBounds.width;
      const mmPerCanvasPixel = contentWidth / canvas.width;
      reportElement.querySelectorAll("a[href]").forEach((anchor) => {
        const href = anchor.href;
        if (!/^https?:\/\//i.test(href)) return;
        const bounds = anchor.getBoundingClientRect();
        const leftPx = (bounds.left - reportBounds.left) * scaleX;
        const topPx = (bounds.top - reportBounds.top) * scaleY;
        const widthPx = bounds.width * scaleX;
        const heightPx = bounds.height * scaleY;
        if (widthPx <= 0 || heightPx <= 0 || topPx < 0 || topPx >= canvas.height) return;

        const pageIndex = pageSlices.findIndex((slice) => topPx >= slice.start && topPx < slice.start + slice.height);
        if (pageIndex < 0) return;
        const slice = pageSlices[pageIndex];
        const pageTopPx = topPx - slice.start;
        const visibleHeightPx = Math.min(heightPx, slice.height - pageTopPx);
        pdf.setPage(pageIndex + 1);
        pdf.link(
          margin + leftPx * mmPerCanvasPixel,
          margin + pageTopPx * mmPerCanvasPixel,
          widthPx * mmPerCanvasPixel,
          visibleHeightPx * mmPerCanvasPixel,
          { url: href }
        );
      });

      pdf.save(`Talent-Market-Report-${getSafeReportName(report)}.pdf`);
    } catch (error) {
      console.error("Report PDF export failed:", error);
      window.alert("Unable to export this report. Please try again.");
    } finally {
      setExporting(false);
    }
  }

  const analysis = typeof report.analysis === "string"
    ? report.analysis
    : JSON.stringify(report.report ?? {}, null, 2);

  return (
    <section className="report-details-page">
      <div className="report-detail-actions">
        <button className="secondary-button" onClick={() => setView("reports")}><ArrowRight size={15} style={{ transform: "rotate(180deg)" }} /> Back to reports</button>
        <div className="report-export-actions">
          <button className="secondary-button" onClick={downloadJSON}>Export JSON</button>
          <button className="secondary-button" onClick={downloadMarkdown}>Export Markdown</button>
          <button className="primary-button" onClick={downloadPDF} disabled={exporting}><FileText size={16} /> {exporting ? "Preparing PDF..." : "Download PDF"}</button>
        </div>
      </div>

      <div className="panel research-result" ref={detailRef}>
        <div className="result-success"><CheckCircle2 size={18} /> Completed research report</div>
        <div className="form-heading">
          <div className="form-heading-icon"><TrendingUp size={20} /></div>
          <div>
            <h2>{report.role || "Market research"} – {report.location || "Location not specified"}</h2>
            <p>{report.total_jobs ?? report.jobs?.length ?? 0} job listings retrieved</p>
          </div>
        </div>

        <MarketAnalytics jobs={report.jobs || []} />
        <StructuredBrief report={report} />

        <div className="panel-heading report-heading-row">
          <div><h3>Market intelligence report</h3><p>Analysis generated from retrieved job postings</p></div>
        </div>
        <div className="report-content">
          {analysis ? <ReportAnalysis analysis={analysis} /> : <p>No written analysis was saved for this report.</p>}
        </div>

        <div className="panel-heading">
          <div><h3>Retrieved job listings</h3><p>{report.jobs?.length || 0} job postings</p></div>
        </div>
        <div className="jobs-list">
          {(report.jobs || []).map((job, index) => (
            <article className="job-card" key={job.id ?? index}>
              <div className="job-card-top"><div className="job-company-icon"><BriefcaseBusiness size={20} /></div><span className="job-live-badge">Retrieved listing</span></div>
              <h4>{job.title || "Untitled position"}</h4>
              <p className="job-company">{job.company || "Company not specified"}</p>
              <div className="job-details">
                <span><MapPin size={15} /> {job.location || report.location || "Location not specified"}</span>
                {(job.salary_min != null || job.salary_max != null) && <span><Wallet size={15} /> {job.salary_min != null ? Number(job.salary_min).toLocaleString() : "—"}{job.salary_max != null ? ` – ${Number(job.salary_max).toLocaleString()}` : ""} {job.currency || ""}</span>}
              </div>
              <div className="job-card-footer"><span className="job-source-label">Job opportunity</span>{job.url ? <a href={job.url} target="_blank" rel="noreferrer" className="job-view-button">View job <ExternalLink size={15} /></a> : <span className="job-unavailable">Link unavailable</span>}</div>
            </article>
          ))}
        </div>
        {(!report.jobs || report.jobs.length === 0) && <div className="empty-state"><strong>No job listings were saved with this report.</strong></div>}
      </div>
    </section>
  );
}


// --------------------------------------------------
// MAIN APP
// --------------------------------------------------

function App() {
  const [view, setView] = useState("overview");

  const [mobileOpen, setMobileOpen] = useState(false);

  const [reports, setReports] = useState(() => {
    try {
      const saved = localStorage.getItem("talentMarketScoutReports");
      return saved ? JSON.parse(saved) : [];
    } catch (error) {
      console.warn("Could not load saved reports:", error);
      return [];
    }
  });
  const [selectedReport, setSelectedReport] = useState(null);

  const [backendStatus, setBackendStatus] = useState("checking");

  // ----------------------------------------------
  // CHECK BACKEND
  // ----------------------------------------------

  useEffect(() => {
  // Check backend status when the app loads.
  import("./services/api")
    .then(({ checkHealth }) => checkHealth())
    .then(() => setBackendStatus("connected"))
    .catch(() => setBackendStatus("disconnected"));
}, []);

  // Persist report history between refreshes.
  useEffect(() => {
    try {
      localStorage.setItem("talentMarketScoutReports", JSON.stringify(reports));
    } catch (error) {
      console.error("Could not persist report history:", error);
    }
  }, [reports]);

  // ----------------------------------------------
  // SAVE COMPLETED REPORTS
  // ----------------------------------------------

  function saveReport(data) {
    setReports((previous) => {
      const alreadyExists = previous.some(
        (report) => report.thread_id === data.thread_id
      );

      if (alreadyExists) return previous;

      return [
        {
          ...data,
          created_at: new Date().toISOString(),
        },
        ...previous,
      ];
    });
  }

  const pageInfo = {
    overview: [
      "Dashboard",
      "Your talent market intelligence at a glance.",
    ],

    research: [
      "New market research",
      "Define a hiring request to begin your research.",
    ],

    reports: [
      "Market reports",
      "Explore your completed talent market reports.",
    ],

    "report-details": [
      "Report details",
      "Review the full market analysis and retrieved job listings.",
    ],

    settings: [
      "Settings",
      "Manage your workspace preferences.",
    ],
  };

  return (
    <div className="app-shell">

      <Sidebar
        view={view}
        setView={setView}
        mobileOpen={mobileOpen}
        setMobileOpen={setMobileOpen}
      />

      <main className="main-area">

        <Header
          title={pageInfo[view][0]}
          subtitle={pageInfo[view][1]}
          setMobileOpen={setMobileOpen}
          backendStatus={backendStatus}
        />

        <div className="page-content">

          {view === "overview" && (
            <Overview
              setView={setView}
              reports={reports}
            />
          )}

          {view === "research" && (
            <Research
              setView={setView}
              onReportComplete={saveReport}
            />
          )}

          {view === "reports" && (
            <Reports
              reports={reports}
              setView={setView}
              onOpenReport={(report) => {
                setSelectedReport(report);
                setView("report-details");
              }}
            />
          )}

          {view === "report-details" && selectedReport && (
            <ReportDetails report={selectedReport} setView={setView} />
          )}

          {view === "settings" && (
            <div className="panel placeholder-panel">
              <Settings size={32} />

              <h3>Workspace settings</h3>

              <p>
                Workspace preferences and integrations
                will be available here.
              </p>
            </div>
          )}

        </div>
      </main>
    </div>
  );
}

export default App;
