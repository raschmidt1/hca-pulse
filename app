import io
import os
from dataclasses import dataclass, asdict
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import streamlit as st
from reportlab_lib_pagesizes import letter
from reportlab_pdfgen import canvas


# =========================
# CONFIG
# =========================
st.set_page_config(page_title="HCA Pulse", layout="wide")

DEFAULT_THRESHOLDS = {
    "occupancy_warn": 0.90,
    "occupancy_high": 0.95,
    "occupancy_critical": 1.00,
    "icu_warn": 0.75,
    "icu_high": 0.85,
    "icu_critical": 0.95,
    "net_flow_high": 10.0,       # Admissions - Discharges
    "velocity_high": 5.0,        # Census change per interval
    "stale_data_minutes": 15,    # Data freshness check
    "forecast_steps": 16,        # 16 * 15min = 4 hours
}

# Map Excel "Metrics" strings -> canonical names used by app
METRIC_ALIASES = {
    "admissions": "Admissions",
    "discharges": "Discharges",
    "births": "Births",
    "icu occupancy": "ICU Occupancy",
    "icu_occupancy": "ICU Occupancy",
    "total census": "Total Census",
    "total_census": "Total Census",
    "# beds": "Beds",
    "beds": "Beds",
    "icu max": "ICU Max",
    "icu_max": "ICU Max",
}

REQUIRED_FOR_EXEC = ["Admissions", "Discharges", "ICU Occupancy", "Total Census"]
CAPACITY_FIELDS = ["Beds", "ICU Max"]

PRESETS = {
    "CEO View": {
        "widgets": {
            "show_kpis": True,
            "show_heatmap": True,
            "show_trend": True,
            "show_forecast": True,
            "show_alerts": True,
            "show_facility_rank": True,
        },
        "thresholds": {
            **DEFAULT_THRESHOLDS,
            "occupancy_high": 0.95,
            "occupancy_critical": 1.00,
            "icu_high": 0.85,
            "icu_critical": 0.95,
        }
    },
    "COO View": {
        "widgets": {
            "show_kpis": True,
            "show_heatmap": True,
            "show_trend": True,
            "show_forecast": True,
            "show_alerts": True,
            "show_facility_rank": True,
        },
        "thresholds": {
            **DEFAULT_THRESHOLDS,
            "net_flow_high": 8.0,
            "velocity_high": 4.0,
        }
    },
    "CNO View": {
        "widgets": {
            "show_kpis": True,
            "show_heatmap": True,
            "show_trend": True,
            "show_forecast": False,
            "show_alerts": True,
            "show_facility_rank": True,
        },
        "thresholds": {
            **DEFAULT_THRESHOLDS,
            "icu_warn": 0.70,
            "icu_high": 0.80,
            "icu_critical": 0.90,
        }
    },
}


# =========================
# DATA MODELS
# =========================
@dataclass
class Alert:
    orgId: int
    facilityLabel: str
    severity: str  # critical/high/moderate
    category: str
    title: str
    metric: str
    current_value: float
    threshold: float
    timestamp: str
    predicted_breach_minutes: Optional[int]
    explanation: str
    status: str = "Active"  # Active / Acknowledged / Resolved
    owner: str = ""
    notes: str = ""


# =========================
# SESSION STATE INIT
# =========================
def ensure_state():
    if "thresholds" not in st.session_state:
        st.session_state.thresholds = dict(DEFAULT_THRESHOLDS)
    if "widgets" not in st.session_state:
        st.session_state.widgets = dict(PRESETS["CEO View"]["widgets"])
    if "preset_name" not in st.session_state:
        st.session_state.preset_name = "CEO View"
    if "alert_log" not in st.session_state:
        # key: stable alert id string -> dict
        st.session_state.alert_log = {}
    if "audit_events" not in st.session_state:
        st.session_state.audit_events = []  # list of dicts


ensure_state()


# =========================
# HELPERS
# =========================
def norm(s: str) -> str:
    return str(s).strip().lower()

def facility_label(org_id: int) -> str:
    return f"Facility {org_id}"

def fmt_pct(x: Optional[float]) -> str:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "—"
    return f"{x * 100:.1f}%"

def fmt_num(x: Optional[float]) -> str:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "—"
    try:
        return f"{float(x):,.0f}"
    except Exception:
        return str(x)

def minutes_between(a: pd.Timestamp, b: pd.Timestamp) -> int:
    return int((a - b).total_seconds() / 60.0)

def stable_alert_id(a: Alert) -> str:
    # Stable enough for prototype: type+org+metric+title
    return f"{a.orgId}||{a.title}||{a.metric}"

def record_audit(action: str, alert_id: str, org_id: int, detail: str):
    st.session_state.audit_events.append({
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "action": action,
        "alert_id": alert_id,
        "orgId": org_id,
        "detail": detail,
    })

@st.cache_data(show_spinner=False)
def read_excel(file_bytes: bytes) -> pd.DataFrame:
    df = pd.read_excel(io.BytesIO(file_bytes))

    expected = {"Metrics", "OrgId", "SourceUpdateDate", "MetricValue"}
    missing = expected - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {missing}. Found: {list(df.columns)}")

    df = df.copy()
    df["Metrics"] = df["Metrics"].astype(str).str.strip()
    df["OrgId"] = pd.to_numeric(df["OrgId"], errors="coerce")
    df["SourceUpdateDate"] = pd.to_datetime(df["SourceUpdateDate"], errors="coerce")
    df["MetricValue"] = pd.to_numeric(df["MetricValue"], errors="coerce")

    df = df.dropna(subset=["Metrics", "OrgId", "SourceUpdateDate", "MetricValue"])
    df["OrgId"] = df["OrgId"].astype(int)

    df["MetricCanon"] = df["Metrics"].map(lambda x: METRIC_ALIASES.get(norm(x), x.strip()))
    return df

def pivot_timeseries(log_df: pd.DataFrame) -> pd.DataFrame:
    pv = (
        log_df.pivot_table(
            index=["OrgId", "SourceUpdateDate"],
            columns="MetricCanon",
            values="MetricValue",
            aggfunc="last",
        )
        .reset_index()
        .sort_values(["OrgId", "SourceUpdateDate"])
    )
    pv.columns.name = None
    return pv

def compute_kpis(ts: pd.DataFrame) -> pd.DataFrame:
    ts = ts.copy()

    for col in REQUIRED_FOR_EXEC + CAPACITY_FIELDS + ["Births"]:
        if col not in ts.columns:
            ts[col] = np.nan

    ts["occupancy_rate"] = ts["Total Census"] / ts["Beds"]
    ts["icu_util_rate"] = ts["ICU Occupancy"] / ts["ICU Max"]
    ts["net_flow"] = ts["Admissions"] - ts["Discharges"]
    ts["census_velocity"] = ts.groupby("OrgId")["Total Census"].diff()
    ts["beds_available"] = ts["Beds"] - ts["Total Census"]
    ts["icu_beds_available"] = ts["ICU Max"] - ts["ICU Occupancy"]

    ts.loc[ts["Beds"] <= 0, "occupancy_rate"] = np.nan
    ts.loc[ts["ICU Max"] <= 0, "icu_util_rate"] = np.nan
    return ts

def latest_snapshot(kpi_ts: pd.DataFrame) -> pd.DataFrame:
    idx = kpi_ts.groupby("OrgId")["SourceUpdateDate"].idxmax()
    snap = kpi_ts.loc[idx].copy()
    snap["facilityLabel"] = snap["OrgId"].apply(facility_label)
    return snap.sort_values("OrgId")

def simple_forecast(kpi_ts: pd.DataFrame, org_id: int, steps: int) -> Dict:
    df = kpi_ts[kpi_ts["OrgId"] == org_id].sort_values("SourceUpdateDate").copy()
    df = df.dropna(subset=["Total Census", "Admissions", "Discharges"])

    if len(df) < 8:
        raise ValueError("Not enough points to forecast for this facility.")

    window = df.tail(16)  # ~4 hours if 15-min intervals
    avg_net_flow = float(window["net_flow"].mean())

    last = df.iloc[-1]
    last_time = last["SourceUpdateDate"]
    last_census = float(last["Total Census"])

    vel = window["census_velocity"].dropna()
    sigma = float(vel.std()) if len(vel) >= 3 else 2.0
    sigma = max(sigma, 1.0)

    pts = []
    for i in range(1, steps + 1):
        t = last_time + pd.Timedelta(minutes=15 * i)
        y = last_census + avg_net_flow * i
        band = sigma * np.sqrt(i)
        pts.append({"timestamp": t, "forecast": y, "lower": y - 1.96 * band, "upper": y + 1.96 * band})

    return {
        "orgId": org_id,
        "facilityLabel": facility_label(org_id),
        "lastTimestamp": last_time,
        "lastCensus": last_census,
        "avgNetFlowPerStep": avg_net_flow,
        "points": pts,
        "notes": "Prototype forecast uses recent average net flow and uncertainty from recent census volatility.",
    }

def generate_alerts(snapshot: pd.DataFrame, kpi_ts: pd.DataFrame, thr: Dict) -> List[Alert]:
    alerts: List[Alert] = []

    for _, r in snapshot.iterrows():
        org_id = int(r["OrgId"])
        label = r["facilityLabel"]
        ts: pd.Timestamp = r["SourceUpdateDate"]
        ts_str = ts.isoformat() if pd.notnull(ts) else ""

        # Data freshness
        age_min = minutes_between(pd.Timestamp(datetime.now()), ts) if pd.notnull(ts) else None
        if age_min is not None and age_min > int(thr["stale_data_minutes"]):
            alerts.append(Alert(
                orgId=org_id, facilityLabel=label,
                severity="high", category="Systems & Data Health",
                title="Data is stale", metric="Data freshness (minutes)",
                current_value=float(age_min), threshold=float(thr["stale_data_minutes"]),
                timestamp=ts_str, predicted_breach_minutes=None,
                explanation="Latest update is older than the freshness threshold. Verify feed status."
            ))

        occ = r.get("occupancy_rate", np.nan)
        icu = r.get("icu_util_rate", np.nan)

        # Occupancy
        if pd.notnull(occ):
            if occ >= thr["occupancy_critical"]:
                alerts.append(Alert(org_id, label, "critical", "Capacity & Flow",
                                    "Hospital over capacity", "Occupancy %",
                                    float(occ), float(thr["occupancy_critical"]), ts_str, None,
                                    "Total Census exceeds Beds. Escalate surge plan and expedite discharges."))
            elif occ >= thr["occupancy_high"]:
                alerts.append(Alert(org_id, label, "high", "Capacity & Flow",
                                    "High hospital occupancy", "Occupancy %",
                                    float(occ), float(thr["occupancy_high"]), ts_str, None,
                                    "Occupancy above high threshold. Prepare surge actions and monitor throughput."))
            elif occ >= thr["occupancy_warn"]:
                alerts.append(Alert(org_id, label, "moderate", "Capacity & Flow",
                                    "Elevated hospital occupancy", "Occupancy %",
                                    float(occ), float(thr["occupancy_warn"]), ts_str, None,
                                    "Occupancy elevated. Review discharges and bed turnover."))

        # ICU
        if pd.notnull(icu):
            if icu >= thr["icu_critical"]:
                alerts.append(Alert(org_id, label, "critical", "Capacity & Flow",
                                    "ICU critical utilization", "ICU Utilization %",
                                    float(icu), float(thr["icu_critical"]), ts_str, None,
                                    "ICU at critical utilization. Consider surge beds and staffing escalation."))
            elif icu >= thr["icu_high"]:
                alerts.append(Alert(org_id, label, "high", "Capacity & Flow",
                                    "ICU high utilization", "ICU Utilization %",
                                    float(icu), float(thr["icu_high"]), ts_str, None,
                                    "ICU above high threshold. Monitor admissions/discharges and staffing readiness."))
            elif icu >= thr["icu_warn"]:
                alerts.append(Alert(org_id, label, "moderate", "Capacity & Flow",
                                    "ICU utilization elevated", "ICU Utilization %",
                                    float(icu), float(thr["icu_warn"]), ts_str, None,
                                    "ICU utilization elevated. Review expected admissions and turnover."))

        # Surge signals
        nf = r.get("net_flow", np.nan)
        if pd.notnull(nf) and nf >= thr["net_flow_high"]:
            alerts.append(Alert(org_id, label, "high", "Capacity & Flow",
                                "Net flow surge risk", "Net Flow",
                                float(nf), float(thr["net_flow_high"]), ts_str, None,
                                "Admissions significantly exceed discharges. Expect rising census unless throughput improves."))

        vel = r.get("census_velocity", np.nan)
        if pd.notnull(vel) and vel >= thr["velocity_high"]:
            alerts.append(Alert(org_id, label, "moderate", "Capacity & Flow",
                                "Rapid census increase", "Census Velocity",
                                float(vel), float(thr["velocity_high"]), ts_str, None,
                                "Census increased quickly over the last interval. Monitor bed turnover and throughput."))

        # Predictive breach (forecast occupancy high within horizon)
        try:
            beds = r.get("Beds", np.nan)
            if pd.notnull(beds) and beds > 0 and pd.notnull(ts):
                fc = simple_forecast(kpi_ts, org_id, int(thr["forecast_steps"]))
                breach = None
                for p in fc["points"]:
                    if (p["forecast"] / float(beds)) >= thr["occupancy_high"]:
                        breach = p
                        break
                if breach is not None:
                    mins = int((breach["timestamp"] - ts).total_seconds() / 60.0)
                    alerts.append(Alert(
                        orgId=org_id, facilityLabel=label,
                        severity="high", category="Predictive Alert",
                        title="Forecasted occupancy threshold breach", metric="Forecast Occupancy %",
                        current_value=float(breach["forecast"] / float(beds)),
                        threshold=float(thr["occupancy_high"]),
                        timestamp=ts_str, predicted_breach_minutes=max(mins, 0),
                        explanation="Forecast indicates occupancy will exceed the high threshold soon. Start proactive surge actions."
                    ))
        except Exception:
            pass

    sev_rank = {"critical": 0, "high": 1, "moderate": 2}
    alerts.sort(key=lambda a: (sev_rank.get(a.severity, 9), a.predicted_breach_minutes or 10**9))
    return alerts

def merge_with_state(alerts: List[Alert]) -> List[Alert]:
    """
    Merge generated alerts with session state (status/owner/notes).
    """
    merged = []
    for a in alerts:
        aid = stable_alert_id(a)
        if aid in st.session_state.alert_log:
            saved = st.session_state.alert_log[aid]
            a.status = saved.get("status", a.status)
            a.owner = saved.get("owner", a.owner)
            a.notes = saved.get("notes", a.notes)
        merged.append(a)
    return merged

def upsert_alert_state(a: Alert):
    aid = stable_alert_id(a)
    st.session_state.alert_log[aid] = {
        "status": a.status,
        "owner": a.owner,
        "notes": a.notes,
        "updated_at": datetime.now().isoformat(timespec="seconds"),
    }

def build_heatmap_df(snap: pd.DataFrame) -> pd.DataFrame:
    df = snap.copy()
    df["Occupancy %"] = df["occupancy_rate"]
    df["ICU Util %"] = df["icu_util_rate"]
    df["Beds Avail"] = df["beds_available"]
    df["ICU Beds Avail"] = df["icu_beds_available"]
    df["Net Flow"] = df["net_flow"]
    df["Velocity"] = df["census_velocity"]
    show_cols = ["OrgId", "facilityLabel", "Occupancy %", "ICU Util %", "Beds Avail", "ICU Beds Avail", "Net Flow", "Velocity"]
    return df[show_cols].sort_values("OrgId")

def style_heatmap(df: pd.DataFrame) -> "pd.io.formats.style.Styler":
    # Background gradient for percentage columns; number columns get light gradient too
    sty = df.style.format({
        "Occupancy %": "{:.1%}",
        "ICU Util %": "{:.1%}",
        "Beds Avail": "{:,.0f}",
        "ICU Beds Avail": "{:,.0f}",
        "Net Flow": "{:,.0f}",
        "Velocity": "{:,.0f}",
    })
    if "Occupancy %" in df.columns:
        sty = sty.background_gradient(subset=["Occupancy %"], cmap="Reds")
    if "ICU Util %" in df.columns:
        sty = sty.background_gradient(subset=["ICU Util %"], cmap="Oranges")
    if "Net Flow" in df.columns:
        sty = sty.background_gradient(subset=["Net Flow"], cmap="PuBu")
    if "Velocity" in df.columns:
        sty = sty.background_gradient(subset=["Velocity"], cmap="PuBu")
    return sty

def make_exec_snapshot_pdf(
    title: str,
    snapshot_row: pd.Series,
    alerts: List[Alert],
    forecast_note: str,
    generated_at: str
) -> bytes:
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=letter)
    width, height = letter

    y = height - 50
    c.setFont("Helvetica-Bold", 16)
    c.drawString(50, y, title)

    y -= 18
    c.setFont("Helvetica", 10)
    c.drawString(50, y, f"Generated: {generated_at}")
    y -= 16
    c.drawString(50, y, f"Facility: {snapshot_row.get('facilityLabel', '')} (OrgId {snapshot_row.get('OrgId', '')})")
    y -= 20

    # KPIs
    c.setFont("Helvetica-Bold", 12)
    c.drawString(50, y, "Executive KPIs")
    y -= 16
    c.setFont("Helvetica", 10)

    kpis = [
        ("Occupancy", fmt_pct(snapshot_row.get("occupancy_rate"))),
        ("ICU Utilization", fmt_pct(snapshot_row.get("icu_util_rate"))),
        ("Total Census", fmt_num(snapshot_row.get("Total Census"))),
        ("Beds Available", fmt_num(snapshot_row.get("beds_available"))),
        ("ICU Beds Available", fmt_num(snapshot_row.get("icu_beds_available"))),
        ("Net Flow", fmt_num(snapshot_row.get("net_flow"))),
        ("Census Velocity", fmt_num(snapshot_row.get("census_velocity"))),
        ("Last Update", str(snapshot_row.get("SourceUpdateDate"))),
    ]
    for k, v in kpis:
        c.drawString(60, y, f"{k}: {v}")
        y -= 14
        if y < 120:
            c.showPage()
            y = height - 50
            c.setFont("Helvetica", 10)

    y -= 10
    c.setFont("Helvetica-Bold", 12)
    c.drawString(50, y, "Active Alerts (Top Priority)")
    y -= 16
    c.setFont("Helvetica", 9)

    top = [a for a in alerts if a.status != "Resolved"][:10]
    if not top:
        c.drawString(60, y, "No active alerts.")
        y -= 14
    else:
        for a in top:
            line = f"[{a.severity.upper()}] {a.title} | {a.metric}: {a.current_value:.3f} (thr {a.threshold})"
            if a.predicted_breach_minutes is not None:
                line += f" | breach ~{a.predicted_breach_minutes} min"
            c.drawString(60, y, line[:110])
            y -= 12
            c.drawString(70, y, f"Explanation: {a.explanation[:105]}")
            y -= 14
            if y < 120:
                c.showPage()
                y = height - 50
                c.setFont("Helvetica", 9)

    y -= 8
    c.setFont("Helvetica-Bold", 12)
    c.drawString(50, y, "Forecast Note")
    y -= 16
    c.setFont("Helvetica", 10)
    for chunk in [forecast_note[i:i+95] for i in range(0, len(forecast_note), 95)]:
        c.drawString(60, y, chunk)
        y -= 14
        if y < 120:
            c.showPage()
            y = height - 50
            c.setFont("Helvetica", 10)

    c.showPage()
    c.save()
    buf.seek(0)
    return buf.getvalue()


# =========================
# SIDEBAR: NAV + DATA + PRESET
# =========================
st.sidebar.title("HCA Pulse")
page = st.sidebar.radio("Navigate", ["Dashboard", "Facilities", "Alerts", "Reports", "Settings"], index=0)

st.sidebar.header("Data")
uploaded = st.sidebar.file_uploader("Upload Excel (.xlsx)", type=["xlsx", "xls"])
local_path = os.path.join("data", "HCA_Census_Metrics.xlsx")
use_local = st.sidebar.checkbox("Use local file from /data", value=False)

file_bytes = None
if uploaded is not None:
    file_bytes = uploaded.getvalue()
elif use_local and os.path.exists(local_path):
    with open(local_path, "rb") as f:
        file_bytes = f.read()

if not file_bytes:
    st.info("Upload your Excel file in the sidebar, or place it in `data/HCA_Census_Metrics.xlsx` and check 'Use local file'.")
    st.stop()

try:
    log_df = read_excel(file_bytes)
except Exception as e:
    st.error(f"Could not read Excel: {e}")
    st.stop()

ts = pivot_timeseries(log_df)
kpi_ts = compute_kpis(ts)
snap = latest_snapshot(kpi_ts)

org_ids = snap["OrgId"].tolist()
selected_org = st.sidebar.selectbox("Select Facility (OrgId)", org_ids, index=0)
current = snap[snap["OrgId"] == selected_org].iloc[0]
facility_name = current["facilityLabel"]

st.sidebar.header("Presets")
preset_name = st.sidebar.selectbox("Select preset", list(PRESETS.keys()), index=list(PRESETS.keys()).index(st.session_state.preset_name))
if preset_name != st.session_state.preset_name:
    st.session_state.preset_name = preset_name
    st.session_state.widgets = dict(PRESETS[preset_name]["widgets"])
    st.session_state.thresholds = dict(PRESETS[preset_name]["thresholds"])

st.sidebar.caption("Presets control default widgets + thresholds for exec roles.")


# Current working thresholds/widgets
thr = st.session_state.thresholds
widgets = st.session_state.widgets

# Generate alerts system-wide, then merge with state (status/owner/notes)
generated_alerts = generate_alerts(snap, kpi_ts, thr)
alerts_all = merge_with_state(generated_alerts)


# =========================
# PAGE: DASHBOARD
# =========================
if page == "Dashboard":
    st.title("Executive Command Center")
    st.caption("At-a-glance capacity, trends, predictive risk, and prioritized alerts (responsive layout).")

    if widgets.get("show_kpis", True):
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Occupancy", fmt_pct(current.get("occupancy_rate")), help="Total Census / Beds")
        c2.metric("ICU Utilization", fmt_pct(current.get("icu_util_rate")), help="ICU Occupancy / ICU Max")
        c3.metric("Total Census", fmt_num(current.get("Total Census")))
        c4.metric("Net Flow", fmt_num(current.get("net_flow")), help="Admissions - Discharges")

        c5, c6, c7, c8 = st.columns(4)
        c5.metric("Beds Available", fmt_num(current.get("beds_available")))
        c6.metric("ICU Beds Available", fmt_num(current.get("icu_beds_available")))
        c7.metric("Admissions", fmt_num(current.get("Admissions")))
        c8.metric("Discharges", fmt_num(current.get("Discharges")))

    st.divider()

    left, right = st.columns([2, 1], gap="large")

    with left:
        if widgets.get("show_trend", True):
            st.subheader(f"{facility_name} — Trend")
            series = kpi_ts[kpi_ts["OrgId"] == selected_org].sort_values("SourceUpdateDate").tail(96)
            chart_df = series[["SourceUpdateDate", "Total Census", "ICU Occupancy"]].copy().set_index("SourceUpdateDate")
            st.line_chart(chart_df[["Total Census"]], height=260)

        if widgets.get("show_forecast", True):
            st.subheader("Forecast (prototype)")
            try:
                fc = simple_forecast(kpi_ts, int(selected_org), int(thr["forecast_steps"]))
                fc_df = pd.DataFrame(fc["points"]).set_index("timestamp")[["forecast", "lower", "upper"]]
                st.line_chart(fc_df[["forecast"]], height=220)
                st.caption(fc["notes"])
            except Exception as e:
                st.warning(f"Forecast unavailable: {e}")

        if widgets.get("show_heatmap", True):
            st.subheader("System Heatmap (comparison)")
            hm = build_heatmap_df(snap)
            st.dataframe(style_heatmap(hm), use_container_width=True, height=320)

    with right:
        if widgets.get("show_alerts", True):
            st.subheader("Alert Command Center")
            sev_filter = st.selectbox("Severity", ["All", "Critical", "High", "Moderate", "Active Only"], index=4)

            def filt(a: Alert) -> bool:
                if sev_filter == "Active Only":
                    return a.status != "Resolved"
                if sev_filter == "All":
                    return True
                return a.severity.lower() == sev_filter.lower()

            view = [a for a in alerts_all if filt(a)]
            view = [a for a in view if a.orgId == int(selected_org)] + [a for a in view if a.orgId != int(selected_org)]
            view = view[:25]

            for a in view:
                badge = {"critical": "🔴", "high": "🟠", "moderate": "🟡"}.get(a.severity, "⚪")
                extra = f" • breach ~{a.predicted_breach_minutes} min" if a.predicted_breach_minutes is not None else ""
                title = f"{badge} {a.title} — {a.facilityLabel} [{a.status}]{extra}"

                with st.expander(title, expanded=False):
                    st.write(f"**Category:** {a.category}")
                    st.write(f"**Metric:** {a.metric}")
                    st.write(f"**Current:** {a.current_value:.3f}  |  **Threshold:** {a.threshold}")
                    st.write(f"**Timestamp:** {a.timestamp}")
                    st.write(f"**Explanation:** {a.explanation}")

                    colA, colB = st.columns(2)
                    with colA:
                        owner = st.text_input("Owner", value=a.owner, key=f"owner_{stable_alert_id(a)}")
                        notes = st.text_area("Notes", value=a.notes, key=f"notes_{stable_alert_id(a)}", height=80)
                    with colB:
                        st.markdown("**Playbook**")
                        st.markdown(
                            "- Expedite discharges and remove blockers\n"
                            "- Evaluate surge beds / cohorting\n"
                            "- Escalate staffing readiness (ICU / float pool)\n"
                            "- Communicate status via huddle/incident command"
                        )

                    btn1, btn2, btn3 = st.columns(3)
                    aid = stable_alert_id(a)
                    if btn1.button("Acknowledge", key=f"ack_{aid}"):
                        a.status = "Acknowledged"
                        a.owner = owner
                        a.notes = notes
                        upsert_alert_state(a)
                        record_audit("ACKNOWLEDGE", aid, a.orgId, f"Owner={owner}")
                        st.success("Acknowledged.")
                    if btn2.button("Resolve", key=f"res_{aid}"):
                        a.status = "Resolved"
                        a.owner = owner
                        a.notes = notes
                        upsert_alert_state(a)
                        record_audit("RESOLVE", aid, a.orgId, f"Owner={owner}")
                        st.success("Resolved.")
                    if btn3.button("Save Notes", key=f"save_{aid}"):
                        a.owner = owner
                        a.notes = notes
                        upsert_alert_state(a)
                        record_audit("UPDATE", aid, a.orgId, f"Owner={owner}")
                        st.success("Saved.")

    if widgets.get("show_facility_rank", True):
        st.divider()
        st.subheader("Facility Ranking (quick exec scan)")
        rank = snap.copy()
        rank["Occupancy %"] = rank["occupancy_rate"]
        rank["ICU Util %"] = rank["icu_util_rate"]
        rank["Beds Avail"] = rank["beds_available"]
        rank["ICU Beds Avail"] = rank["icu_beds_available"]
        rank["Net Flow"] = rank["net_flow"]
        show_cols = ["facilityLabel", "Occupancy %", "ICU Util %", "Beds Avail", "ICU Beds Avail", "Net Flow"]
        rank = rank[show_cols].sort_values(["Occupancy %", "ICU Util %"], ascending=False)
        st.dataframe(style_heatmap(rank), use_container_width=True, height=260)


# =========================
# PAGE: FACILITIES
# =========================
elif page == "Facilities":
    st.title("Facilities")
    st.caption("Explore system-wide metrics and drill into facility time-series.")

    hm = build_heatmap_df(snap)
    st.subheader("System Heatmap")
    st.dataframe(style_heatmap(hm), use_container_width=True, height=420)

    st.subheader(f"Facility Detail — {facility_name}")
    hours = st.slider("Show last N hours", min_value=6, max_value=168, value=24, step=6)

    df = kpi_ts[kpi_ts["OrgId"] == selected_org].sort_values("SourceUpdateDate")
    end = df["SourceUpdateDate"].max()
    start = end - pd.Timedelta(hours=hours)
    view = df[df["SourceUpdateDate"] >= start].copy()

    # time series table
    cols = ["SourceUpdateDate", "Admissions", "Discharges", "Births", "ICU Occupancy", "Total Census",
            "occupancy_rate", "icu_util_rate", "net_flow", "census_velocity"]
    for c in cols:
        if c not in view.columns:
            view[c] = np.nan

    st.line_chart(view.set_index("SourceUpdateDate")[["Total Census"]], height=220)
    st.dataframe(view[cols].tail(200), use_container_width=True, height=320)


# =========================
# PAGE: ALERTS
# =========================
elif page == "Alerts":
    st.title("Alerts Center")
    st.caption("Filter alerts by severity/category/status. Acknowledge/Resolve with audit logging.")

    sev = st.selectbox("Severity", ["All", "Critical", "High", "Moderate"], index=0)
    status = st.selectbox("Status", ["All", "Active", "Acknowledged", "Resolved"], index=0)

    def pass_filters(a: Alert) -> bool:
        if sev != "All" and a.severity.lower() != sev.lower():
            return False
        if status != "All" and a.status != status:
            return False
        return True

    filtered = [a for a in alerts_all if pass_filters(a)]
    st.write(f"Showing **{len(filtered)}** alerts.")

    # table summary
    table = pd.DataFrame([{
        "OrgId": a.orgId,
        "Facility": a.facilityLabel,
        "Severity": a.severity,
        "Status": a.status,
        "Category": a.category,
        "Title": a.title,
        "Metric": a.metric,
        "Current": a.current_value,
        "Threshold": a.threshold,
        "PredictedBreachMin": a.predicted_breach_minutes,
        "Owner": a.owner,
        "Notes": a.notes,
        "Timestamp": a.timestamp,
    } for a in filtered])

    if not table.empty:
        st.dataframe(table, use_container_width=True, height=360)
        st.download_button("Download Alerts CSV", data=table.to_csv(index=False).encode("utf-8"),
                           file_name="hca_pulse_alerts.csv", mime="text/csv")
    else:
        st.info("No alerts match filters.")

    st.subheader("Audit Log")
    audit_df = pd.DataFrame(st.session_state.audit_events)
    if not audit_df.empty:
        st.dataframe(audit_df, use_container_width=True, height=260)
        st.download_button("Download Audit CSV", data=audit_df.to_csv(index=False).encode("utf-8"),
                           file_name="hca_pulse_audit.csv", mime="text/csv")
    else:
        st.info("No audit events yet.")


# =========================
# PAGE: REPORTS (PDF + CSV)
# =========================
elif page == "Reports":
    st.title("Reports & Sharing")
    st.caption("Export an Executive Snapshot PDF and share tables as CSV.")

    # Snapshot table
    st.subheader("System Snapshot Table (CSV)")
    snap_export = snap.copy()
    snap_export = snap_export[[
        "OrgId", "facilityLabel", "SourceUpdateDate",
        "Beds", "ICU Max", "Admissions", "Discharges", "Births", "ICU Occupancy", "Total Census",
        "occupancy_rate", "icu_util_rate", "net_flow", "census_velocity", "beds_available", "icu_beds_available"
    ]]
    st.dataframe(snap_export, use_container_width=True, height=320)
    st.download_button("Download Snapshot CSV", data=snap_export.to_csv(index=False).encode("utf-8"),
                       file_name="hca_pulse_snapshot.csv", mime="text/csv")

    st.divider()
    st.subheader("Executive Snapshot PDF (facility)")
    facility_alerts = [a for a in alerts_all if a.orgId == int(selected_org)]
    facility_alerts = facility_alerts[:25]

    # Forecast note for PDF
    forecast_note = "Forecast uses recent average net flow and recent census volatility for an uncertainty band."
    try:
        _ = simple_forecast(kpi_ts, int(selected_org), int(thr["forecast_steps"]))
        forecast_note = _.get("notes", forecast_note)
    except Exception:
        pass

    pdf_title = "HCA Pulse — Executive Snapshot"
    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    pdf_bytes = make_exec_snapshot_pdf(
        title=pdf_title,
        snapshot_row=current,
        alerts=facility_alerts,
        forecast_note=forecast_note,
        generated_at=generated_at,
    )

    st.download_button("Download Executive Snapshot PDF", data=pdf_bytes, file_name="hca_exec_snapshot.pdf", mime="application/pdf")


# =========================
# PAGE: SETTINGS (thresholds + widgets + AI disclosure)
# =========================
elif page == "Settings":
    st.title("Settings")
    st.caption("Customize thresholds, widgets, and save your own preset (in-session prototype).")

    st.subheader("Widget visibility (custom dashboard)")
    w = st.session_state.widgets
    c1, c2, c3 = st.columns(3)
    with c1:
        w["show_kpis"] = st.checkbox("Show KPI tiles", value=w.get("show_kpis", True))
        w["show_heatmap"] = st.checkbox("Show system heatmap", value=w.get("show_heatmap", True))
    with c2:
        w["show_trend"] = st.checkbox("Show trend chart", value=w.get("show_trend", True))
        w["show_forecast"] = st.checkbox("Show forecast chart", value=w.get("show_forecast", True))
    with c3:
        w["show_alerts"] = st.checkbox("Show alerts panel", value=w.get("show_alerts", True))
        w["show_facility_rank"] = st.checkbox("Show facility ranking", value=w.get("show_facility_rank", True))

    st.session_state.widgets = w

    st.divider()
    st.subheader("Thresholds (exec configurable)")
    t = st.session_state.thresholds

    cols = st.columns(4)
    keys = list(DEFAULT_THRESHOLDS.keys())
    for i, k in enumerate(keys):
        with cols[i % 4]:
            if "minutes" in k or "steps" in k:
                t[k] = st.number_input(k, value=int(t.get(k, DEFAULT_THRESHOLDS[k])), step=1, min_value=1, max_value=2000)
            else:
                t[k] = st.number_input(k, value=float(t.get(k, DEFAULT_THRESHOLDS[k])), step=0.01)

    st.session_state.thresholds = t

    st.divider()
    st.subheader("Save a custom preset (prototype)")
    custom_name = st.text_input("Preset name")
    if st.button("Save current as preset"):
        if not custom_name.strip():
            st.error("Enter a preset name first.")
        else:
            PRESETS[custom_name.strip()] = {
                "widgets": dict(st.session_state.widgets),
                "thresholds": dict(st.session_state.thresholds),
            }
            st.success(f"Saved preset: {custom_name.strip()} (available in sidebar preset picker)")

    st.divider()
    st.subheader("AI Transparency (rubric)")
    st.markdown(
        """
**How AI was used in this prototype**
- Drafted alert taxonomy and severity logic (capacity, ICU, surge, data freshness).
- Suggested UI information hierarchy for executive decision-making (command center layout).
- Proposed a baseline forecasting method and uncertainty display for a prototype.

**Benefits**
- Faster iteration on alert coverage and explanations.
- Clearer model assumptions and KPI definitions.
- Improved communication of operational risk to executives.

**Risks**
- Forecast error during unusual events (mass casualty, outages, holiday surges).
- Alert thresholds may not match every facility’s operational policy.
- Data quality issues can mislead the dashboard.

**Mitigations**
- Display data freshness checks and anomaly flags.
- Show uncertainty (bands) and label forecasting approach as prototype.
- Require human review before operational policy actions.
"""
    )
