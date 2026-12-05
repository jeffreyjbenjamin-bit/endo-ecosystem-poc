"""Home tab: a summary of everything else in the app.

- Intelligence Summary and Key Developments from the most recent briefing
- At a glance: latest briefing, clinical trials, latest newsletter
- AI trends for the past week, month and year (src.pipelines.trends)
- Most recent search results as cards with preview images
- The 5 most recently posted open clinical trials
"""

from __future__ import annotations

import json
import re
from datetime import datetime
from html import escape
from typing import Any, Callable, Dict, List, Optional

import streamlit as st
import streamlit.components.v1 as components

from src.ui.stock_images import pick_images

_CSS = """
<style>
.home-sub { font-size:13px; color:#8a8073; margin:-6px 0 14px 0; }
.home-h { font-size:17px; font-weight:700; color:#141210; margin:4px 0 8px 0; }
.home-summary { font-size:15px; line-height:1.55; color:#1f2d3d; }
.home-stat { border:1px solid #e6dfd0; border-radius:10px; padding:10px 14px; margin-bottom:10px;
  background:#fbf8f1; }
.home-stat .k { font-size:11px; text-transform:uppercase; letter-spacing:.04em; color:#8a8073; }
.home-stat .v { font-size:22px; font-weight:700; color:#141210; line-height:1.2; }
.home-stat .d { font-size:12px; color:#5b5348; margin-top:2px; }
.home-trend-head { font-size:13px; color:#5b5348; font-style:italic; margin-bottom:8px; min-height:2.6em; }
.home-trend { margin-bottom:10px; }
.home-trend b { color:#141210; }
.home-str { display:flex; align-items:center; gap:6px; margin:3px 0 2px 0; }
.home-str .bar { flex:0 0 90px; height:6px; background:#f3eee4; border-radius:3px; overflow:hidden; }
.home-str .bar span { display:block; height:100%; background:#a8243c; border-radius:3px; }
.home-str .n { font-size:11px; color:#52514e; }
.home-chart-sub { font-size:12px; color:#8a8073; margin:-6px 0 4px 0; }
.home-trend .det { font-size:13px; color:#3a332c; line-height:1.45; }
.home-chip { display:inline-block; font-size:10px; font-weight:700; text-transform:uppercase;
  padding:1px 6px; border-radius:4px; margin-left:6px; vertical-align:1px; }
.home-chip.rising { background:#e8f6ee; color:#1e7e4a; }
.home-chip.new { background:#fff3cd; color:#8a6d00; }
.home-chip.steady { background:#f3eee4; color:#4a6078; }
.home-card { border:1px solid #e6dfd0; border-radius:10px; overflow:hidden; background:#fff;
  margin-bottom:14px; height:100%; }
.home-card .img { height:150px; background:#f3eee4 center/cover no-repeat; display:flex;
  align-items:center; justify-content:center; color:#a89c8a; font-size:30px; font-weight:700; }
.home-card .img img { width:100%; height:150px; object-fit:cover; display:block; }
.home-card .body { padding:10px 12px 12px 12px; }
.home-card .meta { font-size:11px; color:#8a8073; margin:4px 0; }
.home-card .title a { font-size:14px; font-weight:600; color:#141210; text-decoration:none;
  line-height:1.35; }
.home-card .title a:hover { text-decoration:underline; }
.home-card .snip { font-size:12.5px; color:#5b5348; line-height:1.45; }
.home-badge { display:inline-block; font-size:10px; font-weight:700; padding:1px 6px; border-radius:4px;
  background:#f1ece1; color:#5b4a2f; }
.home-badge.press { background:#fde8f1; color:#9b1d5a; }
.home-trials { width:100%; border-collapse:collapse; font-size:12.5px; }
.home-dev { display:flex; gap:14px; padding:14px 16px; margin-bottom:12px; background:#fbf8f1;
  border:1px solid #e6dfd0; border-left:3px solid #c99a2e; border-radius:4px; }
.home-dev .dev-img { flex:0 0 150px; }
.home-dev .dev-img img { width:150px; height:100px; object-fit:cover; border-radius:4px; display:block; }
.home-dev .dev-text { flex:1; min-width:0; }
.home-dev .dev-head { font-size:15px; font-weight:700; color:#141210; line-height:1.4; margin-bottom:4px; }
.home-dev .dev-body { font-size:14px; line-height:1.65; color:#1f1b17; }
.home-dev .dev-src { font-size:12px; color:#8a8073; margin-top:6px; font-style:italic; }
.home-dev .dev-src a { color:#a8243c; font-style:normal; }
@media (max-width: 640px) { .home-dev { flex-direction:column; }
  .home-dev .dev-img img { width:100%; height:160px; } }
.home-trials th { text-align:left; color:#5b5348; font-weight:600; padding:6px 8px;
  border-bottom:2px solid #e6dfd0; white-space:nowrap; }
.home-trials td { padding:7px 8px; border-bottom:1px solid #efe9dd; vertical-align:top; }
.home-trials .sub { font-size:11px; color:#8a8073; }
</style>
"""

_CITE_RE = re.compile(
    r"\s?\[\d+(?:\s*[,–-]\s*\d+)*\](?:\s*[,;]?\s*\[\d+(?:\s*[,–-]\s*\d+)*\])*"
)


def split_sections(md: str) -> Dict[str, str]:
    """{section heading: body} for a briefing's '## ' sections."""
    out: Dict[str, str] = {}
    for m in re.finditer(r"^##\s+(.+?)\s*$(.*?)(?=^##\s|\Z)", md or "", re.M | re.S):
        out[m.group(1).strip()] = m.group(2).strip()
    return out


def strip_citations(text: str) -> str:
    return _CITE_RE.sub("", text)


def key_development_blocks(body: str) -> List[str]:
    """Key Developments entries; a '*→ link*' line stays with its entry."""
    blocks = [b.strip() for b in re.split(r"\n\s*\n", body or "") if b.strip()]
    out: List[str] = []
    for b in blocks:
        if out and b.lstrip("*_ ").startswith("→"):
            out[-1] += "\n\n" + b
        else:
            out.append(b)
    return out


def _fmt_date(value: Any) -> str:
    s = str(value or "")[:10]
    try:
        return datetime.fromisoformat(s).strftime("%b %d, %Y").replace(" 0", " ")
    except ValueError:
        return s


def recent_results(
    runs: List[Dict[str, Any]], n: int = 6, sources_of: Optional[Callable] = None
) -> List[Dict[str, Any]]:
    """Newest results across the latest runs, newest publication date first."""
    seen, out = set(), []
    for run in runs:
        for s in sources_of(run) if sources_of else []:
            url = (s.get("url") or "").split("?")[0].rstrip("/").lower()
            if not url or url in seen:
                continue
            seen.add(url)
            out.append(s)
        if len(out) >= n * 3:
            break
    out.sort(key=lambda s: str(s.get("published_date") or "0000"), reverse=True)
    return out[:n]


def _img_attrs(image: Dict[str, Any]) -> str:
    """src, alt and hover credit for a free-licence topic photo."""
    return (
        f"src='{escape(str(image['url']), quote=True)}' alt='' loading='lazy' "
        f"title='Photo: {escape(str(image['credit']), quote=True)}'"
    )


def _result_card(s: Dict[str, Any], image: Optional[Dict[str, Any]]) -> str:
    url = escape(s.get("url") or "", quote=True)
    title = escape(re.sub(r"\s+", " ", s.get("title") or "Untitled"))
    source = escape(s.get("source_name") or "")
    initial = escape((s.get("source_name") or "?")[:1].upper())
    img = (
        f"<div class='img'><img {_img_attrs(image)} "
        "onerror=\"this.parentNode.textContent='"
        f"{initial}'\"></div>"
        if image
        else f"<div class='img'>{initial}</div>"
    )
    badge = (
        "<span class='home-badge press'>Press Release</span>"
        if s.get("is_press_release")
        else f"<span class='home-badge'>{source or 'Web'}</span>"
    )
    date = _fmt_date(s.get("published_date")) or "date unknown"
    snip = escape((s.get("snippet") or "").replace("\n", " ")[:190])
    return (
        f"<div class='home-card'>{img}<div class='body'>{badge}"
        f"<div class='meta'>{date}</div>"
        f"<div class='title'><a href='{url}' target='_blank' rel='noopener'>{title}</a></div>"
        f"<div class='snip'>{snip}</div></div></div>"
    )


def _stat(label: str, value: str, detail: str = "") -> str:
    return (
        f"<div class='home-stat'><div class='k'>{escape(label)}</div>"
        f"<div class='v'>{escape(value)}</div>"
        + (f"<div class='d'>{detail}</div>" if detail else "")
        + "</div>"
    )


def _trials_table(trials: List[Dict[str, Any]]) -> str:
    """Compact list for the right column: ID, Date (first posted), Title."""
    rows = []
    for t in trials:
        new = " <span class='home-chip new'>New</span>" if t.get("is_new") else ""
        rows.append(
            "<tr>"
            f"<td><a href='{escape(t['url'], quote=True)}' target='_blank' "
            f"rel='noopener'><b>{escape(t['id'])}</b></a></td>"
            f"<td style='white-space:nowrap'>{escape(_fmt_date(t.get('first_posted')) or '—')}</td>"
            f"<td>{escape(t['title'])}{new}</td>"
            "</tr>"
        )
    return (
        "<table class='home-trials'><thead><tr><th>ID</th><th>Date</th><th>Title</th>"
        f"</tr></thead><tbody>{''.join(rows)}</tbody></table>"
    )


_LINK_RE = re.compile(r"\[([^\]]+)\]\((https?://[^)\s]+)\)")


def reference_urls(md: str) -> Dict[int, str]:
    """{N: url} from a briefing's References section."""
    refs = split_sections(md).get("References", "")
    out: Dict[int, str] = {}
    for m in re.finditer(r"^\s*\[(\d+)\].*?(https?://\S+)", refs, re.M):
        out[int(m.group(1))] = m.group(2).rstrip(").,")
    return out


def parse_link_line(line: str) -> tuple:
    """(text, url) from a '*→ ...*' line.

    Handles '[text](url)' and the 'text(url)' form the model sometimes writes,
    including URLs that contain parentheses.
    """
    s = line.strip().strip("*_ ").lstrip("→").strip().rstrip("*_ ")
    i = s.find("http")
    if i < 0:
        return s, ""
    url = s[i:].split()[0]
    while url.endswith(")") and url.count(")") > url.count("("):
        url = url[:-1]
    text = s[:i].rstrip("(").rstrip().rstrip("]").lstrip("[").strip()
    return text, url


def parse_development(
    block: str, refs: Optional[Dict[int, str]] = None
) -> Dict[str, str]:
    """Split a Key Developments entry into headline, body, link text and URL.

    The URL is the entry's "→ link" line, or else the first cited reference.
    """
    link_text, url = "", ""
    lines = block.splitlines()
    body_lines = []
    for line in lines:
        if line.strip().lstrip("*_ ").startswith("→"):
            link_text, url = parse_link_line(line)
        else:
            body_lines.append(line)
    body = " ".join(" ".join(body_lines).split())
    if not url and refs:
        cite = re.search(r"\[(\d+)\]", body)
        if cite:
            url = refs.get(int(cite.group(1)), "")
    m = re.match(r"\*\*(.+?)\*\*\s*(.*)", body)
    headline, rest = (m.group(1), m.group(2)) if m else ("", body)
    return {
        "headline": strip_citations(headline).strip(),
        "body": strip_citations(rest).strip(),
        "link_text": link_text.strip(),
        "url": url,
    }


def _inline(text: str) -> str:
    """Escape, then allow **bold**, *italic* and [text](url) links."""
    html = escape(text)
    html = _LINK_RE.sub(
        lambda m: f"<a href='{m.group(2)}' target='_blank' rel='noopener'>{m.group(1)}</a>",
        html,
    )
    html = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", html)
    return re.sub(r"(?<!\w)\*(.+?)\*(?!\w)", r"<em>\1</em>", html)


def _dev_card(d: Dict[str, str], image: Optional[Dict[str, Any]]) -> str:
    """A Key Developments card in the briefing's style, with a topic photo."""
    url = escape(d["url"], quote=True)
    img = ""
    if image:
        img = (
            f"<a class='dev-img' href='{url}' target='_blank' rel='noopener'>"
            f"<img {_img_attrs(image)} "
            "onerror=\"this.closest('.dev-img').remove()\">"
            "</a>"
        )
    head = (
        f"<div class='dev-head'>{_inline(d['headline'])}</div>" if d["headline"] else ""
    )
    src = ""
    if d["url"]:
        label = _inline(d["link_text"]) if d["link_text"] else "Read the source"
        src = (
            f"<div class='dev-src'>→ <a href='{url}' target='_blank' rel='noopener'>"
            f"{label}</a></div>"
        )
    return (
        f"<div class='home-dev'>{img}<div class='dev-text'>{head}"
        f"<div class='dev-body'>{_inline(d['body'])}</div>{src}</div></div>"
    )


def _briefing_html(md: str, title: str, meta: str, kind: str = "briefing") -> str:
    from src.common.email_briefing import render_newsletter_html

    return render_newsletter_html(title=title, meta=meta, briefing_md=md, kind=kind)


@st.dialog("Latest Intelligence Briefing", width="large")
def _briefing_dialog(run: Dict[str, Any]) -> None:
    meta = (
        f"Run #{run['id']} · {_fmt_date(run.get('run_ts'))} · "
        f"{run.get('n_scored') or 0} sources"
    )
    components.html(
        _briefing_html(run.get("briefing_text") or "", "Intelligence Briefing", meta),
        height=720,
        scrolling=True,
    )


@st.dialog("Latest Endometriosis News", width="large")
def _newsletter_dialog(nl: Dict[str, Any], open_editor: Callable) -> None:
    title = nl.get("title") or "Endometriosis News"
    meta = "Endometriosis News · " + _fmt_date(
        nl.get("updated_ts") or nl.get("created_ts")
    )
    components.html(
        _briefing_html(nl.get("content_md") or "", title, meta, kind="newsletter"),
        height=680,
        scrolling=True,
    )
    # A button in a dialog reruns only the dialog; rerun the whole app so the
    # page switches to the editor and the dialog closes.
    if open_editor and st.button("✏️ Edit this newsletter", key="home_nl_edit"):
        open_editor(nl["id"])
        st.rerun()


# Reference palette (dataviz skill): categorical slots 1-3 and the blue sequential ramp.
# Brand chart palette (from the Evidence Gap color reference), checked with the
# dataviz palette rules: crimson, gold, plum pass lightness, chroma, colorblind
# (all pairs dE >= 18.5) and normal-vision (>= 19.6) checks; gold is below 3:1 on
# ivory, so charts keep a legend and the Chart data table.
SERIES = {
    "Articles": "#a8243c",
    "Press releases": "#c99a2e",
    "Clinical trials": "#7a52b0",
}
# Sequential single-hue crimson ramp, light (near zero) to dark (most).
SEQ_RAMP = ["#f6e1e5", "#ecbdc6", "#dd909f", "#c95e75", "#a8243c", "#831a2f", "#5a0f1f"]
_TEXT_2 = "#5b5348"
_GRID = "#e6dfd0"


def _month_label(key: str) -> str:
    try:
        return datetime.strptime(key, "%Y-%m").strftime("%b %y")
    except ValueError:
        return key


def trend_month_counts(
    trends: List[Dict[str, Any]], months: List[str]
) -> List[Dict[str, Any]]:
    """Supporting items per trend per month (zeros kept) for the heatmap."""
    rows = []
    for t in trends:
        counts: Dict[str, int] = {}
        for e in t.get("evidence") or []:
            counts[e["date"][:7]] = counts.get(e["date"][:7], 0) + 1
        for m in months:
            rows.append({"trend": t["title"], "month": m, "count": counts.get(m, 0)})
    return rows


def _activity_chart(activity: List[Dict[str, Any]]):
    import altair as alt
    import pandas as pd

    df = pd.DataFrame(activity)
    df["label"] = df["month"].map(_month_label)
    order = list(dict.fromkeys(df["label"]))
    kinds = list(SERIES)
    return (
        alt.Chart(df)
        .mark_bar(stroke="#ffffff", strokeWidth=1, cornerRadius=2)
        .encode(
            x=alt.X(
                "label:N",
                sort=order,
                title=None,
                axis=alt.Axis(
                    labelAngle=0, labelColor=_TEXT_2, ticks=False, domainColor=_GRID
                ),
            ),
            y=alt.Y(
                "sum(count):Q",
                title="Items",
                axis=alt.Axis(
                    grid=True,
                    gridColor=_GRID,
                    labelColor=_TEXT_2,
                    titleColor=_TEXT_2,
                    domain=False,
                    ticks=False,
                    tickCount=4,
                ),
            ),
            color=alt.Color(
                "kind:N",
                sort=kinds,
                scale=alt.Scale(domain=kinds, range=list(SERIES.values())),
                legend=alt.Legend(title=None, orient="top", labelColor=_TEXT_2),
            ),
            order=alt.Order("kind_order:Q"),
            tooltip=[
                alt.Tooltip("label:N", title="Month"),
                alt.Tooltip("kind:N", title="Type"),
                alt.Tooltip("count:Q", title="Items"),
            ],
        )
        .transform_calculate(kind_order=f"indexof({json.dumps(kinds)}, datum.kind)")
        .properties(height=260)
    )


def _heatmap(rows: List[Dict[str, Any]], months: List[str]):
    import altair as alt
    import pandas as pd

    df = pd.DataFrame(rows)
    df["label"] = df["month"].map(_month_label)
    order = [_month_label(m) for m in months]
    trends = list(dict.fromkeys(df["trend"]))
    return (
        alt.Chart(df)
        .mark_rect(stroke="#ffffff", strokeWidth=2, cornerRadius=3)
        .encode(
            x=alt.X(
                "label:N",
                sort=order,
                title=None,
                axis=alt.Axis(
                    labelAngle=0, labelColor=_TEXT_2, ticks=False, domain=False
                ),
            ),
            y=alt.Y(
                "trend:N",
                sort=trends,
                title=None,
                axis=alt.Axis(
                    labelColor="#0b0b0b", labelLimit=230, ticks=False, domain=False
                ),
            ),
            color=alt.Color(
                "count:Q",
                title="Sources",
                scale=alt.Scale(range=SEQ_RAMP, domainMin=0),
                legend=alt.Legend(
                    orient="top",
                    labelColor=_TEXT_2,
                    titleColor=_TEXT_2,
                    gradientLength=160,
                ),
            ),
            tooltip=[
                alt.Tooltip("trend:N", title="Trend"),
                alt.Tooltip("label:N", title="Month"),
                alt.Tooltip("count:Q", title="Supporting sources"),
            ],
        )
        .properties(height=max(150, 44 * len(trends)))
    )


def _strength_bar(n: int, top: int) -> str:
    """Thin inline bar: how many collected items support a trend (vs the window's top)."""
    if not n:
        return ""
    pct = max(6, round(100 * n / max(top, 1)))
    return (
        f"<div class='home-str' title='{n} supporting sources'>"
        f"<span class='bar'><span style='width:{pct}%'></span></span>"
        f"<span class='n'>{n} source{'s' if n != 1 else ''}</span></div>"
    )


def _render_trends() -> None:
    from src.pipelines.trends import WINDOWS, generate_trends, load_trends
    from src.services import ai_service as ai

    with st.container(border=True, key="home_trends"):
        head_l, head_r = st.columns([4, 1], vertical_alignment="center")
        head_l.markdown(
            "<div class='home-h'>✨ AI trend analysis</div>", unsafe_allow_html=True
        )
        refresh = head_r.button(
            "🔄 Refresh analysis",
            key="home_trends_refresh",
            use_container_width=True,
            help="Re-analyze everything collected (briefings, evidence library and "
            f"clinical trials) with {ai.provider_status('trends')}. Takes about 30–90 "
            "seconds. Also runs after each daily briefing.",
        )
        if refresh:
            with st.spinner(f"Analyzing trends with {ai.provider_status('trends')}…"):
                try:
                    generate_trends()
                except Exception as exc:
                    st.error(f"Trend analysis failed: {exc}")
        data = load_trends()
        if not data:
            st.caption(
                "No analysis yet. Click **Refresh analysis** to analyze the top trends "
                "of the past week, month and year."
            )
            return
        windows = data.get("windows") or {}
        # ── Charts ──────────────────────────────────────────────
        activity = data.get("activity") or []
        year_trends = [
            t
            for t in (windows.get("year") or {}).get("trends") or []
            if t.get("evidence")
        ]
        if activity or year_trends:
            months = list(dict.fromkeys(a["month"] for a in activity))
            c1, c2 = st.columns([1.25, 1], gap="large")
            if year_trends and months:
                rows = trend_month_counts(year_trends, months)
                with c1:
                    st.markdown(
                        "<div class='home-h' style='font-size:15px'>Past-year trends "
                        "by month</div><div class='home-chart-sub'>Supporting sources "
                        "per trend each month (darker = more)</div>",
                        unsafe_allow_html=True,
                    )
                    st.altair_chart(_heatmap(rows, months), use_container_width=True)
            if activity:
                with c2:
                    st.markdown(
                        "<div class='home-h' style='font-size:15px'>What's being "
                        "published</div><div class='home-chart-sub'>Items collected per "
                        "month by type</div>",
                        unsafe_allow_html=True,
                    )
                    st.altair_chart(_activity_chart(activity), use_container_width=True)
            with st.expander("Chart data"):
                import pandas as pd

                if year_trends and months:
                    st.dataframe(
                        pd.DataFrame(trend_month_counts(year_trends, months)).pivot(
                            index="trend", columns="month", values="count"
                        ),
                        use_container_width=True,
                    )
                if activity:
                    st.dataframe(
                        pd.DataFrame(activity).pivot(
                            index="kind", columns="month", values="count"
                        ),
                        use_container_width=True,
                    )

        # ── Top trends per window, under the charts ─────────────
        cols = st.columns(3, gap="medium")
        for col, (key, label, _days) in zip(cols, WINDOWS):
            w = windows.get(key) or {}
            n = (data.get("counts") or {}).get(key, 0)
            top = max([t.get("n_evidence", 0) for t in w.get("trends") or []] + [0])
            html = [
                f"<div class='home-h' style='font-size:15px'>{label} "
                f"<span style='font-weight:400;color:#8a8073;font-size:12px'>"
                f"· {n} items</span></div>",
                f"<div class='home-trend-head'>{escape(w.get('headline', ''))}</div>",
            ]
            for t in w.get("trends") or []:
                sig = t.get("signal", "")
                chip = (
                    f"<span class='home-chip {escape(sig)}'>{escape(sig)}</span>"
                    if sig in ("rising", "new", "steady")
                    else ""
                )
                html.append(
                    f"<div class='home-trend'><b>{escape(t['title'])}</b>{chip}"
                    f"{_strength_bar(t.get('n_evidence', 0), top)}"
                    f"<div class='det'>{escape(t.get('detail', ''))}</div></div>"
                )
            col.markdown("".join(html), unsafe_allow_html=True)

        model = data.get("model", "")
        st.caption(
            f"Analyzed {_fmt_date(data.get('generated_at'))} "
            f"{str(data.get('generated_at', ''))[11:16]} UTC by "
            f"{ai.model_name(model) if str(model).startswith('claude') else model} "
            "from Intelligence Briefing results, the evidence library and clinical "
            "trials. Source counts come from the collected items each trend cites. "
            "Check important points against the sources."
        )


def render_tab(deps: Dict[str, Any]) -> None:
    """
    deps:
      load_runs(limit) -> saved briefing runs, newest first
      sources_of(run) -> list of source dicts for a run
      load_newsletters(limit) -> newsletters, newest first
      open_newsletter(nid) -> on_click callback opening the editor, or None to
        hide the Edit button (users who aren't Admins)
    """
    from src.pipelines.clinical_trials import load_trials

    st.markdown(_CSS, unsafe_allow_html=True)
    runs = deps["load_runs"](10)
    latest = runs[0] if runs else None

    sub = "Your endometriosis intelligence at a glance"
    if latest:
        sub += f" · latest briefing {_fmt_date(latest.get('run_ts'))}"
    st.markdown(f"<div class='home-sub'>{sub}</div>", unsafe_allow_html=True)

    # ── Summary + key developments | at a glance ─────────────────
    left, right = st.columns([2.1, 1], gap="large")
    with left:
        if not latest:
            st.info(
                "No Intelligence Briefing yet. Run one in **Build Intelligence Briefing**."
            )
        else:
            text = latest.get("briefing_text") or ""
            sections = split_sections(text)
            summary = sections.get("Intelligence Summary", "")
            with st.container(border=True, key="home_summary"):
                st.markdown(
                    "<div class='home-h'>Intelligence Summary</div>",
                    unsafe_allow_html=True,
                )
                st.markdown(
                    (
                        f"<div class='home-summary'>{escape(strip_citations(summary))}</div>"
                        if summary
                        else "_No summary in this briefing._"
                    ),
                    unsafe_allow_html=True,
                )
            devs = [
                parse_development(b, reference_urls(text))
                for b in key_development_blocks(sections.get("Key Developments", ""))
            ]
            if devs:
                st.markdown(
                    "<div class='home-h'>Key Developments</div>", unsafe_allow_html=True
                )
                photos = pick_images(
                    [{"headline": d["headline"], "body": d["body"]} for d in devs]
                )
                st.markdown(
                    "".join(_dev_card(d, ph) for d, ph in zip(devs, photos)),
                    unsafe_allow_html=True,
                )

    trials_data = load_trials() or {}
    trials = trials_data.get("trials") or []
    with right:
        st.markdown("<div class='home-h'>At a glance</div>", unsafe_allow_html=True)
        if latest:
            n_src = latest.get("n_scored") or 0
            st.markdown(
                _stat(
                    "Latest Intelligence Briefing",
                    _fmt_date(latest.get("run_ts")),
                    f"Run #{latest['id']} · {n_src} sources · "
                    f"{len(runs)} recent briefings",
                ),
                unsafe_allow_html=True,
            )
            if st.button(
                "📰 Open latest Intelligence Briefing",
                key="home_open_brief",
                use_container_width=True,
            ):
                _briefing_dialog(latest)
        nls = deps["load_newsletters"](1)
        if nls:
            nl = nls[0]
            st.markdown(
                _stat(
                    "Latest Endometriosis News",
                    _fmt_date(nl.get("updated_ts") or nl.get("created_ts")),
                    escape(nl.get("title") or "Untitled"),
                ),
                unsafe_allow_html=True,
            )
            if st.button(
                "📝 Open latest Endometriosis News",
                key="home_open_nl",
                use_container_width=True,
            ):
                _newsletter_dialog(nl, deps["open_newsletter"])

        n_new = sum(1 for t in trials if t.get("is_new"))
        n_co = sum(1 for t in trials if t.get("is_company"))
        st.markdown(
            _stat(
                "Open US clinical trials",
                str(len(trials)) if trials else "—",
                (
                    f"{n_new} new · {n_co} company-sponsored"
                    if trials
                    else "They load automatically each day"
                ),
            ),
            unsafe_allow_html=True,
        )
        if trials:
            newest = sorted(
                trials,
                key=lambda t: (t.get("first_posted") or "", t["id"]),
                reverse=True,
            )[:5]
            st.markdown(
                "<div class='home-h' style='font-size:15px;margin-top:6px'>"
                "Most recent clinical trials</div>" + _trials_table(newest),
                unsafe_allow_html=True,
            )
            st.caption(
                "Most recently posted · all trials are in the Clinical Trials tab."
            )

    # ── AI trends ────────────────────────────────────────────────
    _render_trends()

    # ── Recent search results ───────────────────────────────────
    results = recent_results(runs, 6, deps["sources_of"])
    if results:
        st.markdown(
            "<div class='home-h' style='margin-top:10px'>Recent search results</div>",
            unsafe_allow_html=True,
        )
        photos = pick_images(
            [
                {"headline": s.get("title", ""), "body": s.get("snippet", "")}
                for s in results
            ]
        )
        for row_start in range(0, len(results), 3):
            cols = st.columns(3, gap="small")
            for col, s, ph in zip(
                cols,
                results[row_start : row_start + 3],
                photos[row_start : row_start + 3],
            ):
                col.markdown(_result_card(s, ph), unsafe_allow_html=True)
        st.caption(
            "Photos are illustrative, matched to each article's topic: public-domain "
            "and CC0 images from [Wikimedia Commons](https://commons.wikimedia.org) "
            "(National Cancer Institute, NIH, FDA, U.S. Air Force and others). Hover "
            "a photo for its credit."
        )
