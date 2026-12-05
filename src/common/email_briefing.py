"""
email_briefing.py — Send AI/intelligence briefings via SMTP.

Required .env vars:
    EMAIL_SMTP_HOST      e.g. smtp.gmail.com
    EMAIL_SMTP_PORT      e.g. 587
    EMAIL_FROM           sender address, e.g. noreply@yourdomain.com
    EMAIL_PASSWORD       SMTP password / app password / API key

Optional:
    EMAIL_USERNAME       SMTP login, when it differs from EMAIL_FROM (sending
                         services such as Azure Communication Services or
                         SendGrid use a separate login); defaults to EMAIL_FROM
    EMAIL_FROM_NAME      display name shown in the inbox, e.g. Endometriosis News
    EMAIL_REPLY_TO       where replies go (a monitored inbox for a no-reply sender)
    EMAIL_DEFAULT_TO     pre-fill recipient
"""

from __future__ import annotations

import base64
import os
import re
import smtplib
import textwrap
from dataclasses import dataclass
from email.mime.image import MIMEImage
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from email.utils import formataddr, formatdate, make_msgid
from pathlib import Path
from typing import Dict, List, Optional

from dotenv import load_dotenv

_REPO_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(_REPO_ROOT / ".env", override=True)

# Publication names and the brand logo shown at the top of every email/preview.
NEWSLETTER_NAME = "Endometriosis News"
BRIEFING_NAME = "Endometriosis Intelligence Briefing"
LOGO_PATH = _REPO_ROOT / "src" / "ui" / "static" / "evidence_gap_logo_email.png"
LOGO_CID = "evidence-gap-logo"
# Newsletter body text (Calibri; Carlito is its metric-compatible open twin).
NEWSLETTER_FONT = "Calibri, Carlito, 'Segoe UI', Arial, sans-serif"


def newsletter_subject(title: str) -> str:
    """Email subject for Endometriosis News (no doubled name, no dashes)."""
    title = (title or "").strip() or NEWSLETTER_NAME
    if title.lower() == NEWSLETTER_NAME.lower():
        return NEWSLETTER_NAME
    return f"{NEWSLETTER_NAME}: {title}"  # voice guide: no em dashes


def _logo_data_uri() -> str:
    """The logo inline (for in-app previews, which can't use email attachments)."""
    try:
        data = base64.b64encode(LOGO_PATH.read_bytes()).decode("ascii")
        return f"data:image/png;base64,{data}"
    except OSError:
        return ""


@dataclass
class SMTPConfig:
    host: str
    port: int
    from_addr: str
    password: str
    default_to: str
    username: str = ""  # SMTP login; empty means from_addr
    from_name: str = ""  # display name in the From header
    reply_to: str = ""

    @property
    def login(self) -> str:
        return self.username or self.from_addr


def load_smtp_config() -> Optional[SMTPConfig]:
    load_dotenv(_REPO_ROOT / ".env", override=True)
    host = os.getenv("EMAIL_SMTP_HOST", "").strip()
    port_str = os.getenv("EMAIL_SMTP_PORT", "587").strip()
    from_addr = os.getenv("EMAIL_FROM", "").strip()
    password = os.getenv("EMAIL_PASSWORD", "").strip()
    default_to = os.getenv("EMAIL_DEFAULT_TO", "").strip()
    username = os.getenv("EMAIL_USERNAME", "").strip()
    from_name = os.getenv("EMAIL_FROM_NAME", "").strip()
    reply_to = os.getenv("EMAIL_REPLY_TO", "").strip()

    if not (host and from_addr and password):
        return None

    try:
        port = int(port_str)
    except ValueError:
        port = 587

    return SMTPConfig(
        host=host,
        port=port,
        from_addr=from_addr,
        password=password,
        default_to=default_to,
        username=username,
        from_name=from_name,
        reply_to=reply_to,
    )


def smtp_configured() -> bool:
    return load_smtp_config() is not None


# ── Reference URL extraction ──────────────────────────────────────────────────


def _parse_reference_urls(briefing_md: str) -> Dict[int, str]:
    """Return {citation_number: url} from the ## References section."""
    urls: Dict[int, str] = {}
    in_refs = False
    for line in briefing_md.splitlines():
        if re.match(r"^##\s+References", line):
            in_refs = True
            continue
        if in_refs:
            if line.startswith("## "):
                break
            m = re.match(r"^\[(\d+)\].*?(https?://\S+)", line)
            if m:
                urls[int(m.group(1))] = m.group(2).rstrip(".,)")
    return urls


# ── Markdown → HTML ───────────────────────────────────────────────────────────


def _linkify_citations(text: str, ref_urls: Dict[int, str]) -> str:
    """Replace [N] with a linked superscript where a URL is known."""

    def _replace(m: re.Match) -> str:
        n = int(m.group(1))
        url = ref_urls.get(n)
        if url:
            return f'<a href="{url}" style="color:#a8243c;font-size:11px;vertical-align:super">[{n}]</a>'
        return m.group(0)

    return re.sub(r"\[(\d+)\]", _replace, text)


def _md_inline(text: str) -> str:
    """Apply inline Markdown: bold, italic, links."""
    # Links: [text](url)
    text = re.sub(
        r"\[([^\]]+)\]\((https?://[^\)]+)\)",
        r'<a href="\2" style="color:#a8243c">\1</a>',
        text,
    )
    # Bold
    text = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", text)
    # Italic (→ links)
    text = re.sub(r"\*(.+?)\*", r"<em>\1</em>", text)
    return text


# Sections whose paragraph blocks get card treatment (same as Key Developments)
_CARD_SECTIONS = {
    "Key Developments",
    "Industry & Company News",
    "New Clinical Trials",
    "Diagnostics",
    "Therapeutics",
    "Epidemiology",
    "Clinical & Regulatory Highlights",
    "Emerging Research Themes",
    "What to Watch",
}


def _markdown_to_html(md: str, ref_urls: Dict[int, str]) -> str:
    """
    Convert briefing Markdown to styled HTML blocks.

    Key Developments entries (paragraph blocks with **Headline** [N] … *→ link*)
    get rendered as visual cards.
    """
    lines = md.splitlines()
    out: List[str] = []
    i = 0
    in_key_dev = False  # accumulating paragraph blocks for card rendering
    in_card_section = False  # a key-dev-section div is open
    in_list = False
    pending_block: List[str] = []

    def _flush_key_dev_block(block: List[str]) -> None:
        """Render a Key Developments paragraph block as an HTML card."""
        raw = " ".join(block).strip()
        if not raw:
            return

        # Extract trailing italic link line  *→ ...*
        link_html = ""
        link_match = re.search(r"\*→\s*(.+?)\*\s*$", raw)
        if link_match:
            link_html = _md_inline("*→ " + link_match.group(1) + "*")
            raw = raw[: link_match.start()].strip()

        # Apply citation links + inline formatting
        raw = _linkify_citations(raw, ref_urls)
        raw = _md_inline(raw)

        out.append(
            f'<div class="dev-entry">'
            f'<div class="dev-body">{raw}</div>'
            + (f'<div class="dev-source">{link_html}</div>' if link_html else "")
            + "</div>"
        )

    def _close_card_section() -> None:
        nonlocal in_key_dev, in_card_section, pending_block
        if pending_block:
            _flush_key_dev_block(pending_block)
            pending_block = []
        if in_card_section:
            out.append("</div>")
            in_card_section = False
        in_key_dev = False

    def _close_list() -> None:
        nonlocal in_list
        if in_list:
            out.append("</ul>")
            in_list = False

    while i < len(lines):
        line = lines[i].rstrip()

        # Section headings
        if line.startswith("### "):
            _close_list()
            _close_card_section()
            text = _md_inline(line[4:])
            out.append(f"<h3>{text}</h3>")
            i += 1
            continue

        if line.startswith("## "):
            _close_list()
            _close_card_section()
            section = line[3:].strip()
            text = _md_inline(section)
            out.append(f"<h2>{text}</h2>")
            if section in _CARD_SECTIONS:
                in_key_dev = True
                in_card_section = True
                out.append('<div class="key-dev-section">')
            i += 1
            continue

        if line.startswith("# "):
            _close_list()
            _close_card_section()
            text = _md_inline(line[2:])
            out.append(f"<h1>{text}</h1>")
            i += 1
            continue

        # Horizontal rule
        if re.match(r"^-{3,}$", line):
            _close_list()
            _close_card_section()
            out.append("<hr>")
            i += 1
            continue

        # Blank line — flush pending card block but keep section open
        if not line.strip():
            _close_list()
            if in_key_dev and pending_block:
                _flush_key_dev_block(pending_block)
                pending_block = []
            i += 1
            continue

        # Key Developments — accumulate paragraph block lines
        if in_key_dev:
            pending_block.append(line)
            i += 1
            continue

        # Bullet list
        if line.startswith(("- ", "* ")):
            if not in_list:
                out.append("<ul>")
                in_list = True
            item = _linkify_citations(_md_inline(line[2:]), ref_urls)
            out.append(f"<li>{item}</li>")
            i += 1
            continue

        # Numbered list (references section)
        ref_m = re.match(r"^\[(\d+)\]\s+(.+)$", line)
        if ref_m:
            _close_list()
            n = ref_m.group(1)
            body = _linkify_citations(_md_inline(ref_m.group(2)), ref_urls)
            out.append(
                f'<p style="font-size:12px;color:#555;margin:4px 0">'
                f"<strong>[{n}]</strong> {body}</p>"
            )
            i += 1
            continue

        # Plain paragraph
        _close_list()
        text = _linkify_citations(_md_inline(line), ref_urls)
        out.append(f"<p>{text}</p>")
        i += 1

    _close_list()
    _close_card_section()

    return "\n".join(out)


# ── HTML email builder ────────────────────────────────────────────────────────

_NEW_SINCE_BLOCK_TMPL = """\
<div class="new-since">
  <div class="new-since-label">&#x1F195; New Since Last Report</div>
  <p style="font-size:13px;color:#3a2f26;margin:6px 0 8px 0">
    The following sources were not included in the previous briefing:
  </p>
  <ul>
    {items}
  </ul>
</div>"""


def _build_html(
    title: str,
    meta: str,
    briefing_md: str,
    new_items: Optional[List[Dict]] = None,
    kind: str = "briefing",
    logo_src: Optional[str] = None,
) -> str:
    """kind: "briefing" (Intelligence Briefing) or "newsletter" (Endometriosis
    News: Calibri body text). logo_src: image URL for the logo; defaults to an
    inline data URI (previews); emails pass "cid:..." for the attached logo."""
    is_newsletter = kind == "newsletter"
    eyebrow = NEWSLETTER_NAME if is_newsletter else BRIEFING_NAME
    footer_note = (
        "This newsletter is intended for research and professional use only."
        if is_newsletter
        else "This briefing is intended for research and professional use only."
    )
    logo = logo_src if logo_src is not None else _logo_data_uri()
    logo_block = (
        f'<div class="brand"><img src="{logo}" width="200" '
        'alt="Endometriosis Evidence Gap: Making sense of what\'s missing"></div>'
        if logo
        else ""
    )
    newsletter_css = (
        f"""
          /* Endometriosis News: Calibri body text */
          .body p, .body li, .body td, .body blockquote, .dev-body {{
            font-family:{NEWSLETTER_FONT}; font-size:15px; }}"""
        if is_newsletter
        else ""
    )
    ref_urls = _parse_reference_urls(briefing_md)
    body_html = _markdown_to_html(briefing_md, ref_urls)

    new_since_block = ""
    if new_items:
        li_parts = []
        for item in new_items:
            t = item.get("title", "Untitled")
            u = item.get("url", "")
            if u:
                li_parts.append(f'<li><a href="{u}" style="color:#a8243c">{t}</a></li>')
            else:
                li_parts.append(f"<li>{t}</li>")
        new_since_block = _NEW_SINCE_BLOCK_TMPL.format(items="\n    ".join(li_parts))

    return textwrap.dedent(
        f"""\
        <!DOCTYPE html>
        <html lang="en">
        <head>
        <meta charset="utf-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <style>
          /* Reset */
          body {{ margin:0; padding:0; background:#f3eee4;
                 font-family:Georgia,'Times New Roman',serif; }}
          /* Wrapper */
          .wrapper {{ max-width:680px; margin:32px auto 48px;
                      background:#ffffff; border-radius:8px; overflow:hidden;
                      box-shadow:0 2px 16px rgba(0,0,0,0.10); }}
          /* Header */
          .header {{ background:#141210; padding:28px 36px 22px;
                     border-bottom:3px solid #c99a2e; }}
          .header-eyebrow {{ color:#c99a2e; font-size:11px; text-transform:uppercase;
                             letter-spacing:0.10em; font-family:Arial,sans-serif;
                             margin-bottom:6px; }}
          .header-title {{ color:#ffffff; font-size:24px; font-weight:bold;
                           line-height:1.25; margin:0 0 6px 0; }}
          .header-meta {{ color:#d9c9a3; font-size:12px;
                          font-family:Arial,sans-serif; margin:0; }}
          /* New-since bar */
          .new-since {{ background:#f8f0dc; border-left:4px solid #c99a2e;
                        padding:16px 24px; margin:0; }}
          .new-since-label {{ font-size:10px; text-transform:uppercase;
                              letter-spacing:0.10em; color:#a8243c;
                              font-family:Arial,sans-serif; font-weight:bold; }}
          .new-since ul {{ margin:4px 0 0 0; padding-left:20px; }}
          .new-since li {{ font-size:13px; color:#3a2f26; margin-bottom:4px; }}
          .new-since a {{ color:#a8243c; }}
          /* Body */
          .body {{ padding:28px 36px 36px; }}
          h1 {{ font-size:20px; color:#141210; border-bottom:2px solid #a8243c;
                padding-bottom:8px; margin:0 0 6px 0; }}
          h2 {{ font-size:12px; color:#141210; margin:32px 0 14px 0;
                text-transform:uppercase; letter-spacing:0.07em;
                border-bottom:1px solid #e2d3a8; padding-bottom:5px;
                font-family:Arial,sans-serif; }}
          h3 {{ font-size:14px; color:#7f1a2d; margin:18px 0 4px 0; }}
          p {{ font-size:14px; line-height:1.7; color:#2b2621; margin:0 0 10px 0; }}
          ul {{ margin:0 0 12px 0; padding-left:22px; }}
          li {{ font-size:14px; line-height:1.65; color:#2b2621; margin-bottom:6px; }}
          a {{ color:#a8243c; }}
          strong {{ color:#141210; }}
          hr {{ border:none; border-top:1px solid #e6dfd0; margin:24px 0; }}
          /* Key Developments cards */
          .key-dev-section {{ margin:0; }}
          .dev-entry {{ padding:16px 20px; margin-bottom:12px;
                        background:#fbf8f1; border:1px solid #e6dfd0;
                        border-left:3px solid #c99a2e; border-radius:4px; }}
          .dev-body {{ font-size:14px; line-height:1.72; color:#1f1b17;
                       margin:0 0 8px 0; }}
          .dev-source {{ font-size:12px; color:#8a8073;
                         font-family:Arial,sans-serif; margin:0; }}
          .dev-source a {{ color:#a8243c; font-style:normal; }}
          /* Footer */
          .footer {{ background:#fbf8f1; border-top:1px solid #e6dfd0;
                     padding:16px 36px; font-size:11px; color:#999;
                     font-family:Arial,sans-serif; }}
          .footer a {{ color:#a8243c; }}
          /* Brand logo band */
          .brand {{ background:#ffffff; text-align:center; padding:22px 36px 16px;
                    border-bottom:1px solid #e6dfd0; }}
          .brand img {{ width:200px; max-width:60%; height:auto; display:inline-block; }}
          {newsletter_css}
        </style>
        </head>
        <body>
        <div class="wrapper">

          {logo_block}

          <div class="header">
            <div class="header-eyebrow">{eyebrow}</div>
            <div class="header-title">{title}</div>
            <div class="header-meta">{meta}</div>
          </div>

          {new_since_block}

          <div class="body">
            {body_html}
          </div>

          <div class="footer">
            Generated by <strong>Evidence Gap</strong> &nbsp;·&nbsp; Bold Wave Productions<br>
            {footer_note}
          </div>

        </div>
        </body>
        </html>
    """
    )


def _build_plain(
    title: str,
    meta: str,
    briefing_md: str,
    new_items: Optional[List[Dict]] = None,
) -> str:
    parts = [f"{title}\n{meta}\n"]
    if new_items:
        parts.append("NEW SINCE LAST REPORT")
        parts.append("-" * 30)
        for item in new_items:
            t = item.get("title", "Untitled")
            u = item.get("url", "")
            parts.append(f"  • {t}" + (f"\n    {u}" if u else ""))
        parts.append("")
    parts.append(briefing_md)
    parts.append("\n---\nGenerated by Evidence Gap · Bold Wave Productions")
    return "\n".join(parts)


# ── Public HTML renderer (also used by the Streamlit preview) ────────────────


def render_newsletter_html(
    title: str,
    meta: str,
    briefing_md: str,
    new_items: Optional[List[Dict]] = None,
    kind: str = "briefing",
) -> str:
    """Return styled HTML (logo inline) for the in-app preview.

    kind="newsletter" for Endometriosis News, "briefing" for the Intelligence Briefing.
    """
    return _build_html(title, meta, briefing_md, new_items, kind=kind)


def build_message(
    from_addr: str,
    to_addr: str,
    subject: str,
    title: str,
    meta: str,
    briefing_md: str,
    new_items: Optional[List[Dict]] = None,
    kind: str = "briefing",
    from_name: str = "",
    reply_to: str = "",
) -> MIMEMultipart:
    """multipart/related: (plain + HTML alternatives) + the inline logo image.

    from_name sets the display name ("Endometriosis News <noreply@...>");
    reply_to adds a Reply-To header so replies reach a monitored inbox.
    """
    try:
        logo_bytes: Optional[bytes] = LOGO_PATH.read_bytes()
    except OSError:
        logo_bytes = None
    plain = _build_plain(title, meta, briefing_md, new_items)
    html = _build_html(
        title,
        meta,
        briefing_md,
        new_items,
        kind=kind,
        logo_src=f"cid:{LOGO_CID}" if logo_bytes else "",
    )
    alt = MIMEMultipart("alternative")
    alt.attach(MIMEText(plain, "plain", "utf-8"))
    alt.attach(MIMEText(html, "html", "utf-8"))
    msg = MIMEMultipart("related")
    msg["Subject"] = subject
    msg["From"] = formataddr((from_name, from_addr)) if from_name else from_addr
    msg["To"] = to_addr
    if reply_to:
        msg["Reply-To"] = reply_to
    # Gmail adds these itself; other SMTP services may not, and mail
    # without them scores worse with spam filters.
    msg["Date"] = formatdate(localtime=True)
    domain = from_addr.rpartition("@")[2] or None
    msg["Message-ID"] = make_msgid(domain=domain)
    msg.attach(alt)
    if logo_bytes:
        img = MIMEImage(logo_bytes, _subtype="png")
        img.add_header("Content-ID", f"<{LOGO_CID}>")
        img.add_header(
            "Content-Disposition", "inline", filename="evidence-gap-logo.png"
        )
        msg.attach(img)
    return msg


# ── Public send function ──────────────────────────────────────────────────────


def send_briefing(
    to_addr: str,
    subject: str,
    title: str,
    meta: str,
    briefing_md: str,
    new_items: Optional[List[Dict]] = None,
    kind: str = "briefing",
) -> None:
    """
    Send a briefing (kind="briefing") or Endometriosis News (kind="newsletter")
    email. The logo is attached inline (Content-ID), so it shows without
    loading remote images.

    new_items: optional list of {title, url} dicts shown in a
               "New Since Last Report" section at the top.

    Raises on any SMTP failure.
    """
    cfg = load_smtp_config()
    if cfg is None:
        raise RuntimeError(
            "EMAIL_SMTP_HOST, EMAIL_FROM, and EMAIL_PASSWORD must be set in .env"
        )

    msg = build_message(
        cfg.from_addr,
        to_addr,
        subject,
        title,
        meta,
        briefing_md,
        new_items,
        kind,
        from_name=cfg.from_name,
        reply_to=cfg.reply_to,
    )

    _smtp_send(cfg, to_addr, msg)


def _smtp_send(cfg: SMTPConfig, to_addr: str, msg) -> None:
    with smtplib.SMTP(cfg.host, cfg.port, timeout=30) as server:
        server.ehlo()
        server.starttls()
        server.login(cfg.login, cfg.password)
        server.sendmail(cfg.from_addr, to_addr, msg.as_string())


def send_account_email(
    to_addr: str, subject: str, text: str, html: str, from_name: str = ""
) -> None:
    """Send a short account email (password links), plain text + HTML.

    from_name overrides EMAIL_FROM_NAME. Raises on any SMTP failure.
    """
    cfg = load_smtp_config()
    if cfg is None:
        raise RuntimeError(
            "EMAIL_SMTP_HOST, EMAIL_FROM, and EMAIL_PASSWORD must be set in .env"
        )
    msg = MIMEMultipart("alternative")
    msg.attach(MIMEText(text, "plain", "utf-8"))
    msg.attach(MIMEText(html, "html", "utf-8"))
    msg["Subject"] = subject
    name = from_name or cfg.from_name
    msg["From"] = formataddr((name, cfg.from_addr)) if name else cfg.from_addr
    msg["To"] = to_addr
    if cfg.reply_to:
        msg["Reply-To"] = cfg.reply_to
    msg["Date"] = formatdate(localtime=True)
    msg["Message-ID"] = make_msgid(domain=cfg.from_addr.rpartition("@")[2] or None)
    _smtp_send(cfg, to_addr, msg)
