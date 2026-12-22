"""Offline comparison view shared by embedded previews and on-disk paired cohorts."""

import json
from html import escape
from pathlib import Path

from crisp_qwen.core.io import atomic_text


def write_gallery(output, cases, summary, *, title, hint, notes, metrics):
    template = Path(__file__).with_name("zju_tail_gallery.html").read_text()
    payload = json.dumps(dict(cases=cases, summary=summary), ensure_ascii=False).replace("</", "<\\/")
    page = (
        template.replace("__TITLE__", escape(title))
        .replace("__HINT__", escape(hint))
        .replace("__NOTES__", escape(notes))
        .replace("__METRICS__", escape(metrics))
        .replace("__COUNT__", str(len(cases)))
        .replace("__DATA__", payload)
    )
    atomic_text(output, page)
