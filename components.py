"""Komponen HTML dan pemuat CSS untuk dashboard Streamlit SVM Ulasan Kafe."""

import html
from pathlib import Path
import streamlit as st


def load_css(css_path: Path) -> None:
    """Membaca file CSS eksternal dan menyuntikkannya ke halaman Streamlit."""
    css_content = css_path.read_text(encoding="utf-8")
    st.markdown(f"<style>{css_content}</style>", unsafe_allow_html=True)


def render_sidebar_brand(title: str, subtitle: str) -> None:
    st.markdown(
        f"""
        <div class="wf-brand">
            <div class="wf-brand-title">{html.escape(title)}</div>
            <div class="wf-brand-sub">{html.escape(subtitle)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar_status(model_name: str, total_data: int) -> None:
    st.markdown(
        f"""
        <div class="wf-status-box">
            <div><strong>Model Aktif:</strong> {html.escape(model_name)}</div>
            <div><strong>Dataset:</strong> {int(total_data)} ulasan</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_page_header(title: str, subtitle: str) -> None:
    st.markdown(
        f"""
        <div class="wf-page-title">{html.escape(title)}</div>
        <div class="wf-page-sub">{html.escape(subtitle)}</div>
        """,
        unsafe_allow_html=True,
    )


def render_card_title(title: str) -> None:
    st.markdown(
        f'<div class="wf-card-title">{html.escape(title)}</div>',
        unsafe_allow_html=True,
    )


def render_spacer(height_rem: float = 0.65) -> None:
    st.markdown(
        f'<div style="height: {height_rem:.2f}rem;"></div>',
        unsafe_allow_html=True,
    )


def render_metric_card(label: str, value: str, subtitle: str) -> None:
    st.markdown(
        f"""
        <div class="wf-metric-label">{html.escape(label)}</div>
        <div class="wf-metric-value">{html.escape(value)}</div>
        <div class="wf-metric-sub">{html.escape(subtitle)}</div>
        """,
        unsafe_allow_html=True,
    )


def render_sentiment_result(
    pred: str,
    teks_bersih: str,
    proba: dict[str, float],
    label_order: list[str],
    warna_bar: dict[str, str],
) -> None:
    badge_class = "wf-badge"
    if pred == "Netral":
        badge_class += " wf-badge-netral"
    elif pred == "Negatif":
        badge_class += " wf-badge-negatif"

    bars_html = []
    for kelas in label_order:
        persen = max(0.0, min(float(proba.get(kelas, 0.0)) * 100.0, 100.0))
        warna = html.escape(warna_bar.get(kelas, "#4B5563"))
        bars_html.append(
            f'<div class="wf-bar-row">'
            f'<span class="wf-bar-label">{html.escape(kelas)}</span>'
            f'<div class="wf-bar-track">'
            f'<div class="wf-bar-fill" style="width:{persen:.1f}%; background-color:{warna};"></div>'
            f'</div>'
            f'<span class="wf-bar-val">{persen:.1f}%</span>'
            f'</div>'
        )

    st.markdown(
        f"""
        <div class="{badge_class}">{html.escape(pred)}</div>
        <div class="wf-prep-box">
            <div class="wf-prep-label">Preprocessing:</div>
            <div>{html.escape(teks_bersih)}</div>
        </div>
        <div class="wf-section-label">Tingkat Keyakinan (Platt Scaling)</div>
        {''.join(bars_html)}
        """,
        unsafe_allow_html=True,
    )
