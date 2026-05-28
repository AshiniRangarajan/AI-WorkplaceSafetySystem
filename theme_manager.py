import streamlit as st
from typing import Dict, Any


class ThemeManager:
    def __init__(self):
        self.themes = {
            "dark": {
                "name": "Dark",
                "icon": "dark",
                "primary_bg":    "#111318",
                "secondary_bg":  "#1a1d24",
                "tertiary_bg":   "#22262f",
                "card_bg":       "#1e2128",
                "glass_bg":      "rgba(255,255,255,0.03)",
                "text_primary":  "#e8eaf0",
                "text_secondary":"#9095a3",
                "text_muted":    "#5c6070",
                "border_color":  "#2a2e38",
                "border_hover":  "#3d4251",
                "accent_color":  "#3b82f6",
                "accent_secondary":"#2563eb",
                "success_color": "#22c55e",
                "warning_color": "#f59e0b",
                "danger_color":  "#ef4444",
                "info_color":    "#6366f1",
                "shadow":        "rgba(0,0,0,0.35)",
                "shadow_hover":  "rgba(0,0,0,0.5)",
                "glow_cyan":     "rgba(59,130,246,0.15)",
                "glow_green":    "rgba(34,197,94,0.15)",
                "glow_red":      "rgba(239,68,68,0.15)",
                "gradient_start":"#111318",
                "gradient_end":  "#1a1d24",
            },
            "light": {
                "name": "Light",
                "icon": "light",
                "primary_bg":    "#f4f5f7",
                "secondary_bg":  "#ffffff",
                "tertiary_bg":   "#eaecf0",
                "card_bg":       "#ffffff",
                "glass_bg":      "rgba(255,255,255,0.8)",
                "text_primary":  "#111827",
                "text_secondary":"#4b5563",
                "text_muted":    "#9ca3af",
                "border_color":  "#e5e7eb",
                "border_hover":  "#d1d5db",
                "accent_color":  "#2563eb",
                "accent_secondary":"#1d4ed8",
                "success_color": "#16a34a",
                "warning_color": "#d97706",
                "danger_color":  "#dc2626",
                "info_color":    "#4f46e5",
                "shadow":        "rgba(0,0,0,0.06)",
                "shadow_hover":  "rgba(0,0,0,0.1)",
                "glow_cyan":     "rgba(37,99,235,0.1)",
                "glow_green":    "rgba(22,163,74,0.1)",
                "glow_red":      "rgba(220,38,38,0.1)",
                "gradient_start":"#f4f5f7",
                "gradient_end":  "#eaecf0",
            }
        }

    def get_current_theme(self) -> str:
        if "theme" not in st.session_state:
            st.session_state.theme = "dark"
        return st.session_state.theme

    def set_theme(self, name: str):
        if name in self.themes:
            st.session_state.theme = name

    def toggle_theme(self):
        self.set_theme("light" if self.get_current_theme() == "dark" else "dark")

    def get_theme_config(self, theme_name: str = None) -> Dict[str, Any]:
        if theme_name is None:
            theme_name = self.get_current_theme()
        return self.themes.get(theme_name, self.themes["dark"])

    def create_theme_toggle(self):
        other = "light" if self.get_current_theme() == "dark" else "dark"
        label = "Switch to Light" if other == "light" else "Switch to Dark"
        if st.sidebar.button(label, use_container_width=True, key="theme_toggle_btn"):
            self.toggle_theme()
            st.rerun()

    def get_css_variables(self, theme_name: str = None) -> str:
        config = self.get_theme_config(theme_name)
        css = ":root {\n"
        for k, v in config.items():
            if k not in ("name", "icon"):
                css += f"  --{k.replace('_','-')}: {v};\n"
        css += "}\n"
        return css

    def apply_theme_css(self):
        t = self.get_theme_config()
        is_dark = self.get_current_theme() == "dark"
        css_vars = self.get_css_variables()

        st.markdown(f"""
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap" rel="stylesheet">
<style>
{css_vars}

*, *::before, *::after {{
  box-sizing: border-box;
  font-family: 'Inter', system-ui, -apple-system, sans-serif !important;
}}

html {{ scroll-behavior: smooth; }}

.stApp {{
  background-color: {t['primary_bg']} !important;
  color: {t['text_primary']} !important;
}}

#MainMenu, footer, header, .stDeployButton,
[data-testid="stToolbar"] {{ display: none !important; }}

.block-container {{
  padding: 0 !important;
  max-width: 100% !important;
}}

::-webkit-scrollbar {{ width: 5px; height: 5px; }}
::-webkit-scrollbar-track {{ background: {t['secondary_bg']}; }}
::-webkit-scrollbar-thumb {{ background: {t['border_hover']}; border-radius: 3px; }}

section[data-testid="stSidebar"],
section[data-testid="stSidebar"] > div {{
  background-color: {t['secondary_bg']} !important;
  border-right: 1px solid {t['border_color']} !important;
  width: 220px !important;
  min-width: 220px !important;
}}

section[data-testid="stSidebar"] * {{
  color: {t['text_secondary']} !important;
}}

section[data-testid="stSidebar"] .stButton > button {{
  background: transparent !important;
  color: {t['text_secondary']} !important;
  border: none !important;
  border-radius: 6px !important;
  font-size: 0.82rem !important;
  font-weight: 500 !important;
  padding: 0.45rem 0.75rem !important;
  text-align: left !important;
  width: 100% !important;
  transition: background 0.15s, color 0.15s !important;
}}

section[data-testid="stSidebar"] .stButton > button:hover {{
  background: {t['tertiary_bg']} !important;
  color: {t['text_primary']} !important;
}}

.stButton > button {{
  background: {t['accent_color']} !important;
  color: #fff !important;
  border: none !important;
  border-radius: 6px !important;
  font-size: 0.82rem !important;
  font-weight: 500 !important;
  padding: 0.45rem 1rem !important;
  transition: opacity 0.15s, transform 0.15s !important;
  letter-spacing: 0.01em !important;
}}

.stButton > button:hover {{
  opacity: 0.88 !important;
  transform: translateY(-1px) !important;
}}

.stButton > button[kind="secondary"] {{
  background: {t['tertiary_bg']} !important;
  color: {t['text_primary']} !important;
  border: 1px solid {t['border_color']} !important;
}}

.stDownloadButton > button {{
  background: {t['tertiary_bg']} !important;
  color: {t['text_primary']} !important;
  border: 1px solid {t['border_color']} !important;
  border-radius: 6px !important;
  font-size: 0.82rem !important;
  font-weight: 500 !important;
}}

.stDownloadButton > button:hover {{
  border-color: {t['accent_color']} !important;
  color: {t['accent_color']} !important;
}}

.stTabs [data-baseweb="tab-list"] {{
  background: transparent !important;
  border-bottom: 1px solid {t['border_color']} !important;
  padding: 0 !important;
  gap: 0 !important;
}}

.stTabs [data-baseweb="tab"] {{
  background: transparent !important;
  color: {t['text_muted']} !important;
  border-radius: 0 !important;
  border-bottom: 2px solid transparent !important;
  font-size: 0.82rem !important;
  font-weight: 500 !important;
  padding: 0.6rem 1rem !important;
  margin-bottom: -1px !important;
  transition: color 0.15s !important;
}}

.stTabs [data-baseweb="tab"]:hover {{
  color: {t['text_primary']} !important;
  background: transparent !important;
}}

.stTabs [aria-selected="true"] {{
  color: {t['accent_color']} !important;
  border-bottom-color: {t['accent_color']} !important;
  background: transparent !important;
}}

.stTabs [data-baseweb="tab-panel"] {{
  background: transparent !important;
  padding: 1.25rem 0 0 0 !important;
}}

.stTextInput > div > div > input,
.stTextArea > div > div > textarea,
.stNumberInput > div > div > input,
.stSelectbox [data-baseweb="select"] > div {{
  background: {t['tertiary_bg']} !important;
  color: {t['text_primary']} !important;
  border: 1px solid {t['border_color']} !important;
  border-radius: 6px !important;
  font-size: 0.82rem !important;
}}

.stTextInput > div > div > input:focus,
.stTextArea > div > div > textarea:focus {{
  border-color: {t['accent_color']} !important;
  box-shadow: 0 0 0 2px {t['glow_cyan']} !important;
}}

[data-baseweb="popover"], [data-baseweb="menu"] {{
  background: {t['secondary_bg']} !important;
  border: 1px solid {t['border_color']} !important;
  border-radius: 6px !important;
}}

[role="option"] {{
  background: transparent !important;
  color: {t['text_primary']} !important;
  font-size: 0.82rem !important;
}}

[role="option"]:hover {{ background: {t['tertiary_bg']} !important; }}
[role="option"][aria-selected="true"] {{
  background: {t['accent_color']}22 !important;
  color: {t['accent_color']} !important;
}}

.stFileUploader [data-testid="stFileUploaderDropzone"] {{
  background: {t['tertiary_bg']} !important;
  border: 1px dashed {t['border_color']} !important;
  border-radius: 8px !important;
  color: {t['text_secondary']} !important;
}}

.stFileUploader [data-testid="stFileUploaderDropzone"]:hover {{
  border-color: {t['accent_color']} !important;
}}

.stFileUploader * {{ color: {t['text_secondary']} !important; }}

.streamlit-expanderHeader {{
  background: {t['card_bg']} !important;
  border: 1px solid {t['border_color']} !important;
  border-radius: 6px !important;
  color: {t['text_primary']} !important;
  font-size: 0.82rem !important;
}}

.streamlit-expanderContent {{
  background: {t['card_bg']} !important;
  border: 1px solid {t['border_color']} !important;
  border-top: none !important;
  border-radius: 0 0 6px 6px !important;
}}

[data-testid="metric-container"] {{
  background: {t['card_bg']} !important;
  border: 1px solid {t['border_color']} !important;
  border-radius: 8px !important;
  padding: 1rem !important;
}}

[data-testid="metric-container"] * {{ color: {t['text_primary']} !important; }}
[data-testid="metric-container"] label {{ color: {t['text_secondary']} !important; font-size: 0.75rem !important; }}

.stProgress > div > div > div > div {{
  background: {t['accent_color']} !important;
  border-radius: 2px !important;
}}

.stProgress > div > div > div {{
  background: {t['tertiary_bg']} !important;
  border-radius: 2px !important;
}}

.stAlert {{ border-radius: 6px !important; font-size: 0.82rem !important; }}

.stDataFrame {{ border-radius: 6px !important; overflow: hidden !important; }}
.stDataFrame th {{
  background: {t['tertiary_bg']} !important;
  color: {t['text_secondary']} !important;
  font-size: 0.75rem !important;
  font-weight: 600 !important;
  text-transform: uppercase !important;
  letter-spacing: 0.04em !important;
}}
.stDataFrame td {{ color: {t['text_primary']} !important; font-size: 0.82rem !important; }}

.stSlider > div > div > div > div {{ background: {t['accent_color']} !important; }}

p, span, div, label, li {{ color: {t['text_primary']} !important; }}
h1, h2, h3, h4, h5, h6 {{
  color: {t['text_primary']} !important;
  font-weight: 600 !important;
  letter-spacing: -0.01em !important;
}}
.stMarkdown p {{
  color: {t['text_secondary']} !important;
  font-size: 0.85rem !important;
  line-height: 1.6 !important;
}}

.ent-navbar {{
  background: {t['secondary_bg']};
  border-bottom: 1px solid {t['border_color']};
  padding: 0 1.5rem;
  height: 52px;
  display: flex;
  align-items: center;
  justify-content: space-between;
  position: sticky;
  top: 0;
  z-index: 100;
}}

.ent-logo {{
  display: flex;
  align-items: center;
  gap: 0.5rem;
  font-size: 0.9rem;
  font-weight: 600;
  color: {t['text_primary']} !important;
  letter-spacing: -0.01em;
}}

.ent-logo-dot {{
  width: 8px;
  height: 8px;
  border-radius: 50%;
  background: {t['accent_color']};
}}

.ent-nav-status {{
  display: flex;
  align-items: center;
  gap: 1.25rem;
  font-size: 0.75rem;
  color: {t['text_muted']} !important;
}}

.ent-status-pill {{
  display: inline-flex;
  align-items: center;
  gap: 0.35rem;
  padding: 0.2rem 0.6rem;
  border-radius: 20px;
  font-size: 0.72rem;
  font-weight: 500;
  border: 1px solid {t['border_color']};
  background: {t['tertiary_bg']};
  color: {t['text_secondary']} !important;
}}

.ent-status-dot {{
  width: 6px;
  height: 6px;
  border-radius: 50%;
  flex-shrink: 0;
}}

.ent-status-dot.online  {{ background: {t['success_color']}; }}
.ent-status-dot.offline {{ background: {t['danger_color']}; }}
.ent-status-dot.warn    {{ background: {t['warning_color']}; }}

.ent-card {{
  background: {t['card_bg']};
  border: 1px solid {t['border_color']};
  border-radius: 8px;
  padding: 1.1rem 1.25rem;
  transition: border-color 0.15s;
}}

.ent-card:hover {{ border-color: {t['border_hover']}; }}

.ent-card-label {{
  font-size: 0.72rem;
  font-weight: 500;
  color: {t['text_muted']} !important;
  text-transform: uppercase;
  letter-spacing: 0.06em;
  margin-bottom: 0.35rem;
}}

.ent-card-value {{
  font-size: 1.6rem;
  font-weight: 600;
  color: {t['text_primary']} !important;
  letter-spacing: -0.02em;
  line-height: 1.1;
}}

.ent-card-sub {{
  font-size: 0.72rem;
  color: {t['text_muted']} !important;
  margin-top: 0.25rem;
}}

.ent-card-value.green {{ color: {t['success_color']} !important; }}
.ent-card-value.red   {{ color: {t['danger_color']} !important; }}
.ent-card-value.blue  {{ color: {t['accent_color']} !important; }}
.ent-card-value.amber {{ color: {t['warning_color']} !important; }}

.ent-section-title {{
  font-size: 0.72rem;
  font-weight: 600;
  color: {t['text_muted']} !important;
  text-transform: uppercase;
  letter-spacing: 0.08em;
  margin-bottom: 0.75rem;
  padding-bottom: 0.5rem;
  border-bottom: 1px solid {t['border_color']};
}}

.ent-page-title {{
  font-size: 1.05rem;
  font-weight: 600;
  color: {t['text_primary']} !important;
  letter-spacing: -0.01em;
  margin-bottom: 0.2rem;
}}

.ent-page-sub {{
  font-size: 0.78rem;
  color: {t['text_muted']} !important;
  margin-bottom: 1.25rem;
}}

.ent-badge {{
  display: inline-flex;
  align-items: center;
  gap: 0.25rem;
  padding: 0.15rem 0.5rem;
  border-radius: 4px;
  font-size: 0.68rem;
  font-weight: 600;
  letter-spacing: 0.03em;
}}

.ent-badge.green {{
  background: {t['success_color']}18;
  color: {t['success_color']} !important;
  border: 1px solid {t['success_color']}30;
}}

.ent-badge.red {{
  background: {t['danger_color']}18;
  color: {t['danger_color']} !important;
  border: 1px solid {t['danger_color']}30;
}}

.ent-badge.blue {{
  background: {t['accent_color']}18;
  color: {t['accent_color']} !important;
  border: 1px solid {t['accent_color']}30;
}}

.ent-badge.amber {{
  background: {t['warning_color']}18;
  color: {t['warning_color']} !important;
  border: 1px solid {t['warning_color']}30;
}}

.ent-table {{
  width: 100%;
  border-collapse: collapse;
  font-size: 0.8rem;
}}

.ent-table th {{
  background: {t['tertiary_bg']};
  color: {t['text_muted']} !important;
  font-size: 0.7rem;
  font-weight: 600;
  text-transform: uppercase;
  letter-spacing: 0.06em;
  padding: 0.5rem 0.75rem;
  text-align: left;
  border-bottom: 1px solid {t['border_color']};
}}

.ent-table td {{
  padding: 0.55rem 0.75rem;
  color: {t['text_primary']} !important;
  border-bottom: 1px solid {t['border_color']};
  vertical-align: middle;
}}

.ent-table tr:last-child td {{ border-bottom: none; }}
.ent-table tr:hover td {{ background: {t['tertiary_bg']}; }}

.ent-divider {{
  border: none;
  border-top: 1px solid {t['border_color']};
  margin: 1rem 0;
}}

.ent-alert-row {{
  display: flex;
  align-items: flex-start;
  gap: 0.6rem;
  padding: 0.6rem 0.75rem;
  border-radius: 6px;
  margin-bottom: 0.4rem;
  font-size: 0.78rem;
  border: 1px solid {t['border_color']};
  background: {t['card_bg']};
}}

.ent-alert-row.danger {{
  border-left: 3px solid {t['danger_color']};
  background: {t['danger_color']}08;
}}

.ent-alert-row.warn {{
  border-left: 3px solid {t['warning_color']};
  background: {t['warning_color']}08;
}}

.ent-alert-row.ok {{
  border-left: 3px solid {t['success_color']};
  background: {t['success_color']}08;
}}

.ent-alert-title {{
  font-weight: 600;
  color: {t['text_primary']} !important;
  font-size: 0.78rem;
}}

.ent-alert-sub {{
  color: {t['text_muted']} !important;
  font-size: 0.7rem;
  margin-top: 0.1rem;
}}

.ent-sidebar-nav-item {{
  display: flex;
  align-items: center;
  gap: 0.5rem;
  padding: 0.45rem 0.75rem;
  border-radius: 6px;
  font-size: 0.8rem;
  font-weight: 500;
  color: {t['text_secondary']} !important;
  cursor: pointer;
  transition: background 0.15s, color 0.15s;
  margin-bottom: 0.1rem;
}}

.ent-sidebar-nav-item:hover,
.ent-sidebar-nav-item.active {{
  background: {t['tertiary_bg']};
  color: {t['text_primary']} !important;
}}

.ent-sidebar-nav-item.active {{
  border-left: 2px solid {t['accent_color']};
  padding-left: calc(0.75rem - 2px);
}}

.ent-sidebar-section {{
  font-size: 0.65rem;
  font-weight: 600;
  color: {t['text_muted']} !important;
  text-transform: uppercase;
  letter-spacing: 0.08em;
  padding: 0.75rem 0.75rem 0.3rem 0.75rem;
}}

.ent-video-frame {{
  background: #000;
  border: 1px solid {t['border_color']};
  border-radius: 8px;
  overflow: hidden;
  position: relative;
}}

.ent-video-overlay {{
  position: absolute;
  top: 0.5rem;
  left: 0.5rem;
  display: flex;
  gap: 0.4rem;
  align-items: center;
}}

.ent-rec-dot {{
  width: 7px;
  height: 7px;
  border-radius: 50%;
  background: {t['danger_color']};
  animation: blink 1.2s ease-in-out infinite;
}}

@keyframes blink {{
  0%, 100% {{ opacity: 1; }}
  50% {{ opacity: 0.3; }}
}}

.ent-progress-bar {{
  height: 3px;
  background: {t['tertiary_bg']};
  border-radius: 2px;
  overflow: hidden;
  margin-top: 0.4rem;
}}

.ent-progress-fill {{
  height: 100%;
  border-radius: 2px;
  transition: width 0.3s ease;
}}

.ent-progress-fill.blue  {{ background: {t['accent_color']}; }}
.ent-progress-fill.green {{ background: {t['success_color']}; }}
.ent-progress-fill.red   {{ background: {t['danger_color']}; }}
.ent-progress-fill.amber {{ background: {t['warning_color']}; }}

@keyframes fadeIn {{
  from {{ opacity: 0; transform: translateY(6px); }}
  to   {{ opacity: 1; transform: translateY(0); }}
}}

.ent-fade {{ animation: fadeIn 0.2s ease-out; }}

@media (max-width: 768px) {{
  .ent-card-value {{ font-size: 1.3rem; }}
  .ent-navbar {{ padding: 0 0.75rem; }}
}}
</style>
""", unsafe_allow_html=True)


theme_manager = ThemeManager()
