"""
PPE Detection Results Viewer
Comprehensive display and analysis of video processing results
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import numpy as np
import os
import json
from datetime import datetime


def _dark_chart_layout(title="", height=420):
    """Shared dark theme layout for all Plotly charts"""
    return dict(
        title=dict(text=title, x=0.5, font=dict(size=15, color="#e2e8f0", family="Poppins")),
        height=height,
        plot_bgcolor="rgba(15,22,41,0.0)",
        paper_bgcolor="rgba(15,22,41,0.0)",
        font=dict(color="#94a3b8", family="Inter"),
        xaxis=dict(
            gridcolor="rgba(255,255,255,0.05)",
            linecolor="rgba(255,255,255,0.1)",
            tickfont=dict(color="#64748b"),
            title_font=dict(color="#94a3b8"),
        ),
        yaxis=dict(
            gridcolor="rgba(255,255,255,0.05)",
            linecolor="rgba(255,255,255,0.1)",
            tickfont=dict(color="#64748b"),
            title_font=dict(color="#94a3b8"),
        ),
        legend=dict(
            bgcolor="rgba(15,22,41,0.6)",
            bordercolor="rgba(0,212,255,0.2)",
            borderwidth=1,
            font=dict(color="#94a3b8"),
        ),
        margin=dict(l=40, r=20, t=50, b=40),
        hovermode="x unified",
    )


def create_results_dashboard(results, output_path, processing_time, settings, unique_id=None):

    if unique_id is None:
        unique_id = str(hash(str(results) + str(processing_time)))[:8]
    
    st.markdown("---")

    st.markdown("""
    <div style="
        background: linear-gradient(135deg, rgba(0,212,255,0.08), rgba(129,140,248,0.06));
        border: 1px solid rgba(0,212,255,0.2);
        border-radius: 20px;
        padding: 1.5rem 2rem;
        margin: 1.5rem 0;
        text-align: center;
        position: relative;
        overflow: hidden;
    ">
        <div style="
            position:absolute; top:0; left:0; right:0; height:2px;
            background: linear-gradient(90deg,#00d4ff,#818cf8,#00ff88);
        "></div>
        <h2 style="
            margin:0;
            font-size:1.8rem; font-weight:800;
            background: linear-gradient(135deg,#00d4ff,#818cf8);
            -webkit-background-clip:text; -webkit-text-fill-color:transparent;
            background-clip:text;
            font-family:'Poppins',sans-serif;
        ">🎯 Detection Results</h2>
        <p style="margin:0.4rem 0 0 0; color:#94a3b8; font-size:0.95rem;">
            Comprehensive PPE compliance analysis
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    speed_boost = settings.get('skip', 1)
    total_frames = results['processed_frames']
    fps = total_frames / processing_time if processing_time > 0 else 0
    
    st.success(f"""
    ✅ **Video Analysis Complete!**
    - Processing Time: {processing_time:.1f} seconds
    - Speed Boost: {speed_boost}x faster
    - Processing Rate: {fps:.1f} FPS
    """)
    
    st.markdown("### 📊 Key Metrics")
    col1, col2, col3, col4 = st.columns(4)

    st.markdown("""
    <style>
    .metric-card {
        background: rgba(255,255,255,0.04);
        backdrop-filter: blur(20px);
        border: 1px solid rgba(0,212,255,0.15);
        border-radius: 20px;
        padding: 1.5rem 1rem;
        text-align: center;
        transition: all 0.3s cubic-bezier(0.4,0,0.2,1);
        position: relative; overflow: hidden;
        min-height: 130px;
        display: flex; flex-direction: column; justify-content: center; align-items: center;
    }
    .metric-card::before {
        content: '';
        position: absolute; top:0; left:0; right:0; height:2px;
        background: linear-gradient(90deg, var(--card-accent,#00d4ff), var(--card-accent2,#818cf8));
    }
    .metric-card:hover {
        transform: translateY(-6px);
        border-color: rgba(0,212,255,0.4);
        box-shadow: 0 16px 40px rgba(0,212,255,0.15);
    }
    .metric-value {
        font-size: 2.2rem; font-weight: 800;
        background: linear-gradient(135deg, var(--card-accent,#00d4ff), var(--card-accent2,#818cf8));
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
        background-clip: text;
        margin: 0.2rem 0; line-height: 1.1; display: block;
    }
    .metric-label {
        font-size: 0.75rem; font-weight: 600;
        color: #94a3b8 !important;
        text-transform: uppercase; letter-spacing: 1px; margin: 0;
    }
    @media(max-width:768px) {
        .metric-card { padding: 1rem; min-height: 100px; }
        .metric-value { font-size: 1.6rem; }
    }
    </style>
    """, unsafe_allow_html=True)

    with col1:
        st.markdown(f"""
        <div class="metric-card" style="--card-accent:#00d4ff;--card-accent2:#818cf8;">
            <div class="metric-value">{results['processed_frames']:,}</div>
            <div class="metric-label">Total Frames</div>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        a1 = "#ff4757" if results['total_violations'] > 0 else "#00ff88"
        a2 = "#ff6b81" if results['total_violations'] > 0 else "#00c97a"
        st.markdown(f"""
        <div class="metric-card" style="--card-accent:{a1};--card-accent2:{a2};">
            <div class="metric-value">{results['total_violations']:,}</div>
            <div class="metric-label">Violations Found</div>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        avg_compliance = results.get('average_compliance_rate', 0)
        a1 = "#00ff88" if avg_compliance >= 80 else "#fbbf24" if avg_compliance >= 60 else "#ff4757"
        a2 = "#00c97a" if avg_compliance >= 80 else "#f59e0b" if avg_compliance >= 60 else "#ff6b81"
        st.markdown(f"""
        <div class="metric-card" style="--card-accent:{a1};--card-accent2:{a2};">
            <div class="metric-value">{avg_compliance:.0f}%</div>
            <div class="metric-label">Avg Compliance</div>
        </div>
        """, unsafe_allow_html=True)

    with col4:
        detection_frames = results.get('detection_frames', 0)
        st.markdown(f"""
        <div class="metric-card" style="--card-accent:#818cf8;--card-accent2:#a78bfa;">
            <div class="metric-value">{detection_frames:,}</div>
            <div class="metric-label">Frames Analyzed</div>
        </div>
        """, unsafe_allow_html=True)
    

    tab1, tab2, tab3, tab4 = st.tabs([
        "📊 Analysis",
        "⚠️ Violations",
        "📈 Stats",
        "📥 Export"
    ])

    with tab1:
        display_compliance_analysis(results, settings, unique_id)

    with tab2:
        display_violation_details(results, unique_id)

    with tab3:
        display_statistics(results, processing_time, settings)

    with tab4:
        display_download_options(results, output_path, processing_time, settings, unique_id)


def display_processed_video(output_path, unique_id=None):
    """Display the processed video with controls"""

    st.markdown("### 📹 Processed Video with PPE Detection")

    video_data = None
    file_size = 0

    if output_path and os.path.exists(output_path):
        try:
            with open(output_path, 'rb') as video_file:
                video_data = video_file.read()
            file_size = os.path.getsize(output_path) / (1024 * 1024)
        except Exception as e:
            st.warning(f"⚠️ Could not read video file: {str(e)}")
            video_data = None

    if not video_data and hasattr(st.session_state, 'processed_video_data') and st.session_state.processed_video_data:
        try:
            video_data = st.session_state.processed_video_data
            file_size = len(video_data) / (1024 * 1024)
            st.info("📹 Displaying video from session memory")
        except Exception as e:
            st.warning(f"⚠️ Could not load video from session: {str(e)}")
            video_data = None

    if video_data:
        st.video(video_data)

        st.markdown("#### 📊 Video Information & Controls")

        col1, col2 = st.columns(2)
        with col1:
            st.info(f"📁 **File Size:** {file_size:.1f} MB")
        with col2:
            st.info(f"📍 **Location:** {os.path.basename(output_path) if output_path else 'Session Memory'}")

        st.markdown("#### 📥 Download Processed Video")

        col_dl1, col_dl2 = st.columns(2)

        with col_dl1:
            download_key = f"download_video_processed_{unique_id}" if unique_id else "download_video_processed"
            st.download_button(
                "📹 Download MP4 Video",
                video_data,
                file_name=f"ppe_processed_{datetime.now().strftime('%Y%m%d_%H%M%S')}.mp4",
                mime="video/mp4",
                use_container_width=True,
                help="Download the processed video with PPE detection overlays",
                key=download_key
            )

        with col_dl2:
            st.markdown(f"""
            **📊 Video Details:**
            - **Format**: MP4 (H.264)
            - **Quality**: Original resolution
            - **Features**: PPE detection overlays
            - **Size**: {file_size:.1f} MB
            """)

        st.markdown("""
        **🎮 Video Controls:**
        - ▶️ Click play/pause to control playback
        - 🎯 Use the timeline to jump to specific moments
        - 🔊 Adjust volume as needed
        - 📱 Works on mobile devices
        """)

    else:
        st.error("❌ Processed video not available")
        st.markdown("""
        **Possible reasons:**
        - Video file was moved or deleted
        - Processing was interrupted
        - Insufficient storage space

        **💡 Tip:** Try processing the video again or check the Results History tab.
        """)


def display_compliance_analysis(results, settings, unique_id=None):
    """Display detailed compliance analysis"""
    
    st.markdown("### 📊 Compliance Rate Analysis")
    
    if results.get('compliance_timeline'):
        timeline = results['compliance_timeline']
        frames = list(range(0, len(timeline) * settings.get('skip', 1), settings.get('skip', 1)))

        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=frames, y=timeline,
            mode='lines',
            name='Compliance Rate',
            line=dict(color='#00d4ff', width=2.5),
            fill='tozeroy',
            fillcolor='rgba(0,212,255,0.08)',
            hovertemplate='Frame %{x}<br>Compliance: %{y:.1f}%<extra></extra>'
        ))
        fig.add_hline(y=80, line_dash="dash", line_color="#00ff88", line_width=1,
                     annotation_text="Good (80%)", annotation_font_color="#00ff88")
        fig.add_hline(y=60, line_dash="dash", line_color="#fbbf24", line_width=1,
                     annotation_text="Fair (60%)", annotation_font_color="#fbbf24")
        fig.add_hline(y=40, line_dash="dash", line_color="#ff4757", line_width=1,
                     annotation_text="Poor (40%)", annotation_font_color="#ff4757")
        layout = _dark_chart_layout("Compliance Rate Timeline", 420)
        layout['yaxis']['range'] = [0, 100]
        layout['yaxis']['title'] = 'Compliance (%)'
        layout['xaxis']['title'] = 'Frame'
        fig.update_layout(**layout)
        st.plotly_chart(fig, use_container_width=True,
                        key=f"compliance_timeline_{unique_id}")
        
        st.markdown("#### 📈 Compliance Statistics")
        col1, col2, col3, col4 = st.columns(4)

        st.markdown("""
        <style>
        .compliance-stat-card {
            background: rgba(255,255,255,0.04);
            backdrop-filter: blur(20px);
            border: 1px solid rgba(0,212,255,0.15);
            border-radius: 16px;
            padding: 1.2rem 1rem;
            text-align: center;
            transition: all 0.3s ease;
            min-height: 90px;
            display: flex; flex-direction: column;
            justify-content: center; align-items: center;
        }
        .compliance-stat-card:hover {
            transform: translateY(-4px);
            border-color: rgba(0,212,255,0.4);
            box-shadow: 0 12px 30px rgba(0,212,255,0.12);
        }
        .compliance-stat-value {
            font-size: 1.6rem; font-weight: 800;
            background: linear-gradient(135deg, var(--sv-color,#00d4ff), var(--sv-color2,#818cf8));
            -webkit-background-clip: text; -webkit-text-fill-color: transparent;
            background-clip: text; margin: 0 0 0.3rem 0;
        }
        .compliance-stat-label {
            font-size: 0.72rem; font-weight: 600;
            color: #94a3b8 !important;
            text-transform: uppercase; letter-spacing: 0.8px;
        }
        </style>
        """, unsafe_allow_html=True)

        with col1:
            st.markdown(f"""
            <div class="compliance-stat-card">
                <div class="compliance-stat-value" style="--sv-color:#00ff88;--sv-color2:#00c97a;">{max(timeline):.1f}%</div>
                <div class="compliance-stat-label">Peak Compliance</div>
            </div>""", unsafe_allow_html=True)
        with col2:
            st.markdown(f"""
            <div class="compliance-stat-card">
                <div class="compliance-stat-value" style="--sv-color:#fbbf24;--sv-color2:#f59e0b;">{min(timeline):.1f}%</div>
                <div class="compliance-stat-label">Lowest Compliance</div>
            </div>""", unsafe_allow_html=True)
        with col3:
            st.markdown(f"""
            <div class="compliance-stat-card">
                <div class="compliance-stat-value" style="--sv-color:#818cf8;--sv-color2:#a78bfa;">{np.std(timeline):.1f}%</div>
                <div class="compliance-stat-label">Std Deviation</div>
            </div>""", unsafe_allow_html=True)
        with col4:
            good_pct = (sum(1 for r in timeline if r >= 80) / len(timeline)) * 100
            st.markdown(f"""
            <div class="compliance-stat-card">
                <div class="compliance-stat-value" style="--sv-color:#00d4ff;--sv-color2:#0ea5e9;">{good_pct:.1f}%</div>
                <div class="compliance-stat-label">Good Frames</div>
            </div>""", unsafe_allow_html=True)

        st.markdown("#### 📊 Compliance Distribution")
        fig_hist = go.Figure(data=[go.Histogram(
            x=timeline, nbinsx=20,
            marker=dict(
                color='rgba(0,212,255,0.7)',
                line=dict(color='rgba(0,212,255,1)', width=1)
            ),
            name='Frames'
        )])
        layout_h = _dark_chart_layout("Distribution of Compliance Rates", 360)
        layout_h['xaxis']['title'] = 'Compliance Rate (%)'
        layout_h['yaxis']['title'] = 'Frames'
        fig_hist.update_layout(**layout_h)
        st.plotly_chart(fig_hist, use_container_width=True,
                        key=f"compliance_dist_{unique_id}")
        
    else:
        st.info("📊 No compliance timeline data available for this video.")


def display_violation_details(results, unique_id=None):
    """Display detailed violation information"""
    
    st.markdown("### ⚠️ Violation Analysis")
    
    if results.get('frame_violations'):
        violations = results['frame_violations']
        
        st.markdown(f"""
        <div style="background: linear-gradient(135deg, #ff6b6b 0%, #ee5a24 100%);
                    color: white; padding: 1rem; border-radius: 8px; text-align: center; margin: 1rem 0;">
            <h3 style="margin: 0; font-size: 1.3rem; font-weight: 700;">
                🚨 Total violation instances found: {len(violations)}
            </h3>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("#### 📋 Violation Timeline")
        
        violation_data = []
        for i, v in enumerate(violations):
            frame_num = v['frame']
            timestamp = v['timestamp']
            violation_types = [viol['type'] for viol in v['violations']]
            violation_count = len(v['violations'])
            confidence_scores = [f"{viol['confidence']:.2f}" for viol in v['violations']]
            
            violation_data.append({
                'Index': i + 1,
                'Frame': frame_num,
                'Time (seconds)': f"{timestamp:.1f}",
                'Violations Count': violation_count,
                'Violation Types': ', '.join(violation_types),
                'Confidence Scores': ', '.join(confidence_scores)
            })
        
        df = pd.DataFrame(violation_data)
        
        if len(df) > 20:
            st.markdown(f"**Showing first 20 violations out of {len(df)} total**")
            st.dataframe(df.head(20), use_container_width=True)
            
            if st.button("📄 Show All Violations"):
                st.dataframe(df, use_container_width=True)
        else:
            st.dataframe(df, use_container_width=True)
        
        st.markdown("#### 📈 Violation Type Analysis")
        
        violation_counts = {}
        total_violations = 0
        
        for v in violations:
            for viol in v['violations']:
                v_type = viol['type']
                violation_counts[v_type] = violation_counts.get(v_type, 0) + 1
                total_violations += 1
        
        if violation_counts:
            col1, col2 = st.columns(2)
            with col1:
                fig_pie = go.Figure(data=[go.Pie(
                    labels=list(violation_counts.keys()),
                    values=list(violation_counts.values()),
                    hole=0.45,
                    marker=dict(colors=['#00d4ff','#ff4757','#00ff88','#fbbf24','#818cf8','#f97316'],
                                line=dict(color='rgba(10,14,26,0.8)', width=2)),
                    textfont=dict(color='#e2e8f0'),
                )])
                layout_p = _dark_chart_layout("Violation Types", 360)
                fig_pie.update_layout(**layout_p)
                st.plotly_chart(fig_pie, use_container_width=True,
                                key=f"viol_pie_{unique_id}")

            with col2:
                fig_bar = go.Figure(data=[go.Bar(
                    x=list(violation_counts.keys()),
                    y=list(violation_counts.values()),
                    marker=dict(
                        color=list(violation_counts.values()),
                        colorscale=[[0,'rgba(0,212,255,0.6)'],[1,'rgba(255,71,87,0.9)']],
                        line=dict(color='rgba(0,212,255,0.8)', width=1)
                    ),
                    text=list(violation_counts.values()),
                    textposition='outside',
                    textfont=dict(color='#94a3b8'),
                )])
                layout_b = _dark_chart_layout("Violations by Type", 360)
                layout_b['xaxis']['title'] = 'Type'
                layout_b['yaxis']['title'] = 'Count'
                fig_bar.update_layout(**layout_b)
                st.plotly_chart(fig_bar, use_container_width=True,
                                key=f"viol_bar_{unique_id}")
            
            st.markdown("#### 📊 Detailed Breakdown")

            for v_type, count in violation_counts.items():
                percentage = (count / total_violations) * 100
                st.markdown(f"""
                <div style="
                    background: rgba(255,71,87,0.08);
                    border: 1px solid rgba(255,71,87,0.25);
                    border-left: 3px solid #ff4757;
                    border-radius: 10px;
                    padding: 0.7rem 1rem;
                    margin: 0.3rem 0;
                    display: flex; justify-content: space-between; align-items: center;
                ">
                    <strong style="color:#e2e8f0;">{v_type}</strong>
                    <span style="color:#ff4757; font-weight:700;">{count} &nbsp;<span style="color:#64748b; font-weight:400;">({percentage:.1f}%)</span></span>
                </div>
                """, unsafe_allow_html=True)
        
    else:
        st.markdown("""
        <div style="background: linear-gradient(135deg, #4CAF50 0%, #45a049 100%);
                    color: white; padding: 2rem; border-radius: 12px; text-align: center; margin: 1rem 0;
                    box-shadow: 0 6px 25px rgba(76, 175, 80, 0.3);">
            <h2 style="margin: 0 0 1rem 0; font-size: 1.8rem; font-weight: 700;">
                ✅ Excellent! No violations detected in this video.
            </h2>
            <div style="font-size: 1rem; line-height: 1.6; opacity: 0.95;">
                <strong>This means:</strong><br>
                • All detected people were wearing required PPE<br>
                • Workplace safety compliance is maintained<br>
                • No immediate safety concerns identified
            </div>
        </div>
        """, unsafe_allow_html=True)


def display_statistics(results, processing_time, settings):
    """Display comprehensive statistics"""
    
    st.markdown("### 📈 Processing Statistics")
    
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("#### ⚡ Performance Metrics")

        total_frames = results['processed_frames']
        detection_frames = results.get('detection_frames', 0)
        skip_frames = settings.get('skip', 1)

        metrics = [
            ("Total Frames", f"{total_frames:,}", "#667eea"),
            ("Frames Analyzed", f"{detection_frames:,}", "#4CAF50"),
            ("Frames Skipped", f"{total_frames - detection_frames:,}", "#ff9800"),
            ("Processing Time", f"{processing_time:.1f} seconds", "#2196F3"),
            ("Processing Speed", f"{total_frames / processing_time:.1f} FPS" if processing_time > 0 else "N/A", "#9c27b0"),
            ("Speed Boost", f"{skip_frames}x", "#f44336"),
            ("Average FPS", f"{detection_frames / processing_time:.1f} FPS" if processing_time > 0 else "N/A", "#00bcd4")
        ]

        st.markdown("""
        <style>
        .metric-row {
            background: rgba(255,255,255,0.03);
            border: 1px solid rgba(0,212,255,0.1);
            border-left: 3px solid var(--metric-color,#00d4ff);
            border-radius: 10px;
            padding: 0.8rem 1rem;
            margin: 0.3rem 0;
            display: flex; justify-content: space-between; align-items: center;
            transition: all 0.25s ease;
        }
        .metric-row:hover {
            background: rgba(0,212,255,0.05);
            border-color: rgba(0,212,255,0.3);
            transform: translateX(4px);
        }
        .metric-name  { font-weight:600; color:#94a3b8 !important; font-size:0.88rem; }
        .metric-value { font-weight:800; color:var(--metric-color,#00d4ff) !important; font-size:0.95rem; white-space:nowrap; }
        </style>
        """, unsafe_allow_html=True)

        for metric_name, metric_value, color in metrics:
            st.markdown(f"""
            <div class="metric-row" style="--metric-color: {color};">
                <span class="metric-name">{metric_name}</span>
                <span class="metric-value">{metric_value}</span>
            </div>
            """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("#### 🎯 Detection Statistics")

        avg_compliance = results.get('average_compliance_rate', 0)
        total_violations = results['total_violations']

        grade = "A" if avg_compliance >= 90 else "B" if avg_compliance >= 80 else "C" if avg_compliance >= 70 else "D"
        status = "Excellent" if avg_compliance >= 90 else "Good" if avg_compliance >= 80 else "Fair" if avg_compliance >= 70 else "Poor"
        grade_color = "#4CAF50" if grade in ["A", "B"] else "#ff9800" if grade == "C" else "#f44336"

        detection_metrics = [
            ("Average Compliance Rate", f"{avg_compliance:.1f}%", "#4CAF50"),
            ("Total Violations", f"{total_violations:,}", "#f44336"),
            ("Violation Rate", f"{(total_violations / detection_frames * 100):.2f}%" if detection_frames > 0 else "0%", "#ff9800"),
            ("Compliance Grade", grade, grade_color),
            ("Safety Status", status, grade_color)
        ]

        for metric_name, metric_value, color in detection_metrics:
            st.markdown(f"""
            <div class="metric-row" style="--metric-color: {color};">
                <span class="metric-name">{metric_name}</span>
                <span class="metric-value">{metric_value}</span>
            </div>
            """, unsafe_allow_html=True)


def display_download_options(results, output_path, processing_time, settings, unique_id=None):
    """Display comprehensive download options"""

    st.markdown("### 📥 Download All Results")

    st.markdown("""
    **📦 Available Downloads:**
    Get all your processed results in multiple formats for documentation, analysis, and sharing.
    """)

    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("#### 📹 Video Downloads")

        video_data = None

        if os.path.exists(output_path):
            with open(output_path, 'rb') as f:
                video_data = f.read()
        elif hasattr(st.session_state, 'processed_video_data') and st.session_state.processed_video_data:
            video_data = st.session_state.processed_video_data

        if video_data:
            file_size = len(video_data) / (1024 * 1024)

            download_key = f"download_video_{unique_id}" if unique_id else "download_video"
            st.download_button(
                "📹 **Download Processed Video**",
                video_data,
                file_name=f"ppe_processed_{datetime.now().strftime('%Y%m%d_%H%M%S')}.mp4",
                mime="video/mp4",
                use_container_width=True,
                help=f"Download the video with PPE detection overlays ({file_size:.1f} MB)",
                key=download_key
            )

            st.success(f"✅ Video ready ({file_size:.1f} MB)")
        else:
            st.error("❌ Video file not available")
            st.info("💡 Try processing a video first")
    
    with col2:
        st.markdown("#### 📊 Data Downloads")
        
        report_data = {
            'processing_info': {
                'timestamp': datetime.now().isoformat(),
                'processing_time': processing_time,
                'speed_boost': settings.get('skip', 1),
                'settings': settings
            },
            'summary': {
                'total_frames': results['processed_frames'],
                'detection_frames': results.get('detection_frames', 0),
                'total_violations': results['total_violations'],
                'average_compliance_rate': results.get('average_compliance_rate', 0)
            },
            'violations': results.get('frame_violations', []),
            'compliance_timeline': results.get('compliance_timeline', [])
        }
        
        download_key = f"download_json_{unique_id}" if unique_id else "download_json"
        st.download_button(
            "📄 **Download Full Report (JSON)**",
            json.dumps(report_data, indent=2),
            file_name=f"ppe_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
            mime="application/json",
            use_container_width=True,
            help="Complete analysis data in JSON format",
            key=download_key
        )
    
    with col3:
        st.markdown("#### 📋 Summary Downloads")
        
        if results.get('frame_violations'):
            violation_summary = []
            for v in results['frame_violations']:
                violation_summary.append({
                    'Frame': v['frame'],
                    'Timestamp_Seconds': f"{v['timestamp']:.1f}",
                    'Violation_Count': len(v['violations']),
                    'Violation_Types': ', '.join([viol['type'] for viol in v['violations']]),
                    'Confidence_Scores': ', '.join([f"{viol['confidence']:.2f}" for viol in v['violations']])
                })
            
            df = pd.DataFrame(violation_summary)
            csv_data = df.to_csv(index=False)
            
            download_key = f"download_csv_{unique_id}" if unique_id else "download_csv"
            st.download_button(
                "📊 **Download Violations (CSV)**",
                csv_data,
                file_name=f"violations_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv",
                use_container_width=True,
                help="Violation data in spreadsheet format",
                key=download_key
            )
        else:
            st.success("✅ No violations to download")
    
    st.markdown("---")
    st.markdown("#### ℹ️ Download Information")
    
    st.info("""
    **📁 File Formats:**
    - **MP4 Video**: Processed video with detection overlays
    - **JSON Report**: Complete analysis data for further processing
    - **CSV Data**: Violation data for spreadsheet analysis
    
    **💡 Tips:**
    - JSON files can be imported into other analysis tools
    - CSV files open directly in Excel or Google Sheets
    - Videos can be shared for review or documentation
    """)
