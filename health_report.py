import sqlite3
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from datetime import datetime
from fpdf import FPDF

DB_PATH = "predictions.db"

def generate_report(days=7):
    """Generate a weekly model health and prediction summary report."""

    conn = sqlite3.connect(DB_PATH)

    # Summary stats
    summary = pd.read_sql_query(f"""
        SELECT
            COUNT(*)                                          AS total_predictions,
            ROUND(AVG(failure_prob) * 100, 2)                AS avg_failure_prob_pct,
            SUM(CASE WHEN risk_level='CRITICAL' THEN 1 END)  AS critical_alerts,
            SUM(CASE WHEN risk_level='WARNING'  THEN 1 END)  AS warnings,
            ROUND(AVG(health_score), 1)                      AS avg_health_score,
            MIN(health_score)                                AS min_health_score
        FROM predictions
        WHERE timestamp >= datetime('now', '-{days} days')
    """, conn)

    # Daily breakdown
    daily = pd.read_sql_query(f"""
        SELECT
            DATE(timestamp)               AS date,
            COUNT(*)                      AS readings,
            ROUND(AVG(health_score), 1)   AS avg_health,
            SUM(CASE WHEN risk_level='CRITICAL' THEN 1 ELSE 0 END) AS alerts
        FROM predictions
        WHERE timestamp >= datetime('now', '-{days} days')
        GROUP BY DATE(timestamp)
        ORDER BY date
    """, conn)

    conn.close()

    # Create chart
    if not daily.empty:
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7))
        fig.suptitle(
            f'Pump Health Report — {datetime.now().strftime("%d %b %Y")}',
            fontsize=14, fontweight='bold'
        )

        ax1.plot(daily['date'], daily['avg_health'],
                 color='#1D9E75', linewidth=2, marker='o')
        ax1.axhline(y=70, color='orange', linestyle='--',
                    linewidth=1, label='Warning threshold (70%)')
        ax1.axhline(y=50, color='red', linestyle='--',
                    linewidth=1, label='Critical threshold (50%)')
        ax1.set_title('Average daily health score')
        ax1.set_ylabel('Health score (%)')
        ax1.set_ylim(0, 100)
        ax1.legend(fontsize=9)
        ax1.tick_params(axis='x', rotation=30)

        bar_colors = ['#D85A30' if a > 5 else '#1D9E75'
                      for a in daily['alerts']]
        ax2.bar(daily['date'], daily['alerts'], color=bar_colors)
        ax2.set_title('Critical alerts per day')
        ax2.set_ylabel('Number of alerts')
        ax2.tick_params(axis='x', rotation=30)

        plt.tight_layout()
        chart_path = 'report_chart.png'
        plt.savefig(chart_path, dpi=150, bbox_inches='tight')
        plt.close()
    else:
        chart_path = None

    # Build PDF
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 18)
    pdf.cell(0, 12, "Pump Predictive Maintenance Report", ln=True)

    pdf.set_font("Helvetica", "", 11)
    pdf.set_text_color(120, 120, 120)
    pdf.cell(0, 8,
        f"Generated: {datetime.now().strftime('%d %B %Y, %H:%M')} | "
        f"Period: last {days} days", ln=True)
    pdf.ln(4)

    # Summary box
    pdf.set_font("Helvetica", "B", 13)
    pdf.set_text_color(0, 0, 0)
    pdf.cell(0, 10, "Executive Summary", ln=True)
    pdf.set_font("Helvetica", "", 11)

    row = summary.iloc[0]
    lines = [
        f"Total predictions logged:    {int(row['total_predictions'])}",
        f"Average health score:        {row['avg_health_score']}%",
        f"Lowest health score:         {row['min_health_score']}%",
        f"Average failure probability: {row['avg_failure_prob_pct']}%",
        f"Critical alerts raised:      {int(row['critical_alerts'] or 0)}",
        f"Warning alerts raised:       {int(row['warnings'] or 0)}",
    ]
    for line in lines:
        pdf.cell(0, 9, line, ln=True)

    pdf.ln(4)

    # Chart
    if chart_path:
        pdf.set_font("Helvetica", "B", 13)
        pdf.cell(0, 10, "Daily Trends", ln=True)
        pdf.image(chart_path, w=180)
        pdf.ln(4)

    # Daily table
    if not daily.empty:
        pdf.set_font("Helvetica", "B", 13)
        pdf.cell(0, 10, "Daily Breakdown", ln=True)
        pdf.set_font("Helvetica", "B", 10)
        for col in ["Date", "Readings", "Avg Health (%)", "Critical Alerts"]:
            pdf.cell(45, 8, col, border=1)
        pdf.ln()
        pdf.set_font("Helvetica", "", 10)
        for _, r in daily.iterrows():
            pdf.cell(45, 8, str(r['date']),     border=1)
            pdf.cell(45, 8, str(r['readings']), border=1)
            pdf.cell(45, 8, str(r['avg_health']), border=1)
            pdf.cell(45, 8, str(int(r['alerts'])), border=1)
            pdf.ln()

    # Save
    report_path = f"pump_report_{datetime.now().strftime('%Y%m%d')}.pdf"
    pdf.output(report_path)
    print(f"\nReport saved: {report_path}")
    return report_path

if __name__ == "__main__":
    generate_report(days=7)