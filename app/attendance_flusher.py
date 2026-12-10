import os
import datetime
import calendar
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter

from database import get_connection, get_all_students

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
EXPORTS_DIR = os.path.join(BASE_DIR, "exports")
os.makedirs(EXPORTS_DIR, exist_ok=True)

def calculate_monthly_summary(month_year=None, subject=None):
    """
    Calculates monthly attendance summary for all students, with optional subject filtering.
    month_year format: 'YYYY-MM' (e.g. '2026-11'). If None, current month is used.
    subject: optional subject string filter or 'All'.
    """
    now = datetime.datetime.now()
    if not month_year:
        month_year = now.strftime("%Y-%m")

    year, month = map(int, month_year.split("-"))
    start_date = f"{month_year}-01"
    _, last_day = calendar.monthrange(year, month)
    end_date = f"{month_year}-{last_day:02d}"

    selected_subject = (subject or "All").strip()
    conn = get_connection()
    cursor = conn.cursor()

    # Get distinct active recording days in this month (optionally per subject)
    if selected_subject and selected_subject != "All":
        cursor.execute("""
            SELECT COUNT(DISTINCT date) as working_days
            FROM attendance
            WHERE date BETWEEN ? AND ? AND subject = ?
        """, (start_date, end_date, selected_subject))
    else:
        cursor.execute("""
            SELECT COUNT(DISTINCT date) as working_days
            FROM attendance
            WHERE date BETWEEN ? AND ?
        """, (start_date, end_date))

    row = cursor.fetchone()
    working_days = row["working_days"] if row and row["working_days"] > 0 else 1

    # Get all active students
    students = get_all_students()

    # Get present count for each student in this month
    if selected_subject and selected_subject != "All":
        cursor.execute("""
            SELECT student_id, COUNT(DISTINCT date) as present_days
            FROM attendance
            WHERE date BETWEEN ? AND ? AND subject = ?
            GROUP BY student_id
        """, (start_date, end_date, selected_subject))
    else:
        cursor.execute("""
            SELECT student_id, COUNT(DISTINCT date) as present_days
            FROM attendance
            WHERE date BETWEEN ? AND ?
            GROUP BY student_id
        """, (start_date, end_date))

    present_map = {r["student_id"]: r["present_days"] for r in cursor.fetchall()}
    conn.close()

    summary_list = []
    for s in students:
        sid = s["student_id"]
        p_days = present_map.get(sid, 0)
        p_days = min(p_days, working_days)
        a_days = max(0, working_days - p_days)
        pct = round((p_days / working_days) * 100, 1)

        if pct >= 75.0:
            status = "Good"
        elif pct >= 60.0:
            status = "Warning"
        else:
            status = "Defaulter"

        summary_list.append({
            "student_id": sid,
            "name": s["name"],
            "subject": selected_subject,
            "department": s.get("department", "General"),
            "year": s.get("year", "1st Year"),
            "division": s.get("division", "A"),
            "month_year": month_year,
            "total_days": working_days,
            "present_days": p_days,
            "absent_days": a_days,
            "attendance_percentage": pct,
            "status": status
        })

    summary_list.sort(key=lambda x: x["attendance_percentage"], reverse=True)
    return {
        "month_year": month_year,
        "subject": selected_subject,
        "working_days": working_days,
        "total_enrolled": len(students),
        "students": summary_list
    }

def export_monthly_excel(month_year=None, subject=None):
    """
    Exports a styled Excel spreadsheet (.xlsx) calculating monthly attendance percentages,
    including subject-wise information.
    """
    summary = calculate_monthly_summary(month_year, subject)
    m_year = summary["month_year"]
    subj_label = summary["subject"]

    wb = Workbook()
    ws = wb.active
    ws.title = f"Attendance_{m_year}"

    # Styles
    title_font = Font(name="Calibri", size=16, bold=True, color="1E3A8A")
    subtitle_font = Font(name="Calibri", size=11, italic=True, color="4B5563")
    header_font = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
    data_font = Font(name="Calibri", size=10)
    bold_data_font = Font(name="Calibri", size=10, bold=True)

    header_fill = PatternFill(start_color="1E3A8A", end_color="1E3A8A", fill_type="solid")
    good_fill = PatternFill(start_color="DCFCE7", end_color="DCFCE7", fill_type="solid")
    warn_fill = PatternFill(start_color="FEF9C3", end_color="FEF9C3", fill_type="solid")
    danger_fill = PatternFill(start_color="FEE2E2", end_color="FEE2E2", fill_type="solid")
    zebra_fill = PatternFill(start_color="F9FAFB", end_color="F9FAFB", fill_type="solid")

    thin_border = Border(
        left=Side(style='thin', color='E5E7EB'),
        right=Side(style='thin', color='E5E7EB'),
        top=Side(style='thin', color='E5E7EB'),
        bottom=Side(style='thin', color='E5E7EB')
    )

    # 1. Header Title
    ws.merge_cells("A1:I1")
    ws["A1"] = f"SMART ATTENDANCE SYSTEM - MONTHLY REPORT [{subj_label.upper()}]"
    ws["A1"].font = title_font
    ws["A1"].alignment = Alignment(horizontal="center", vertical="center")
    ws.row_dimensions[1].height = 35

    # 2. Metadata Subtitle
    ws.merge_cells("A2:I2")
    ws["A2"] = f"Month: {m_year} | Subject: {subj_label} | Total Enrolled: {summary['total_enrolled']} | Total Working Days: {summary['working_days']} | Exported: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"
    ws["A2"].font = subtitle_font
    ws["A2"].alignment = Alignment(horizontal="center", vertical="center")
    ws.row_dimensions[2].height = 20

    # 3. Table Headers
    headers = [
        "Student ID / Roll No",
        "Student Name",
        "Subject",
        "Department",
        "Total Days",
        "Days Present",
        "Days Absent",
        "Attendance %",
        "Eligibility Status"
    ]

    header_row = 4
    ws.row_dimensions[header_row].height = 26

    for col_num, h_text in enumerate(headers, 1):
        cell = ws.cell(row=header_row, column=col_num, value=h_text)
        cell.font = header_font
        cell.fill = header_fill
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)

    # 4. Populate Data Rows
    current_row = 5
    for item in summary["students"]:
        ws.row_dimensions[current_row].height = 20

        cells = [
            ws.cell(row=current_row, column=1, value=item["student_id"]),
            ws.cell(row=current_row, column=2, value=item["name"]),
            ws.cell(row=current_row, column=3, value=item["subject"]),
            ws.cell(row=current_row, column=4, value=item["department"]),
            ws.cell(row=current_row, column=5, value=item["total_days"]),
            ws.cell(row=current_row, column=6, value=item["present_days"]),
            ws.cell(row=current_row, column=7, value=item["absent_days"]),
            ws.cell(row=current_row, column=8, value=f"{item['attendance_percentage']}%"),
            ws.cell(row=current_row, column=9, value=item["status"])
        ]

        # Formatting
        cells[0].alignment = Alignment(horizontal="center")
        cells[1].alignment = Alignment(horizontal="left")
        cells[2].alignment = Alignment(horizontal="center")
        cells[3].alignment = Alignment(horizontal="center")
        cells[4].alignment = Alignment(horizontal="center")
        cells[5].alignment = Alignment(horizontal="center")
        cells[6].alignment = Alignment(horizontal="center")
        cells[7].alignment = Alignment(horizontal="right")
        cells[8].alignment = Alignment(horizontal="center")

        pct = item["attendance_percentage"]
        if pct >= 75.0:
            status_fill = good_fill
            font_color = Font(name="Calibri", size=10, bold=True, color="166534")
        elif pct >= 60.0:
            status_fill = warn_fill
            font_color = Font(name="Calibri", size=10, bold=True, color="854D0E")
        else:
            status_fill = danger_fill
            font_color = Font(name="Calibri", size=10, bold=True, color="991B1B")

        for c in cells:
            c.font = data_font
            c.border = thin_border
            if current_row % 2 == 0:
                c.fill = zebra_fill

        cells[7].font = font_color
        cells[8].fill = status_fill
        cells[8].font = font_color

        current_row += 1

    # Auto-adjust column widths
    for col in ws.columns:
        max_len = 0
        col_letter = get_column_letter(col[0].column)
        for cell in col:
            try:
                if cell.value:
                    max_len = max(max_len, len(str(cell.value)))
            except Exception:
                pass
        ws.column_dimensions[col_letter].width = max(max_len + 4, 12)

    subj_clean = subj_label.replace(" ", "_").replace("/", "_")
    filename = f"Attendance_Report_{m_year}_{subj_clean}.xlsx"
    filepath = os.path.join(EXPORTS_DIR, filename)
    wb.save(filepath)
    print(f"[EXCEL EXPORT] Successfully generated report: {filepath}")
    return filepath

def flush_old_attendance_records(retention_days=30):
    """
    Flushes raw attendance records older than retention_days (default 30 days = 1 month),
    while preserving and calculating historical monthly percentage summaries in monthly_reports.
    """
    cutoff_date = (datetime.datetime.now() - datetime.timedelta(days=retention_days)).strftime("%Y-%m-%d")

    conn = get_connection()
    cursor = conn.cursor()

    # Find distinct older months in attendance table
    cursor.execute("""
        SELECT DISTINCT substr(date, 1, 7) as month_year
        FROM attendance
        WHERE date < ?
    """, (cutoff_date,))
    past_months = [r["month_year"] for r in cursor.fetchall()]

    archived_count = 0
    exported_files = []

    # Calculate and archive each month before deletion
    for m_year in past_months:
        summary = calculate_monthly_summary(m_year)
        # Export Excel backup
        excel_path = export_monthly_excel(m_year)
        exported_files.append(excel_path)

        for s in summary["students"]:
            cursor.execute("""
                SELECT id FROM monthly_reports
                WHERE student_id = ? AND month_year = ? AND subject = ?
            """, (s["student_id"], s["month_year"], s.get("subject", "General")))
            existing_arch = cursor.fetchone()
            if existing_arch:
                cursor.execute("""
                    UPDATE monthly_reports
                    SET student_name = ?, department = ?, total_days = ?, present_days = ?,
                        absent_days = ?, attendance_percentage = ?, status_label = ?,
                        flushed_at = CURRENT_TIMESTAMP
                    WHERE id = ?
                """, (
                    s["name"],
                    s["department"],
                    s["total_days"],
                    s["present_days"],
                    s["absent_days"],
                    s["attendance_percentage"],
                    s["status"],
                    existing_arch["id"],
                ))
            else:
                cursor.execute("""
                    INSERT INTO monthly_reports
                    (student_id, student_name, subject, department, month_year, total_days, present_days, absent_days, attendance_percentage, status_label)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    s["student_id"],
                    s["name"],
                    s.get("subject", "General"),
                    s["department"],
                    s["month_year"],
                    s["total_days"],
                    s["present_days"],
                    s["absent_days"],
                    s["attendance_percentage"],
                    s["status"]
                ))
            archived_count += 1

    # Now flush raw records older than cutoff date
    cursor.execute("DELETE FROM attendance WHERE date < ?", (cutoff_date,))
    deleted_records = cursor.rowcount

    conn.commit()
    conn.close()

    print(f"[FLUSHER] Flushed {deleted_records} raw attendance logs older than {cutoff_date}.")
    print(f"[FLUSHER] Archived {archived_count} monthly student percentage records.")

    return {
        "success": True,
        "cutoff_date": cutoff_date,
        "deleted_records": deleted_records,
        "archived_records": archived_count,
        "archived_months": past_months,
        "exported_excel_files": exported_files
    }

def get_monthly_archives():
    """Returns past monthly percentage archives from monthly_reports table."""
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("""
        SELECT * FROM monthly_reports
        ORDER BY month_year DESC, attendance_percentage DESC
    """)
    records = [dict(r) for r in cursor.fetchall()]
    conn.close()
    return records
