"""Generate evals/sample_handbook.pdf - a fictional document with known facts to test against."""
from pathlib import Path
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer

SECTIONS = [
    ("Northwind Labs Employee Handbook", None),
    ("1. Working Hours", "Standard working hours at Northwind Labs are 9:30 AM to 6:00 PM, Monday to Friday. "
        "Employees must log at least 8 hours per day. The office is closed on weekends and on public holidays."),
    ("2. Leave Policy", "Every full-time employee receives 20 days of paid annual leave per calendar year. "
        "Employees also receive 10 days of paid sick leave per year. Unused annual leave can be carried forward, "
        "up to a maximum of 5 days. Maternity leave is 26 weeks and paternity leave is 2 weeks."),
    ("3. Remote Work", "Employees may work remotely up to 3 days per week with manager approval. "
        "Team meeting days are Tuesday and Thursday, and everyone must be in the office on those days."),
    ("4. Probation and Notice", "New employees complete a probation period of 90 days. "
        "After confirmation, the notice period for resignation is 60 days. "
        "During probation, the notice period is 15 days."),
    ("5. Expenses", "Business expenses must be submitted within 30 days of being incurred, with receipts attached. "
        "Claims for amounts above 10,000 rupees need approval from a department head. "
        "Reimbursements are paid in the next monthly payroll cycle."),
    ("6. Equipment", "Each employee is issued a laptop on joining. Laptops are refreshed every 3 years. "
        "Lost or stolen equipment must be reported to the IT helpdesk within 24 hours."),
    ("7. Learning Budget", "Each employee has an annual learning budget of 25,000 rupees for courses, "
        "books and certifications. Unused budget does not roll over to the next year."),
    ("8. Health Insurance", "Northwind Labs provides group health insurance with a cover of 5 lakh rupees per employee. "
        "Spouse and up to two children can be added at no extra cost. Claims are handled through the HR portal and "
        "cashless treatment is available at network hospitals."),
    ("9. Public Holidays", "The company observes 12 public holidays each year. The holiday list is published on the intranet "
        "every January. If a holiday falls on a weekend, no compensatory day off is given."),
    ("10. Travel Policy", "Domestic flights must be booked in economy class at least 7 days in advance. Hotel stays are capped at "
        "6,000 rupees per night. Employees receive a daily meal allowance of 800 rupees while travelling on business."),
    ("11. Information Security", "Passwords must be at least 12 characters long and changed every 90 days. Multi-factor "
        "authentication is mandatory for all company accounts. Employees must never share credentials or store company data on "
        "personal cloud drives."),
    ("12. Code of Conduct", "Northwind Labs has zero tolerance for harassment or discrimination. Concerns can be reported to the "
        "HR team or anonymously through the ethics hotline. Retaliation against anyone who reports in good faith is prohibited and "
        "may lead to termination."),
    ("13. Performance Reviews", "Performance reviews are held twice a year, in June and December. Ratings use a five point scale. "
        "Salary revisions are decided after the December review and take effect from April 1."),
]

def main():
    out = Path(__file__).with_name("sample_handbook.pdf")
    styles = getSampleStyleSheet()
    story = []
    for i, (head, body) in enumerate(SECTIONS):
        story.append(Paragraph(head, styles["Title" if i == 0 else "Heading2"]))
        if body:
            story.append(Paragraph(body, styles["BodyText"]))
        story.append(Spacer(1, 12))
    SimpleDocTemplate(str(out), pagesize=A4).build(story)
    print(f"wrote {out}")

if __name__ == "__main__":
    main()
