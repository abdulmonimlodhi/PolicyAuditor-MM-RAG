import matplotlib.pyplot as plt
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas
from reportlab.lib.utils import ImageReader
import os

def create_test_policy():
    pdf_file = "sample_policy.pdf"
    image_file = "safety_chart.png"

    # --- Step 1: Generate a Sample Chart (Visual Data) ---
    print("[System] Generating safety chart image...")
    plt.figure(figsize=(5, 3))
    categories = ['PPE Use', 'Site Cleanliness', 'Tool Safety', 'Inspection Rate']
    scores = [95, 80, 60, 85] # Tool Safety is low to provide a 'finding' for the AI
    plt.bar(categories, scores, color=['green', 'green', 'red', 'green'])
    plt.title("Construction Site Compliance - Q1 2026")
    plt.ylabel("Compliance %")
    plt.savefig(image_file)
    plt.close()

    # --- Step 2: Create the PDF ---
    print(f"[System] Creating {pdf_file}...")
    c = canvas.Canvas(pdf_file, pagesize=letter)
    width, height = letter

    # Page 1: Textual Policy
    c.setFont("Helvetica-Bold", 16)
    c.drawString(100, 750, "Standard Operating Procedure: Site Safety")
    
    c.setFont("Helvetica", 12)
    text_content = [
        "1. Overview: This document outlines safety protocols for the Lahore Project.",
        "2. Personal Protective Equipment (PPE): All staff must wear helmets and vests.",
        "3. Inspection Penalty: Failure to complete a daily safety inspection results",
        "   in a mandatory $500 fine per occurrence.",
        "4. Equipment Maintenance: Tools must be checked weekly for wear and tear."
    ]
    
    y = 710
    for line in text_content:
        c.drawString(100, y, line)
        y -= 20

    # Page 2: Visual Audit Data
    c.showPage()
    c.setFont("Helvetica-Bold", 14)
    c.drawString(100, 750, "Visual Audit Data: Compliance Trends")
    
    # Insert the chart we generated
    img = ImageReader(image_file)
    c.drawImage(img, 100, 450, width=400, height=250)
    
    c.setFont("Helvetica-Oblique", 10)
    c.drawString(100, 430, "Figure 1.1: Visual representation of Q1 compliance metrics.")

    c.save()
    
    # Cleanup temporary image
    if os.path.exists(image_file):
        os.remove(image_file)
        
    print(f"[Success] '{pdf_file}' created with text and visual data.")

if __name__ == "__main__":
    create_test_policy()