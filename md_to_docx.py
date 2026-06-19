"""
Convert the research paper markdown to a professionally formatted Word .docx file.
"""
import re
from docx import Document
from docx.shared import Pt, Inches, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn

def set_cell_shading(cell, color_hex):
    """Set background shading for a table cell."""
    shading = cell._element.get_or_add_tcPr()
    shd = shading.makeelement(qn('w:shd'), {
        qn('w:fill'): color_hex,
        qn('w:val'): 'clear'
    })
    shading.append(shd)

def add_formatted_run(paragraph, text, bold=False, italic=False, size=11, font_name='Times New Roman', color=None):
    """Add a formatted run to a paragraph."""
    run = paragraph.add_run(text)
    run.bold = bold
    run.italic = italic
    run.font.size = Pt(size)
    run.font.name = font_name
    if color:
        run.font.color.rgb = RGBColor(*color)
    return run

def clean_text(text):
    """Remove markdown escaping artifacts."""
    text = text.replace('\\[', '[').replace('\\]', ']')
    text = text.replace('\\+', '+').replace('\\-', '-')
    text = text.replace('\\.', '.').replace('\\*', '*')
    text = text.replace('\\&', '&')
    text = text.replace('\\_', '_')
    # Clean up LaTeX-style formatting for plain text
    text = text.replace('\\\\frac{', 'frac{').replace('\\\\mu', 'μ').replace('\\\\sigma', 'σ')
    text = text.replace('\\\\times', '×').replace('\\\\gamma', 'γ')
    text = text.replace('\\\\alpha', 'α').replace('\\\\text{', 'text{')
    text = text.replace('\\\\sum', 'Σ').replace('\\\\in', '∈')
    text = text.replace('\\\\mathbb{R}', 'ℝ')
    text = text.replace('\\=', '=')
    text = re.sub(r'\*\*([^*]+)\*\*', r'\1', text)  # Remove bold markers (handled separately)
    text = re.sub(r'\*([^*]+)\*', r'\1', text)  # Remove italic markers
    text = re.sub(r'`([^`]+)`', r'\1', text)  # Remove code markers
    return text.strip()

def parse_table(line):
    """Parse a markdown table line into rows."""
    # Split by | and clean
    clean_line = clean_text(line)
    # Find all table rows (split by | ... |)
    rows = []
    parts = clean_line.split('|')
    # Remove empty first/last from leading/trailing |
    parts = [p.strip() for p in parts if p.strip()]
    
    # Check if this is a separator row
    if all(re.match(r'^[-:]+$', p) for p in parts):
        return None, True
    
    return parts, False

def extract_bold_sections(text):
    """Extract bold and non-bold segments from text."""
    segments = []
    pattern = r'\*\*([^*]+)\*\*'
    last_end = 0
    for match in re.finditer(pattern, text):
        if match.start() > last_end:
            segments.append((text[last_end:match.start()], False))
        segments.append((match.group(1), True))
        last_end = match.end()
    if last_end < len(text):
        segments.append((text[last_end:], False))
    return segments

def extract_italic_sections(text):
    """Extract italic and non-italic segments from text."""
    segments = []
    pattern = r'\*([^*]+)\*'
    last_end = 0
    for match in re.finditer(pattern, text):
        if match.start() > last_end:
            segments.append((text[last_end:match.start()], False))
        segments.append((match.group(1), True))
        last_end = match.end()
    if last_end < len(text):
        segments.append((text[last_end:], False))
    return segments

def add_rich_paragraph(doc, text, style='Normal', size=11, alignment=None, space_after=6, space_before=0):
    """Add a paragraph with mixed bold/italic formatting."""
    p = doc.add_paragraph()
    if alignment:
        p.alignment = alignment
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.space_before = Pt(space_before)
    
    # Parse bold sections
    bold_pattern = r'\*\*([^*]+)\*\*'
    italic_pattern = r'\*([^*]+)\*'
    
    # Combined pattern: bold first, then italic
    combined = r'(\*\*[^*]+\*\*|\*[^*]+\*)'
    parts = re.split(combined, text)
    
    for part in parts:
        if not part:
            continue
        if part.startswith('**') and part.endswith('**'):
            content = clean_text(part[2:-2])
            add_formatted_run(p, content, bold=True, size=size)
        elif part.startswith('*') and part.endswith('*') and not part.startswith('**'):
            content = clean_text(part[1:-1])
            add_formatted_run(p, content, italic=True, size=size)
        else:
            content = clean_text(part)
            add_formatted_run(p, content, size=size)
    
    return p

def main():
    # Read the markdown file
    with open(r'c:\BE project\Copy of Stock Market Prediction with Machine Learning_ A Regime-Aware Hybrid Transformer Framework.md', 'r', encoding='utf-8') as f:
        content = f.read()
    
    lines = content.split('\n')
    
    doc = Document()
    
    # ── Page Setup ──
    for section in doc.sections:
        section.top_margin = Cm(2.54)
        section.bottom_margin = Cm(2.54)
        section.left_margin = Cm(2.54)
        section.right_margin = Cm(2.54)
    
    # ── Default Style ──
    style = doc.styles['Normal']
    style.font.name = 'Times New Roman'
    style.font.size = Pt(11)
    style.paragraph_format.space_after = Pt(6)
    style.paragraph_format.line_spacing = 1.15
    
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        
        # Skip empty lines
        if not line:
            i += 1
            continue
        
        # ── Title (# **...**) ──
        if line.startswith('# **'):
            title_text = re.sub(r'^#\s*\*\*', '', line).rstrip('*').strip()
            title_text = clean_text(title_text)
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_after = Pt(18)
            p.paragraph_format.space_before = Pt(24)
            add_formatted_run(p, title_text, bold=True, size=16)
            i += 1
            continue
        
        # ── Section Headers (**N\. Title**) ──
        section_match = re.match(r'^\*\*(\d+)\\\.\s*(.+?)\*\*\s*(.*)', line)
        if section_match:
            section_num = section_match.group(1)
            section_title = clean_text(section_match.group(2))
            remainder = section_match.group(3).strip()
            
            # Add section heading
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.space_before = Pt(18)
            p.paragraph_format.space_after = Pt(6)
            add_formatted_run(p, f'{section_num}. {section_title}', bold=True, size=13)
            
            # If there's text after the heading on the same line
            if remainder:
                add_rich_paragraph(doc, remainder, size=11)
            
            i += 1
            continue
        
        # ── Sub-headers (**Bold Title** followed by content) ──
        subheader_match = re.match(r'^\*\*(.+?)\*\*\s*(.*)', line)
        if subheader_match and not line.startswith('* **'):
            sub_title = clean_text(subheader_match.group(1))
            remainder = subheader_match.group(2).strip()
            
            # Check if it's a Keywords line
            if sub_title.startswith('Keywords:'):
                p = doc.add_paragraph()
                p.paragraph_format.space_after = Pt(12)
                add_formatted_run(p, 'Keywords: ', bold=True, size=11)
                kw_text = clean_text(remainder if remainder else sub_title.replace('Keywords:', ''))
                add_formatted_run(p, kw_text, italic=True, size=11)
                i += 1
                continue
            
            # Check if it's a Table
            if sub_title.startswith('Table'):
                # Table caption
                p = doc.add_paragraph()
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p.paragraph_format.space_before = Pt(12)
                p.paragraph_format.space_after = Pt(6)
                add_formatted_run(p, sub_title, bold=True, size=10)
                
                # Parse table from remainder
                if '|' in remainder:
                    table_text = remainder
                    # Split into rows by | pattern
                    # Find header row, separator, and data rows
                    row_texts = table_text.split(' | | ')
                    
                    # Actually, let's parse more carefully
                    # The table is all on one line with | separators
                    cells = [c.strip() for c in table_text.split('|') if c.strip()]
                    
                    # Filter out separator rows (---) 
                    cells = [c for c in cells if not re.match(r'^[-:]+$', c)]
                    
                    if 'Table 1' in sub_title:
                        # 4-column table: Year, Author, Technique, Findings
                        ncols = 4
                    elif 'Table 2' in sub_title:
                        # 2-column table
                        ncols = 2
                    else:
                        ncols = 2
                    
                    # Split cells into rows
                    headers = cells[:ncols]
                    data_cells = cells[ncols:]
                    nrows = len(data_cells) // ncols
                    
                    table = doc.add_table(rows=1 + nrows, cols=ncols)
                    table.style = 'Table Grid'
                    table.alignment = WD_TABLE_ALIGNMENT.CENTER
                    
                    # Header row
                    for j, header in enumerate(headers):
                        cell = table.rows[0].cells[j]
                        cell.text = ''
                        p = cell.paragraphs[0]
                        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                        add_formatted_run(p, clean_text(header), bold=True, size=9)
                        set_cell_shading(cell, 'D9E2F3')
                    
                    # Data rows
                    for r in range(nrows):
                        for c in range(ncols):
                            idx = r * ncols + c
                            if idx < len(data_cells):
                                cell = table.rows[r + 1].cells[c]
                                cell.text = ''
                                p = cell.paragraphs[0]
                                cell_text = clean_text(data_cells[idx])
                                # Check for bold
                                if cell_text.startswith('**') or '**' in data_cells[idx]:
                                    add_formatted_run(p, cell_text, bold=True, size=9)
                                else:
                                    add_formatted_run(p, cell_text, size=9)
                    
                    # Set column widths
                    if ncols == 4:
                        widths = [Inches(0.6), Inches(1.2), Inches(1.8), Inches(2.8)]
                    else:
                        widths = [Inches(4.0), Inches(2.4)]
                    for row in table.rows:
                        for j, width in enumerate(widths):
                            if j < len(row.cells):
                                row.cells[j].width = width
                    
                    doc.add_paragraph()  # Spacer
                
                i += 1
                continue
            
            # Regular sub-header
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(12)
            p.paragraph_format.space_after = Pt(4)
            add_formatted_run(p, sub_title, bold=True, size=11)
            
            if remainder:
                # Check if remainder has more bold sub-sections
                add_rich_paragraph(doc, remainder, size=11)
            
            i += 1
            continue
        
        # ── Numbered list items ──
        num_match = re.match(r'^(\d+)\.\s+(.*)', line)
        if num_match:
            num = num_match.group(1)
            item_text = num_match.group(2)
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Cm(1.27)
            p.paragraph_format.first_line_indent = Cm(-0.63)
            p.paragraph_format.space_after = Pt(4)
            
            # Parse bold sub-header within item
            item_bold_match = re.match(r'\*\*(.+?)\*\*\s*(.*)', item_text)
            if item_bold_match:
                add_formatted_run(p, f'{num}. ', size=11)
                add_formatted_run(p, clean_text(item_bold_match.group(1)), bold=True, size=11)
                if item_bold_match.group(2):
                    add_formatted_run(p, ' ' + clean_text(item_bold_match.group(2)), size=11)
            else:
                add_formatted_run(p, f'{num}. {clean_text(item_text)}', size=11)
            
            i += 1
            continue
        
        # ── Bullet list items (* **...**) ──
        bullet_match = re.match(r'^\*\s+\*\*(.+?)\*\*\s*(.*)', line)
        if bullet_match:
            bullet_title = clean_text(bullet_match.group(1))
            bullet_text = clean_text(bullet_match.group(2))
            
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Cm(1.27)
            p.paragraph_format.first_line_indent = Cm(-0.63)
            p.paragraph_format.space_after = Pt(4)
            add_formatted_run(p, '• ', size=11)
            add_formatted_run(p, bullet_title, bold=True, size=11)
            if bullet_text:
                add_formatted_run(p, ' ' + bullet_text, size=11)
            
            i += 1
            continue
        
        # ── Plain bullet items ──
        plain_bullet = re.match(r'^\*\s+(.+)', line)
        if plain_bullet and not line.startswith('**'):
            text = plain_bullet.group(1)
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Cm(1.27)
            p.paragraph_format.first_line_indent = Cm(-0.63)
            p.paragraph_format.space_after = Pt(4)
            
            bold_match = re.match(r'\*\*(.+?)\*\*\s*(.*)', text)
            if bold_match:
                add_formatted_run(p, '• ', size=11)
                add_formatted_run(p, clean_text(bold_match.group(1)), bold=True, size=11)
                if bold_match.group(2):
                    add_formatted_run(p, ' ' + clean_text(bold_match.group(2)), size=11)
            else:
                add_formatted_run(p, '• ' + clean_text(text), size=11)
            
            i += 1
            continue
        
        # ── References (special handling) ──
        if '9\\. References' in line or '9. References' in line:
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(18)
            p.paragraph_format.space_after = Pt(6)
            add_formatted_run(p, '9. References', bold=True, size=13)
            
            # Extract individual references
            ref_text = re.sub(r'^\*\*9\\\.\s*References\*\*\s*', '', line).strip()
            ref_text = clean_text(ref_text)
            
            # Split by [N] pattern
            refs = re.split(r'(\[\d+\])', ref_text)
            current_ref = ''
            for part in refs:
                if re.match(r'\[\d+\]', part):
                    if current_ref.strip():
                        rp = doc.add_paragraph()
                        rp.paragraph_format.left_indent = Cm(1.27)
                        rp.paragraph_format.first_line_indent = Cm(-1.27)
                        rp.paragraph_format.space_after = Pt(2)
                        add_formatted_run(rp, current_ref.strip(), size=10)
                    current_ref = part
                else:
                    current_ref += part
            if current_ref.strip():
                rp = doc.add_paragraph()
                rp.paragraph_format.left_indent = Cm(1.27)
                rp.paragraph_format.first_line_indent = Cm(-1.27)
                rp.paragraph_format.space_after = Pt(2)
                add_formatted_run(rp, current_ref.strip(), size=10)
            
            i += 1
            continue
        
        # ── Default: regular paragraph ──
        add_rich_paragraph(doc, line, size=11)
        i += 1
    
    # Save
    output_path = r'c:\BE project\Research_Paper_Corrected.docx'
    doc.save(output_path)
    print(f'Successfully saved to: {output_path}')

if __name__ == '__main__':
    main()
