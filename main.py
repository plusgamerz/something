from docx import Document

doc = Document()
doc.add_heading('Something Special', 0)
doc.add_paragraph('This document was generated automatically.')
doc.save('something_doc.docx')
