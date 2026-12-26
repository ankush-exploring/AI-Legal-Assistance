"""Generates two synthetic multi-page legal PDF contracts for reproducible RAG evals."""

from pathlib import Path
import fitz  # PyMuPDF

OUT_DIR = Path(__file__).resolve().parent / "sample_docs"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def write_pdf(filename: str, pages: list[str]) -> Path:
    doc = fitz.open()
    for page_text in pages:
        page = doc.new_page(width=612, height=792)  # US Letter
        rect = fitz.Rect(54, 54, 558, 738)
        page.insert_textbox(rect, page_text, fontsize=11, fontname="helv")
    out_path = OUT_DIR / filename
    doc.save(out_path)
    doc.close()
    return out_path


NDA_PAGES = [
    (
        "MUTUAL NON-DISCLOSURE AGREEMENT (SAMPLE_NDA)\n\n"
        "Effective Date: January 15, 2026\n"
        "Parties: Northstar Analytics Inc. (Disclosing Party) and Meridian Cloud Labs (Receiving Party).\n\n"
        "Section 1.1 Definitions.\n"
        "'Confidential Information' means any non-public technical architecture, pricing schedules, "
        "customer lists, source code, security audit reports, or business plans disclosed by either party "
        "in written, visual, or oral form and marked or reasonably understood to be confidential.\n\n"
        "Section 1.2 Exclusions.\n"
        "Confidential Information does not include information that: (a) is publicly available without breach; "
        "(b) was rightfully known to the Receiving Party prior to disclosure; (c) is independently developed "
        "without use of Confidential Information; or (d) is received from a third party without restriction.\n"
    ),
    (
        "Section 2.1 Confidentiality Obligations.\n"
        "The Receiving Party shall protect Confidential Information using at least reasonable care, "
        "and no less than the degree of care it uses to protect its own sensitive assets. Access shall be "
        "limited strictly to employees and contractors with a legitimate need to know who are bound by "
        "written confidentiality duties at least as protective as this Agreement.\n\n"
        "Section 2.2 Compelled Disclosure.\n"
        "If required by court order, subpoena, or governmental authority to disclose Confidential Information, "
        "the Receiving Party must provide written notice within five (5) business days prior to disclosure "
        "(where legally permitted) and cooperate reasonably with efforts to obtain a protective order.\n"
    ),
    (
        "Section 3.1 Term of Agreement.\n"
        "This Agreement remains in effect for three (3) years from the Effective Date, unless terminated "
        "earlier by either party upon thirty (30) days prior written notice.\n\n"
        "Section 3.2 Return and Destruction (Reference Code NDA-302).\n"
        "Within ten (10) business days following termination or written request, the Receiving Party must "
        "promptly return or permanently destroy all copies of Confidential Information, including electronic "
        "backups, and deliver an officer-signed certificate of destruction.\n\n"
        "Section 3.3 Survival.\n"
        "Obligations regarding trade secrets survive indefinitely; general confidentiality obligations "
        "survive for five (5) years after expiration or termination of this Agreement.\n"
    ),
    (
        "Section 4.1 Injunctive Relief.\n"
        "Both parties acknowledge that unauthorized disclosure may cause irreparable harm for which monetary "
        "damages alone are inadequate. The Disclosing Party may seek immediate injunctive or equitable relief "
        "without the requirement of posting a bond.\n\n"
        "Section 4.2 Governing Law and Jurisdiction.\n"
        "This Agreement shall be governed by and construed in accordance with the laws of the State of Delaware, "
        "without regard to conflict-of-laws principles. Exclusive venue for any dispute shall lie in the state "
        "or federal courts located in Wilmington, Delaware.\n"
    ),
]

MSA_PAGES = [
    (
        "MASTER SERVICES AGREEMENT (SAMPLE_MSA)\n\n"
        "Section 5.1 Scope of Services.\n"
        "Provider (Vertex Systems LLC) shall deliver enterprise software integration, cloud migration, "
        "and ongoing maintenance services as described in individually executed Statements of Work (SOWs).\n\n"
        "Section 5.2 Payment Terms and Late Fees (Invoice Code INV-45).\n"
        "Client shall pay all undisputed invoices within forty-five (45) calendar days of receipt (Net 45). "
        "Overdue amounts accrue interest at 1.5% per month or the maximum rate permitted by law, whichever "
        "is lower. Client may withhold payment on disputed amounts provided written notice is sent within 15 days.\n"
    ),
    (
        "Section 6.1 Intellectual Property Ownership.\n"
        "Upon full payment of applicable fees, all custom deliverables created specifically for Client under "
        "an SOW shall be assigned to Client as 'Work Made for Hire'. Provider retains ownership of all "
        "pre-existing tools, libraries, and generic frameworks, granting Client a perpetual, royalty-free, "
        "non-exclusive license to use them inside the delivered software.\n\n"
        "Section 6.2 Limitation of Liability Cap (Clause REF-250K).\n"
        "Except for gross negligence, willful misconduct, or breach of confidentiality, each party's total "
        "cumulative liability under this Agreement shall not exceed the lesser of: (a) fees paid by Client "
        "in the twelve (12) months preceding the claim, or (b) two hundred fifty thousand US dollars ($250,000).\n"
    ),
    (
        "Section 7.1 Indemnification.\n"
        "Provider agrees to defend, indemnify, and hold harmless Client from third-party claims alleging "
        "that the custom deliverables infringe any United States patent, copyright, or trademark, provided "
        "Client gives prompt written notice and grants Provider sole control of defense and settlement.\n\n"
        "Section 7.2 Service Level Agreement (SLA-99.9).\n"
        "Provider guarantees 99.9% monthly uptime for hosted production environments, excluding scheduled "
        "maintenance windows. If uptime drops below 99.5% in any calendar month, Client receives a 10% "
        "service credit applied to the following month's invoice.\n"
    ),
    (
        "Section 8.1 Dispute Resolution and Arbitration (Rule AAA-801).\n"
        "Any controversy or claim arising out of this Agreement shall first be submitted to good-faith "
        "executive negotiation for fifteen (15) days. If unresolved, disputes shall be settled by binding "
        "arbitration administered by the American Arbitration Association (AAA) in New York City, New York.\n\n"
        "Section 8.2 Termination for Convenience and Cause.\n"
        "Client may terminate this Agreement for convenience upon sixty (60) days prior written notice, "
        "paying for all services rendered through the termination date. Either party may terminate for "
        "material breach if the breach remains uncured thirty (30) days after written notice.\n"
    ),
]


def main() -> None:
    p1 = write_pdf("sample_nda.pdf", NDA_PAGES)
    p2 = write_pdf("sample_msa.pdf", MSA_PAGES)
    print(f"Generated: {p1}")
    print(f"Generated: {p2}")


if __name__ == "__main__":
    main()
