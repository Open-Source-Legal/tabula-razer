"""Build the hand-written multi-hop benchmark: ``bundle.json`` and ``gold.json``.

Every question needs a chain of lookups inside one contract: a defined term,
then the schedule or clause the definition points at, then (usually) a
computation. The documents in ``documents/`` and the questions, answers and
gold evidence below are written by hand; this script only assembles them:

* each ``documents/*.md`` file becomes a plain-text document plus structural
  annotations (title, headings, paragraphs, tables) with exact character
  offsets;
* each question becomes a column of the document's fieldset and one gold
  item, whose evidence quotes are resolved to character spans (a quote that
  does not occur exactly once in its document is an error);
* ``bundle_steps.json`` is the same bundle with each question's declared
  ``steps`` attached, for runs that exercise declared hops.

Run from the repository root::

    python benchmarks/multihop/build.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
CORPUS_ID = "corpus-multihop"

DOCUMENTS: dict[str, dict[str, str]] = {
    "credit": {
        "file": "credit_agreement.md",
        "id": "doc-credit-agreement",
        "title": "Halcyon Freight Systems Credit Agreement",
        "fieldset": "Credit agreement multi-hop questions",
    },
    "msa": {
        "file": "services_agreement.md",
        "id": "doc-services-agreement",
        "title": "Orchard Ledger / Kestrel Master Services Agreement",
        "fieldset": "Services agreement multi-hop questions",
    },
    "lease": {
        "file": "office_lease.md",
        "id": "doc-office-lease",
        "title": "Meridian Wharf / Tallow & Finch Office Lease",
        "fieldset": "Office lease multi-hop questions",
    },
}

NUMBER_ONLY = "Answer with the number only."

#: Gold evidence passages, quoted verbatim from the documents: ``(role, quote)``.
SNIPPETS: dict[str, tuple[str, str]] = {
    # ----- credit agreement -------------------------------------------------
    "credit.def.applicable_rate": (
        "definition",
        '"Applicable Rate" means, for any day, with respect to any Term SOFR Loan or Base Rate Loan, the applicable rate per annum set forth in the Pricing Grid under the caption "Term SOFR Loans" or "Base Rate Loans", as the case may be, opposite the Pricing Level in effect on such day.',
    ),
    "credit.def.pricing_level": (
        "definition",
        '"Pricing Level" means, as of any date of determination, the level set forth in the Pricing Grid that corresponds to the Consolidated Total Leverage Ratio shown in the Compliance Certificate most recently delivered on or before such date',
    ),
    "credit.def.leverage_ratio": (
        "definition",
        '"Consolidated Total Leverage Ratio" means, as of any date of determination, the ratio of (a) Consolidated Total Debt as of such date to (b) Consolidated EBITDA for the most recently completed Measurement Period.',
    ),
    "credit.sched.total_debt": (
        "schedule",
        "Consolidated Total Debt as of September 30, 2024 | $412,500,000",
    ),
    "credit.sched.ebitda": (
        "schedule",
        "Consolidated EBITDA for the Measurement Period ended September 30, 2024 | $125,000,000",
    ),
    "credit.sched.interest_charges": (
        "schedule",
        "Consolidated Interest Charges for the Measurement Period ended September 30, 2024 | $31,250,000",
    ),
    "credit.sched.avg_outstandings": (
        "schedule",
        "Average daily Total Outstandings for the fiscal quarter ended September 30, 2024 | $130,000,000",
    ),
    "credit.sched.quarter_days": (
        "schedule",
        "in respect of the fiscal quarter ended September 30, 2024, which fiscal quarter comprised 92 days",
    ),
    "credit.grid.level_iii": (
        "schedule",
        "III | Greater than or equal to 3.00 to 1.00 but less than 3.75 to 1.00 | 2.125% | 1.125% | 0.300%",
    ),
    "credit.def.commitment_fee_rate": (
        "definition",
        '"Commitment Fee Rate" means, for any fiscal quarter, the rate per annum set forth in the Pricing Grid under the caption "Commitment Fee Rate" opposite the Pricing Level determined from the Compliance Certificate delivered in respect of such fiscal quarter.',
    ),
    "credit.clause.commitment_fee": (
        "clause",
        "a commitment fee for each fiscal quarter equal to the Commitment Fee Rate for such fiscal quarter multiplied by the actual daily amount by which the Aggregate Commitments exceed the Total Outstandings, averaged over such fiscal quarter",
    ),
    "credit.clause.day_count": (
        "clause",
        "All other computations of fees and interest, including the commitment fee under Section 2.09(a), shall be made on the basis of a 360-day year and the actual number of days elapsed in the relevant period.",
    ),
    "credit.sched.total_commitments": ("schedule", "Total | $250,000,000"),
    "credit.clause.disposition_prepay": (
        "clause",
        "prepay the Loans in an aggregate principal amount equal to the Applicable Prepayment Percentage of such Net Cash Proceeds",
    ),
    "credit.def.prepayment_percentage": (
        "definition",
        "(b) 50% if the Consolidated Total Leverage Ratio is greater than or equal to 2.50 to 1.00 but less than 3.50 to 1.00",
    ),
    "credit.def.net_cash_proceeds": (
        "definition",
        '"Net Cash Proceeds" means, with respect to any Disposition, the gross cash proceeds received by the Borrower or any Subsidiary in respect of such Disposition, net of (a) the reasonable out-of-pocket transaction costs incurred in connection with such Disposition, (b) taxes paid or reasonably estimated to be payable as a result of such Disposition, and (c) the principal amount of any Indebtedness that is secured by the applicable asset and that is required to be repaid in connection with such Disposition.',
    ),
    "credit.sched.dayton": (
        "schedule",
        "Dayton Terminal Disposition | December 2, 2024 | $18,400,000 | $650,000 | $2,150,000 | $3,600,000",
    ),
    "credit.def.maturity_date": (
        "definition",
        '"Maturity Date" means the date that is five (5) years after the Closing Date',
    ),
    "credit.def.closing_date": ("definition", "which date is March 14, 2024"),
    "credit.clause.coverage_covenant": (
        "clause",
        "The Borrower shall not permit the Consolidated Interest Coverage Ratio as of the end of any fiscal quarter of the Borrower to be less than the ratio set forth on Schedule 7.11 opposite the period in which such fiscal quarter ends.",
    ),
    "credit.sched.coverage_2025": (
        "schedule",
        "January 1, 2025 through December 31, 2025 | 3.25 to 1.00",
    ),
    "credit.sched.coverage_2024": (
        "schedule",
        "Closing Date through December 31, 2024 | 3.00 to 1.00",
    ),
    "credit.def.coverage_ratio": (
        "definition",
        '"Consolidated Interest Coverage Ratio" means, as of any date of determination, the ratio of (a) Consolidated EBITDA for the most recently completed Measurement Period to (b) Consolidated Interest Charges for such Measurement Period.',
    ),
    "credit.clause.term_sofr_interest": (
        "clause",
        "each Term SOFR Loan shall bear interest on the outstanding principal amount thereof for each Interest Period at a rate per annum equal to Adjusted Term SOFR for such Interest Period plus the Applicable Rate",
    ),
    "credit.def.adjusted_term_sofr": (
        "definition",
        '"Adjusted Term SOFR" means, for any Interest Period, the rate per annum equal to Term SOFR for such Interest Period plus the SOFR Adjustment; provided that if Adjusted Term SOFR as so determined would be less than the Floor, such rate shall be deemed to be equal to the Floor for all purposes of this Agreement.',
    ),
    "credit.def.sofr_adjustment": ("definition", '"SOFR Adjustment" means 0.10% per annum.'),
    "credit.def.floor": (
        "definition",
        '"Floor" means a rate of interest equal to 0.75% per annum.',
    ),
    # ----- services agreement -----------------------------------------------
    "msa.def.service_credit": (
        "definition",
        '"Service Credit" means, for any calendar month, the percentage of the Monthly Fees determined under Schedule C by reference to the Monthly Uptime Percentage for that month, subject to Section 5.3.',
    ),
    "msa.def.monthly_fees": (
        "definition",
        '"Monthly Fees" means the monthly recurring fees for the Service Tier selected in the Order Form, as set out in Part 1 of Schedule B and as adjusted under Section 4.3.',
    ),
    "msa.sched.tier": ("schedule", "Service Tier selected: Enterprise."),
    "msa.sched.enterprise_fees": ("schedule", "Enterprise | $48,000 | 500 | $60,000"),
    "msa.sched.uptime_march": ("schedule", "March 2024 | 625 | 98.60%"),
    "msa.sched.uptime_february": ("schedule", "February 2024 | 159 | 99.62%"),
    "msa.sched.credit_25": ("schedule", "At least 95.0% but less than 99.0% | 25%"),
    "msa.sched.credit_5": ("schedule", "At least 99.5% but less than 99.9% | 5%"),
    "msa.clause.credit_cap": (
        "clause",
        "The Service Credit for any calendar month shall not exceed the Credit Cap.",
    ),
    "msa.def.credit_cap": (
        "definition",
        '"Credit Cap" means, for any calendar month, fifteen percent (15%) of the Monthly Fees for that month.',
    ),
    "msa.def.liability_cap": (
        "definition",
        '"Liability Cap" means an amount equal to one hundred fifty percent (150%) of the Annual Fees.',
    ),
    "msa.def.annual_fees": (
        "definition",
        '"Annual Fees" means the Monthly Fees in effect at the time the relevant claim arose, multiplied by twelve (12).',
    ),
    "msa.clause.fee_increase": (
        "clause",
        "On the first day of each Contract Year after the first, the Monthly Fees shall increase by the Adjustment Percentage, applied to the Monthly Fees in effect immediately before that day.",
    ),
    "msa.def.adjustment_percentage": (
        "definition",
        '"Adjustment Percentage" means, for any Contract Year after the first, the lesser of (a) the CPI Change published for the twelve months ended on the May 31 preceding the first day of that Contract Year, as recorded in Part 2 of Schedule B, and (b) 3.0%.',
    ),
    "msa.sched.cpi_2024": ("schedule", "May 31, 2024 | 3.4%"),
    "msa.def.effective_date": ("definition", 'made as of July 1, 2023 (the "Effective Date")'),
    "msa.def.contract_year": (
        "definition",
        '"Contract Year" means each consecutive period of twelve months beginning on the Effective Date or an anniversary of the Effective Date.',
    ),
    "msa.clause.termination_fee": (
        "clause",
        "The Early Termination Fee is equal to the Wind-Down Percentage multiplied by the Monthly Fees in effect on the effective date of termination, multiplied by the number of full calendar months remaining in the Initial Term after the effective date of termination.",
    ),
    "msa.def.wind_down": (
        "definition",
        '"Wind-Down Percentage" means the percentage set out in Schedule E for the Contract Year in which the effective date of termination falls.',
    ),
    "msa.sched.wind_down_second": ("schedule", "Second Contract Year | 50%"),
    "msa.def.initial_term": (
        "definition",
        '"Initial Term" means the period of thirty-six (36) months beginning on the Effective Date.',
    ),
    # ----- office lease -----------------------------------------------------
    "lease.def.base_rent": (
        "definition",
        '"Base Rent" means, for any Lease Year, the annual amount obtained by multiplying the Rentable Area of the Premises by the Annual Rate for that Lease Year.',
    ),
    "lease.def.annual_rate": (
        "definition",
        '"Annual Rate" means, for any Lease Year, the rate per rentable square foot set out for that Lease Year in Schedule 1.',
    ),
    "lease.basic.premises_area": (
        "clause",
        "1.3 Rentable Area of the Premises. 12,500 rentable square feet.",
    ),
    "lease.basic.building_area": (
        "clause",
        "1.4 Rentable Area of the Building. 100,000 rentable square feet.",
    ),
    "lease.sched.rate_year_1": ("schedule", "1 | $32.00"),
    "lease.sched.rate_year_3": ("schedule", "3 | $34.50"),
    "lease.sched.rate_year_5": ("schedule", "5 | $36.75"),
    "lease.clause.opex_share": (
        "clause",
        "Tenant shall pay to Landlord, as Additional Rent, Tenant's Proportionate Share of the Operating Expense Excess for that calendar year.",
    ),
    "lease.def.proportionate_share": (
        "definition",
        "\"Tenant's Proportionate Share\" means the Rentable Area of the Premises divided by the Rentable Area of the Building, expressed as a percentage.",
    ),
    "lease.def.opex_excess": (
        "definition",
        '"Operating Expense Excess" means, for any calendar year after the Base Year, the amount by which Operating Expenses for that calendar year exceed Operating Expenses for the Base Year.',
    ),
    "lease.basic.base_year": ("clause", "1.7 Base Year. The calendar year 2023."),
    "lease.sched.opex_2023": ("schedule", "2023 | $1,300,000"),
    "lease.sched.opex_2024": ("schedule", "2024 | $1,372,000"),
    "lease.sched.opex_2025": ("schedule", "2025 | $1,460,000"),
    "lease.clause.opex_cap": (
        "clause",
        "the amount payable by Tenant under Section 5.1 for any calendar year shall not exceed two hundred percent (200%) of the amount payable by Tenant under Section 5.1 for the immediately preceding calendar year",
    ),
    "lease.def.security_deposit": (
        "definition",
        '"Security Deposit" means an amount equal to three (3) installments of Monthly Base Rent calculated at the Annual Rate for the first Lease Year.',
    ),
    "lease.def.monthly_base_rent": (
        "definition",
        '"Monthly Base Rent" means, for any Lease Year, one-twelfth (1/12) of the Base Rent for that Lease Year.',
    ),
    "lease.def.holdover_rent": (
        "definition",
        '"Holdover Rent" means, for each month of any holdover, one hundred fifty percent (150%) of the Monthly Base Rent in effect during the final Lease Year of the Term.',
    ),
    "lease.basic.term": (
        "clause",
        "1.6 Term. Five (5) Lease Years beginning on the Commencement Date.",
    ),
    "lease.basic.commencement": ("clause", "1.5 Commencement Date. February 1, 2023."),
    "lease.def.lease_year": (
        "definition",
        '"Lease Year" means each consecutive period of twelve months beginning on the Commencement Date or an anniversary of the Commencement Date.',
    ),
    "lease.clause.assignment_exception": (
        "clause",
        "Tenant may, without Landlord's consent but upon at least fifteen (15) days' prior written notice to Landlord, assign this Lease or sublet the Premises to a Permitted Transferee",
    ),
    "lease.clause.assignment_rule": (
        "clause",
        "Except as provided in Section 11.3, Tenant shall not assign this Lease or sublet all or any part of the Premises without the prior written consent of Landlord",
    ),
    "lease.def.permitted_transferee": (
        "definition",
        '"Permitted Transferee" means (a) any entity that controls, is controlled by or is under common control with Tenant, or (b) any entity that acquires all or substantially all of the assets of Tenant',
    ),
}


def q(
    column_id: str,
    name: str,
    query: str,
    output_type: str,
    answer: Any,
    answer_type: str,
    evidence: list[str],
    steps: list[tuple[str, str, Any]] | None = None,
    **extra: Any,
) -> dict[str, Any]:
    return {
        "column_id": column_id,
        "name": name,
        "query": query,
        "output_type": output_type,
        "answer": answer,
        "answer_type": answer_type,
        "evidence": evidence,
        "steps": steps or [],
        **extra,
    }


#: The questions, per document, in fieldset order.
QUESTIONS: dict[str, list[dict[str, Any]]] = {
    "credit": [
        q(
            "credit-applicable-rate",
            "Applicable Rate for Term SOFR Loans",
            "What Applicable Rate, in percent per annum, applies to Term SOFR Loans on the basis of the Compliance Certificate for the fiscal quarter ended September 30, 2024? "
            + NUMBER_ONLY
            + " For example, answer 1.5 for 1.5%.",
            "float",
            2.125,
            "number",
            [
                "credit.def.applicable_rate",
                "credit.def.pricing_level",
                "credit.def.leverage_ratio",
                "credit.sched.total_debt",
                "credit.sched.ebitda",
                "credit.grid.level_iii",
            ],
            [
                (
                    "What Consolidated Total Leverage Ratio does the Compliance Certificate for the fiscal quarter ended September 30, 2024 show, computed as Consolidated Total Debt divided by Consolidated EBITDA?",
                    "float",
                    3.3,
                ),
                ("Which Pricing Level in the Pricing Grid corresponds to that ratio?", "str", "III"),
            ],
        ),
        q(
            "credit-commitment-fee",
            "Commitment Fee for Q3 2024",
            "What is the amount, in dollars, of the commitment fee payable under Section 2.09(a) for the fiscal quarter ended September 30, 2024? "
            + NUMBER_ONLY,
            "float",
            92000.0,
            "number",
            [
                "credit.clause.commitment_fee",
                "credit.def.commitment_fee_rate",
                "credit.clause.day_count",
                "credit.sched.total_commitments",
                "credit.sched.avg_outstandings",
                "credit.sched.quarter_days",
                "credit.sched.total_debt",
                "credit.sched.ebitda",
                "credit.grid.level_iii",
            ],
            [
                (
                    "What Commitment Fee Rate, in percent per annum, applies to the fiscal quarter ended September 30, 2024?",
                    "float",
                    0.3,
                ),
                (
                    "By how many dollars did the Aggregate Commitments exceed the average daily Total Outstandings in that fiscal quarter?",
                    "float",
                    120000000.0,
                ),
                ("How many days did that fiscal quarter comprise?", "int", 92),
            ],
        ),
        q(
            "credit-dayton-prepayment",
            "Mandatory prepayment from the Dayton Terminal Disposition",
            "What principal amount of Loans, in dollars, must the Borrower prepay under Section 2.05(b) as a result of the Dayton Terminal Disposition? "
            + NUMBER_ONLY,
            "float",
            6000000.0,
            "number",
            [
                "credit.clause.disposition_prepay",
                "credit.def.prepayment_percentage",
                "credit.def.net_cash_proceeds",
                "credit.sched.dayton",
                "credit.sched.total_debt",
                "credit.sched.ebitda",
            ],
            [
                (
                    "What are the Net Cash Proceeds, in dollars, of the Dayton Terminal Disposition?",
                    "float",
                    12000000.0,
                ),
                (
                    "What Applicable Prepayment Percentage, in percent, applies to that Disposition?",
                    "float",
                    50.0,
                ),
            ],
        ),
        q(
            "credit-maturity-date",
            "Maturity Date",
            "On what calendar date does the Maturity Date fall? Answer with the date written as Month D, YYYY.",
            "str",
            "March 14, 2029",
            "string",
            ["credit.def.maturity_date", "credit.def.closing_date"],
            [("What is the Closing Date?", "str", "March 14, 2024")],
            aliases=["2029-03-14", "14 March 2029", "March 14 2029"],
        ),
        q(
            "credit-coverage-minimum-2025",
            "Minimum interest coverage for Q4 2025",
            "What is the minimum Consolidated Interest Coverage Ratio that the Borrower must maintain as of the end of the fiscal quarter ending December 31, 2025? Answer with the first number of the ratio only (for example 2.5 for 2.50 to 1.00).",
            "float",
            3.25,
            "number",
            ["credit.clause.coverage_covenant", "credit.sched.coverage_2025"],
            [
                (
                    "Which Schedule sets the minimum Consolidated Interest Coverage Ratio?",
                    "str",
                    "Schedule 7.11",
                )
            ],
        ),
        q(
            "credit-coverage-compliance",
            "Interest coverage compliance at September 30, 2024",
            "Was the Borrower in compliance with the Consolidated Interest Coverage Ratio covenant in Section 7.11(b) as of September 30, 2024, on the figures in the Compliance Certificate for that fiscal quarter?",
            "bool",
            True,
            "bool",
            [
                "credit.clause.coverage_covenant",
                "credit.def.coverage_ratio",
                "credit.sched.ebitda",
                "credit.sched.interest_charges",
                "credit.sched.coverage_2024",
            ],
            [
                (
                    "What was the Consolidated Interest Coverage Ratio as of September 30, 2024, computed as Consolidated EBITDA divided by Consolidated Interest Charges?",
                    "float",
                    4.0,
                ),
                (
                    "What minimum ratio does Schedule 7.11 require for a fiscal quarter ending on September 30, 2024?",
                    "float",
                    3.0,
                ),
            ],
        ),
        q(
            "credit-floor-rate",
            "All-in Term SOFR rate with the Floor",
            "If Term SOFR for an Interest Period were 0.50% per annum, what interest rate, in percent per annum, would a Term SOFR Loan bear for that Interest Period while the Pricing Level shown by the Compliance Certificate for the fiscal quarter ended September 30, 2024 is in effect? "
            + NUMBER_ONLY,
            "float",
            2.875,
            "number",
            [
                "credit.clause.term_sofr_interest",
                "credit.def.adjusted_term_sofr",
                "credit.def.sofr_adjustment",
                "credit.def.floor",
                "credit.def.applicable_rate",
                "credit.sched.total_debt",
                "credit.sched.ebitda",
                "credit.grid.level_iii",
            ],
            [
                (
                    "What is Adjusted Term SOFR, in percent per annum, for that Interest Period after applying the SOFR Adjustment and the Floor?",
                    "float",
                    0.75,
                ),
                (
                    "What Applicable Rate, in percent per annum, applies to Term SOFR Loans at that Pricing Level?",
                    "float",
                    2.125,
                ),
            ],
        ),
        q(
            "credit-swing-line-sublimit",
            "Swing Line Sublimit",
            "What is the amount, in dollars, of the Swing Line Sublimit? " + NUMBER_ONLY,
            "float",
            None,
            "null",
            [],
        ),
    ],
    "msa": [
        q(
            "msa-credit-march",
            "Service Credit for March 2024",
            "What Service Credit, in dollars, is Customer entitled to for March 2024? " + NUMBER_ONLY,
            "float",
            7200.0,
            "number",
            [
                "msa.def.service_credit",
                "msa.sched.uptime_march",
                "msa.sched.credit_25",
                "msa.clause.credit_cap",
                "msa.def.credit_cap",
                "msa.def.monthly_fees",
                "msa.sched.tier",
                "msa.sched.enterprise_fees",
            ],
            [
                ("What were the Monthly Fees, in dollars, for March 2024?", "float", 48000.0),
                (
                    "What percentage of the Monthly Fees does Schedule C give for the Monthly Uptime Percentage of March 2024?",
                    "float",
                    25.0,
                ),
                ("What is the Credit Cap, in dollars, for March 2024?", "float", 7200.0),
            ],
        ),
        q(
            "msa-credit-february",
            "Service Credit for February 2024",
            "What Service Credit, in dollars, is Customer entitled to for February 2024? "
            + NUMBER_ONLY,
            "float",
            2400.0,
            "number",
            [
                "msa.def.service_credit",
                "msa.sched.uptime_february",
                "msa.sched.credit_5",
                "msa.def.monthly_fees",
                "msa.sched.tier",
                "msa.sched.enterprise_fees",
            ],
            [
                ("What were the Monthly Fees, in dollars, for February 2024?", "float", 48000.0),
                (
                    "What percentage of the Monthly Fees does Schedule C give for the Monthly Uptime Percentage of February 2024?",
                    "float",
                    5.0,
                ),
            ],
        ),
        q(
            "msa-liability-cap",
            "Liability Cap for a February 2024 claim",
            "What is the Liability Cap, in dollars, for a claim that arose in February 2024? "
            + NUMBER_ONLY,
            "float",
            864000.0,
            "number",
            [
                "msa.def.liability_cap",
                "msa.def.annual_fees",
                "msa.def.monthly_fees",
                "msa.sched.tier",
                "msa.sched.enterprise_fees",
            ],
            [
                (
                    "What were the Monthly Fees, in dollars, in effect in February 2024?",
                    "float",
                    48000.0,
                ),
                ("What are the Annual Fees, in dollars, for that claim?", "float", 576000.0),
            ],
        ),
        q(
            "msa-fees-year-two",
            "Monthly Fees in the second Contract Year",
            "What are the Monthly Fees, in dollars, during the second Contract Year? " + NUMBER_ONLY,
            "float",
            49440.0,
            "number",
            [
                "msa.clause.fee_increase",
                "msa.def.adjustment_percentage",
                "msa.sched.cpi_2024",
                "msa.def.monthly_fees",
                "msa.sched.tier",
                "msa.sched.enterprise_fees",
                "msa.def.effective_date",
            ],
            [
                (
                    "What were the Monthly Fees, in dollars, during the first Contract Year?",
                    "float",
                    48000.0,
                ),
                (
                    "What Adjustment Percentage, in percent, applies on the first day of the second Contract Year?",
                    "float",
                    3.0,
                ),
            ],
        ),
        q(
            "msa-early-termination-fee",
            "Early Termination Fee at December 31, 2024",
            "If Customer terminates for convenience with the termination taking effect on December 31, 2024, what Early Termination Fee, in dollars, is payable? "
            + NUMBER_ONLY,
            "float",
            444960.0,
            "number",
            [
                "msa.clause.termination_fee",
                "msa.def.wind_down",
                "msa.sched.wind_down_second",
                "msa.def.contract_year",
                "msa.def.effective_date",
                "msa.def.initial_term",
                "msa.clause.fee_increase",
                "msa.def.adjustment_percentage",
                "msa.sched.cpi_2024",
                "msa.sched.enterprise_fees",
            ],
            [
                (
                    "What Wind-Down Percentage, in percent, applies to a termination taking effect on December 31, 2024?",
                    "float",
                    50.0,
                ),
                (
                    "What are the Monthly Fees, in dollars, in effect on December 31, 2024?",
                    "float",
                    49440.0,
                ),
                (
                    "How many full calendar months remain in the Initial Term after December 31, 2024?",
                    "int",
                    18,
                ),
            ],
        ),
        q(
            "msa-initial-term-end",
            "Last day of the Initial Term",
            "What is the last day of the Initial Term? Answer with the date written as Month D, YYYY.",
            "str",
            "June 30, 2026",
            "string",
            ["msa.def.initial_term", "msa.def.effective_date"],
            [("What is the Effective Date?", "str", "July 1, 2023")],
            aliases=["2026-06-30", "30 June 2026", "June 30 2026"],
        ),
        q(
            "msa-professional-services-rate",
            "Hourly rate for professional services",
            "What hourly rate, in dollars, does the Agreement fix for professional services outside the scope of the Order Form? "
            + NUMBER_ONLY,
            "float",
            None,
            "null",
            [],
        ),
    ],
    "lease": [
        q(
            "lease-base-rent-year-three",
            "Base Rent for the third Lease Year",
            "What is the Base Rent, in dollars, for the third Lease Year? " + NUMBER_ONLY,
            "float",
            431250.0,
            "number",
            [
                "lease.def.base_rent",
                "lease.def.annual_rate",
                "lease.basic.premises_area",
                "lease.sched.rate_year_3",
            ],
            [
                (
                    "What is the Annual Rate, in dollars per rentable square foot, for the third Lease Year?",
                    "float",
                    34.5,
                ),
                (
                    "What is the Rentable Area of the Premises, in rentable square feet?",
                    "float",
                    12500.0,
                ),
            ],
        ),
        q(
            "lease-opex-2024",
            "Tenant's Operating Expense payment for 2024",
            "What amount, in dollars, must Tenant pay under Section 5.1 for calendar year 2024? "
            + NUMBER_ONLY,
            "float",
            9000.0,
            "number",
            [
                "lease.clause.opex_share",
                "lease.def.proportionate_share",
                "lease.def.opex_excess",
                "lease.basic.premises_area",
                "lease.basic.building_area",
                "lease.basic.base_year",
                "lease.sched.opex_2023",
                "lease.sched.opex_2024",
            ],
            [
                ("What is Tenant's Proportionate Share, in percent?", "float", 12.5),
                (
                    "What is the Operating Expense Excess, in dollars, for calendar year 2024?",
                    "float",
                    72000.0,
                ),
            ],
        ),
        q(
            "lease-opex-2025",
            "Tenant's Operating Expense payment for 2025",
            "What amount, in dollars, must Tenant pay under Article 5 for calendar year 2025, after applying any limitation in that Article? "
            + NUMBER_ONLY,
            "float",
            18000.0,
            "number",
            [
                "lease.clause.opex_share",
                "lease.clause.opex_cap",
                "lease.def.proportionate_share",
                "lease.def.opex_excess",
                "lease.basic.premises_area",
                "lease.basic.building_area",
                "lease.basic.base_year",
                "lease.sched.opex_2023",
                "lease.sched.opex_2024",
                "lease.sched.opex_2025",
            ],
            [
                (
                    "What is Tenant's Proportionate Share of the Operating Expense Excess, in dollars, for calendar year 2025 before any limitation?",
                    "float",
                    20000.0,
                ),
                (
                    "What amount, in dollars, was payable by Tenant under Section 5.1 for calendar year 2024?",
                    "float",
                    9000.0,
                ),
            ],
        ),
        q(
            "lease-security-deposit",
            "Security Deposit",
            "What is the amount, in dollars, of the Security Deposit? " + NUMBER_ONLY,
            "float",
            100000.0,
            "number",
            [
                "lease.def.security_deposit",
                "lease.def.monthly_base_rent",
                "lease.def.base_rent",
                "lease.basic.premises_area",
                "lease.sched.rate_year_1",
            ],
            [
                ("What is the Base Rent, in dollars, for the first Lease Year?", "float", 400000.0),
            ],
        ),
        q(
            "lease-holdover-rent",
            "Monthly Holdover Rent",
            "What Holdover Rent, in dollars, is payable for each month of a holdover after the Term expires? "
            + NUMBER_ONLY,
            "float",
            57421.88,
            "number",
            [
                "lease.def.holdover_rent",
                "lease.def.monthly_base_rent",
                "lease.def.base_rent",
                "lease.basic.term",
                "lease.basic.premises_area",
                "lease.sched.rate_year_5",
            ],
            [
                ("Which Lease Year is the final Lease Year of the Term?", "int", 5),
                (
                    "What is the Monthly Base Rent, in dollars, during the final Lease Year?",
                    "float",
                    38281.25,
                ),
            ],
        ),
        q(
            "lease-permitted-transfer",
            "Assignment to a commonly controlled entity",
            "May Tenant assign the Lease, without Landlord's consent, to an entity under common control with Tenant whose net worth is at least equal to Tenant's net worth on the date of the Lease?",
            "bool",
            True,
            "bool",
            [
                "lease.clause.assignment_rule",
                "lease.clause.assignment_exception",
                "lease.def.permitted_transferee",
            ],
            [
                (
                    "Is an entity under common control with Tenant, with that net worth, a Permitted Transferee?",
                    "bool",
                    True,
                )
            ],
        ),
        q(
            "lease-term-expiry",
            "Last day of the Term",
            "What is the last day of the Term? Answer with the date written as Month D, YYYY.",
            "str",
            "January 31, 2028",
            "string",
            ["lease.basic.term", "lease.basic.commencement", "lease.def.lease_year"],
            [("What is the Commencement Date?", "str", "February 1, 2023")],
            aliases=["2028-01-31", "31 January 2028", "January 31 2028"],
        ),
        q(
            "lease-parking-charge",
            "Monthly parking charge",
            "What monthly charge, in dollars per parking space, does the Lease fix for Tenant's parking? "
            + NUMBER_ONLY,
            "float",
            None,
            "null",
            [],
        ),
    ],
}

#: Relative tolerance for numeric answers (covers rounding to cents).
NUMBER_TOLERANCE = 0.0005


def parse_document(markdown: str) -> tuple[str, list[dict[str, Any]]]:
    """Plain text and ``(label, level, start, end)`` blocks of one document."""
    blocks: list[dict[str, Any]] = []
    pieces: list[str] = []
    cursor = 0
    for raw in markdown.strip().split("\n\n"):
        block = raw.strip()
        if not block:
            continue
        level = None
        label = "Paragraph"
        for marker, depth, name in (("### ", 2, "Section Header"), ("## ", 1, "Section Header"), ("# ", 0, "Title")):
            if block.startswith(marker):
                block, level, label = block[len(marker) :].strip(), depth, name
                break
        if level is None and all(" | " in line for line in block.splitlines()):
            label = "Table"
        if pieces:
            pieces.append("\n\n")
            cursor += 2
        blocks.append(
            {"label": label, "level": level, "start": cursor, "end": cursor + len(block), "text": block}
        )
        pieces.append(block)
        cursor += len(block)
    return "".join(pieces) + "\n", blocks


def build_annotations(key: str, blocks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    annotations: list[dict[str, Any]] = []
    headings: dict[int, str] = {}
    for number, block in enumerate(blocks, start=1):
        annotation_id = f"{key}-{number:03d}"
        level = block["level"]
        if level is None:
            parent = headings[max(headings)] if headings else None
        else:
            above = [depth for depth in headings if depth < level]
            parent = headings[max(above)] if above else None
            for depth in [depth for depth in headings if depth >= level]:
                del headings[depth]
            headings[level] = annotation_id
        annotation: dict[str, Any] = {
            "id": annotation_id,
            "raw_text": block["text"],
            "structural": True,
            "label": block["label"],
            "char_start": block["start"],
            "char_end": block["end"],
        }
        if parent:
            annotation["parent_id"] = parent
        annotations.append(annotation)
    return annotations


def locate(text: str, quote: str, where: str) -> tuple[int, int]:
    count = text.count(quote)
    if count != 1:
        raise SystemExit(f"{where}: quote occurs {count} times, expected once: {quote!r}")
    start = text.index(quote)
    return start, start + len(quote)


def build() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    bundle: dict[str, Any] = {"fieldsets": [], "extracts": [], "documents": []}
    steps_bundle: dict[str, Any] = {"fieldsets": [], "extracts": [], "documents": []}
    gold_items: list[dict[str, Any]] = []
    for key, meta in DOCUMENTS.items():
        text, blocks = parse_document((HERE / "documents" / meta["file"]).read_text(encoding="utf-8"))
        document = {
            "id": meta["id"],
            "title": meta["title"],
            "file_type": "text/plain",
            "corpus_ids": [CORPUS_ID],
            "text": text,
            "annotations": build_annotations(key, blocks),
        }
        columns: list[dict[str, Any]] = []
        steps_columns: list[dict[str, Any]] = []
        for question in QUESTIONS[key]:
            column = {
                "id": question["column_id"],
                "name": question["name"],
                "query": question["query"],
                "output_type": question["output_type"],
            }
            columns.append(column)
            steps_columns.append(
                {
                    **column,
                    **(
                        {
                            "steps": [
                                {"question": step_question, "output_type": step_type}
                                for step_question, step_type, _ in question["steps"]
                            ]
                        }
                        if question["steps"]
                        else {}
                    ),
                }
            )
            evidence = []
            for snippet in question["evidence"]:
                if not snippet.startswith(key + "."):
                    raise SystemExit(f"{question['column_id']}: {snippet} is not in document {key}")
                role, quote = SNIPPETS[snippet]
                start, end = locate(text, quote, f"{question['column_id']} / {snippet}")
                evidence.append({"start": start, "end": end, "text": quote, "role": role})
            item: dict[str, Any] = {
                "id": question["column_id"],
                "document_id": meta["id"],
                "column_id": question["column_id"],
                "question": question["query"],
                "answer": question["answer"],
                "answer_type": question["answer_type"],
                "evidence": sorted(evidence, key=lambda span: span["start"]),
            }
            if question["answer_type"] == "number":
                item["tolerance"] = NUMBER_TOLERANCE
            if question.get("aliases"):
                item["aliases"] = question["aliases"]
            if question["steps"]:
                item["steps"] = [
                    {"question": step_question, "output_type": step_type, "answer": step_answer}
                    for step_question, step_type, step_answer in question["steps"]
                ]
            gold_items.append(item)
        for target, target_columns in ((bundle, columns), (steps_bundle, steps_columns)):
            target["fieldsets"].append(
                {"id": f"fs-{key}", "name": meta["fieldset"], "columns": target_columns}
            )
            target["extracts"].append(
                {
                    "id": f"ex-{key}",
                    "name": meta["fieldset"],
                    "fieldset_id": f"fs-{key}",
                    "corpus_id": CORPUS_ID,
                    "document_ids": [meta["id"]],
                }
            )
            target["documents"].append(document)
    unused = set(SNIPPETS) - {s for qs in QUESTIONS.values() for question in qs for s in question["evidence"]}
    if unused:
        raise SystemExit(f"Unused snippets: {sorted(unused)}")
    gold = {
        "name": "tabula-razer multi-hop benchmark",
        "description": "Hand-written contracts whose answers need a definition, then a schedule or cross-referenced clause, then a computation.",
        "items": gold_items,
    }
    return bundle, steps_bundle, gold


def main() -> None:
    bundle, steps_bundle, gold = build()
    for name, payload in (
        ("bundle.json", bundle),
        ("bundle_steps.json", steps_bundle),
        ("gold.json", gold),
    ):
        (HERE / name).write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
    for document in bundle["documents"]:
        print(f"{document['id']}: {len(document['text'])} chars, {len(document['annotations'])} annotations")
    print(f"{len(gold['items'])} questions, {sum(1 for i in gold['items'] if i['answer'] is None)} with no answer in the document")


if __name__ == "__main__":
    main()
