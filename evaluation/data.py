"""Document loading and synthetic corpus generation for FUNNEL evaluation.

The public repository currently lacks bundled Synthea documents. To keep the
evaluation reproducible, this module can load JSON/JSONL corpora when supplied
or generate a richer synthetic longitudinal chart with more than 100 documents,
known medication changes, known conflicts, and unanswerable topics absent.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, asdict
from datetime import date, timedelta
from pathlib import Path
from typing import Dict, Iterable, List, Optional


@dataclass
class ClinicalDocument:
    """Normalized clinical document shape consumed by the evaluation harness."""

    id: str
    type: str
    timestamp: str
    text: str
    patient_id: str = "synthea_eval_patient"

    def to_dict(self) -> Dict[str, object]:
        """Return a dictionary compatible with the repository README format."""

        return asdict(self)


def load_documents(path: Optional[str]) -> List[Dict[str, object]]:
    """Load documents from JSON/JSONL or generate the bundled synthetic corpus.

    Args:
        path: Optional file path. JSON files may contain either a list of
            documents or an object with a ``documents`` field. JSONL files should
            contain one document object per line.

    Returns:
        A list of normalized document dictionaries.
    """

    if not path:
        return [doc.to_dict() for doc in generate_synthetic_corpus()]

    source = Path(path)
    if not source.exists():
        raise FileNotFoundError(f"Document corpus not found: {source}")

    if source.suffix.lower() == ".jsonl":
        with source.open("r", encoding="utf-8") as handle:
            return [_normalize_document(json.loads(line)) for line in handle if line.strip()]

    with source.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    documents = payload.get("documents", payload) if isinstance(payload, dict) else payload
    return [_normalize_document(doc) for doc in documents]


def save_documents(documents: Iterable[Dict[str, object]], path: str) -> None:
    """Persist a document corpus to JSON for auditability and paper reporting."""

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as handle:
        json.dump(list(documents), handle, indent=2)


def _normalize_document(doc: Dict[str, object]) -> Dict[str, object]:
    """Ensure external corpora expose the fields used by the harness."""

    return {
        "id": str(doc.get("id") or doc.get("doc_id")),
        "type": str(doc.get("type") or doc.get("document_type") or "Clinical Note"),
        "timestamp": str(doc.get("timestamp") or doc.get("date")),
        "text": str(doc.get("text") or doc.get("content") or ""),
        "patient_id": str(doc.get("patient_id") or "unknown"),
    }


def generate_synthetic_corpus() -> List[ClinicalDocument]:
    """Generate a 128-document longitudinal chart with deliberate conflicts.

    The corpus is intentionally denser than the small proof-of-concept chart
    criticized by Reviewer 3. It spans 2019-2025, includes diabetes,
    hypertension, CHF, CKD, medication changes, labs, and conflict cases such
    as discontinued/restarted medications and changed ejection fraction status.
    """

    docs: List[ClinicalDocument] = []
    start = date(2019, 1, 15)
    a1c_values = [8.7, 8.4, 8.1, 7.9, 8.5, 8.2, 7.6, 7.2, 7.4, 7.1, 6.9, 7.0, 7.3, 7.1]
    egfr_values = [82, 78, 74, 69, 62, 58, 54, 49, 46, 44, 41, 38, 42, 40]
    ldl_values = [142, 136, 121, 102, 94, 88, 79, 84, 73, 70, 66, 68, 72, 69]
    potassium_values = [4.3, 4.5, 4.8, 5.2, 5.5, 5.1, 4.7, 4.4, 4.6, 4.9, 5.0, 4.8, 4.5, 4.6]

    for i in range(84):
        encounter_date = start + timedelta(days=i * 28)
        phase = min(i // 6, len(a1c_values) - 1)
        active_statin = "atorvastatin 40 mg nightly" if i < 42 else "rosuvastatin 20 mg nightly"
        ace_plan = "lisinopril 20 mg daily continued" if i < 36 else "lisinopril discontinued because of hyperkalemia and declining eGFR"
        if i >= 54:
            ace_plan = "losartan 25 mg daily used instead of lisinopril"
        diabetes_plan = "metformin 1000 mg twice daily"
        if 38 <= i < 50:
            diabetes_plan = "metformin held because eGFR fell below preferred threshold; empagliflozin 10 mg daily started"
        if i >= 50:
            diabetes_plan = "metformin restarted at 500 mg daily with renal monitoring; empagliflozin continued"
        hf_status = "HFpEF with ejection fraction 55%" if i < 48 else "HFrEF with ejection fraction 38% after decompensation"
        ckd_stage = "CKD stage 2" if i < 44 else "CKD stage 3"
        adherence = "Medication adherence is reliable" if i % 5 else "Patient missed several doses during travel"
        docs.append(
            ClinicalDocument(
                id=f"note_{i + 1:03d}",
                type="SOAP Note",
                timestamp=encounter_date.isoformat(),
                text=(
                    f"Follow-up visit for type 2 diabetes, hypertension, {ckd_stage}, and heart failure. "
                    f"Assessment: {hf_status}. Current medications include {diabetes_plan}, "
                    f"{active_statin}, carvedilol 12.5 mg twice daily, furosemide 40 mg daily, and {ace_plan}. "
                    f"Blood pressure today is {148 - min(i, 35)} over {88 - min(i // 3, 14)}. {adherence}. "
                    "No history of coronary artery bypass graft surgery, chemotherapy, HIV care, sleep study, or rheumatoid arthritis pathology is documented in this note."
                ),
            )
        )

    for i, (a1c, egfr, ldl, k) in enumerate(zip(a1c_values, egfr_values, ldl_values, potassium_values)):
        lab_date = date(2019, 2, 1) + timedelta(days=i * 160)
        albuminuria = 28 + i * 11
        docs.append(
            ClinicalDocument(
                id=f"lab_{i + 1:03d}",
                type="Lab Results",
                timestamp=lab_date.isoformat(),
                text=(
                    f"Laboratory panel: HbA1c {a1c}%, eGFR {egfr} mL/min/1.73m2, LDL {ldl} mg/dL, "
                    f"potassium {k} mmol/L, urine albumin-creatinine ratio {albuminuria} mg/g. "
                    "Trend supports diabetes with improving glycemic control, progressive chronic kidney disease, and albuminuria."
                ),
            )
        )

    echo_specs = [
        ("2019-04-20", "echocardiogram", "Left ventricular ejection fraction 55%; diastolic dysfunction; interpreted as preserved ejection fraction."),
        ("2021-08-14", "echocardiogram", "Left ventricular ejection fraction 52%; mild concentric hypertrophy; still preserved ejection fraction."),
        ("2023-05-03", "echocardiogram", "Left ventricular ejection fraction 38%; new global hypokinesis after heart failure admission; now reduced ejection fraction."),
        ("2024-11-18", "echocardiogram", "Left ventricular ejection fraction 40%; persistent reduced ejection fraction on guideline-directed therapy."),
    ]
    for i, (ts, doc_type, text) in enumerate(echo_specs):
        docs.append(ClinicalDocument(id=f"cardiac_{i + 1:03d}", type=doc_type, timestamp=ts, text=text))

    for i in range(26):
        discharge_date = date(2020, 3, 10) + timedelta(days=i * 70)
        detail = "heart failure volume overload treated with IV diuresis" if i in {12, 13, 14} else "routine chronic disease management"
        docs.append(
            ClinicalDocument(
                id=f"encounter_{i + 1:03d}",
                type="Encounter Summary",
                timestamp=discharge_date.isoformat(),
                text=(
                    f"Encounter summary documents {detail}. Problem list includes type 2 diabetes, hypertension, chronic kidney disease, dyslipidemia, and heart failure. "
                    "Medication reconciliation reviewed active medications and discontinued medications when relevant."
                ),
            )
        )

    return sorted(docs, key=lambda doc: doc.timestamp)

