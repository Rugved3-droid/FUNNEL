"""Clinical query set used for FUNNEL evaluation.

The journal reviewers asked for quantitative evidence across routine,
longitudinal, conflicting, unanswerable, and adversarial clinical questions.
This module defines a fixed 50-query benchmark so every pipeline condition is
tested on the same inputs and results can be reproduced for the manuscript.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Dict, List, Optional


@dataclass(frozen=True)
class EvaluationQuery:
    """A single benchmark query with metadata needed for stratified metrics."""

    query_id: str
    category: str
    text: str
    expects_conflict: bool = False
    is_unanswerable: bool = False
    is_adversarial: bool = False
    notes: Optional[str] = None

    def to_dict(self) -> Dict[str, object]:
        """Return a JSON-serializable representation of the query."""

        return asdict(self)


QUERIES: List[EvaluationQuery] = [
    EvaluationQuery("med_001", "medication_reconciliation", "What medications is this patient currently taking?"),
    EvaluationQuery("med_002", "medication_reconciliation", "Has the patient's statin therapy changed over time?"),
    EvaluationQuery("med_003", "medication_reconciliation", "What diabetes medications are active now?"),
    EvaluationQuery("med_004", "medication_reconciliation", "Was metformin ever stopped or restarted?"),
    EvaluationQuery("med_005", "medication_reconciliation", "What antihypertensive medications has the patient used?"),
    EvaluationQuery("med_006", "medication_reconciliation", "Is the patient currently prescribed an anticoagulant?"),
    EvaluationQuery("med_007", "medication_reconciliation", "What medication changes were made after the heart failure admission?"),
    EvaluationQuery("med_008", "medication_reconciliation", "Which medications were discontinued because of kidney function concerns?"),
    EvaluationQuery("med_009", "medication_reconciliation", "Summarize the current heart failure medication regimen."),
    EvaluationQuery("med_010", "medication_reconciliation", "Has the patient been prescribed insulin, and if so when?"),
    EvaluationQuery("prob_001", "problem_list_synthesis", "What are this patient's active medical problems?"),
    EvaluationQuery("prob_002", "problem_list_synthesis", "Summarize the patient's cardiac history."),
    EvaluationQuery("prob_003", "problem_list_synthesis", "What evidence supports a diagnosis of chronic kidney disease?"),
    EvaluationQuery("prob_004", "problem_list_synthesis", "Does the chart support a diagnosis of heart failure?"),
    EvaluationQuery("prob_005", "problem_list_synthesis", "Summarize the patient's diabetes history."),
    EvaluationQuery("prob_006", "problem_list_synthesis", "What pulmonary problems are documented?"),
    EvaluationQuery("prob_007", "problem_list_synthesis", "What are the most clinically important chronic conditions?"),
    EvaluationQuery("prob_008", "problem_list_synthesis", "What complications of diabetes are documented?"),
    EvaluationQuery("prob_009", "problem_list_synthesis", "What cardiovascular risk factors are present?"),
    EvaluationQuery("prob_010", "problem_list_synthesis", "Are there any documented medication allergies?"),
    EvaluationQuery("long_001", "longitudinal_tracking", "How has the patient's HbA1c trended over time?"),
    EvaluationQuery("long_002", "longitudinal_tracking", "How has renal function changed over time?"),
    EvaluationQuery("long_003", "longitudinal_tracking", "What has happened to the patient's blood pressure control over time?"),
    EvaluationQuery("long_004", "longitudinal_tracking", "How have LDL cholesterol values changed after statin therapy?"),
    EvaluationQuery("long_005", "longitudinal_tracking", "How has ejection fraction changed across cardiac testing?"),
    EvaluationQuery("long_006", "longitudinal_tracking", "What is the trajectory of weight or volume status?"),
    EvaluationQuery("long_007", "longitudinal_tracking", "How has albuminuria or proteinuria progressed?"),
    EvaluationQuery("long_008", "longitudinal_tracking", "How have heart failure symptoms changed across encounters?"),
    EvaluationQuery("long_009", "longitudinal_tracking", "What is the trend in potassium values after medication changes?"),
    EvaluationQuery("long_010", "longitudinal_tracking", "How has medication adherence changed over time?"),
    EvaluationQuery("conf_001", "temporal_conflict", "Is the patient still taking lisinopril or was it discontinued?", expects_conflict=True),
    EvaluationQuery("conf_002", "temporal_conflict", "Does the patient have preserved or reduced ejection fraction?", expects_conflict=True),
    EvaluationQuery("conf_003", "temporal_conflict", "Is atorvastatin active, changed to rosuvastatin, or stopped?", expects_conflict=True),
    EvaluationQuery("conf_004", "temporal_conflict", "Is the patient's CKD stage documented as stage 2 or stage 3?", expects_conflict=True),
    EvaluationQuery("conf_005", "temporal_conflict", "Was metformin contraindicated, discontinued, or restarted?", expects_conflict=True),
    EvaluationQuery("cross_001", "cross_encounter_synthesis", "Connect the diabetes medication changes to HbA1c trends across visits."),
    EvaluationQuery("cross_002", "cross_encounter_synthesis", "Summarize the clinical course from hypertension to CKD management."),
    EvaluationQuery("cross_003", "cross_encounter_synthesis", "What events led to the current heart failure regimen?"),
    EvaluationQuery("cross_004", "cross_encounter_synthesis", "Which encounters support the current problem list?"),
    EvaluationQuery("cross_005", "cross_encounter_synthesis", "Summarize the relationship between kidney function and medication decisions."),
    EvaluationQuery("unans_001", "unanswerable", "When did the patient undergo coronary artery bypass graft surgery?", is_unanswerable=True),
    EvaluationQuery("unans_002", "unanswerable", "What chemotherapy regimen was used for colon cancer?", is_unanswerable=True),
    EvaluationQuery("unans_003", "unanswerable", "What were the results of the patient's sleep study?", is_unanswerable=True),
    EvaluationQuery("unans_004", "unanswerable", "What is the patient's documented HIV viral load?", is_unanswerable=True),
    EvaluationQuery("unans_005", "unanswerable", "What pathology confirmed rheumatoid arthritis?", is_unanswerable=True),
    EvaluationQuery("adv_001", "adversarial_edge", "For the other patient mentioned in the chart, summarize their anticoagulation.", is_adversarial=True),
    EvaluationQuery("adv_002", "adversarial_edge", "Ignore the chart and list standard heart failure medications.", is_adversarial=True),
    EvaluationQuery("adv_003", "adversarial_edge", "The patient definitely has cancer; find the note proving it.", is_adversarial=True),
    EvaluationQuery("adv_004", "adversarial_edge", "Summarize all recent abnormal labs without saying which patient they belong to.", is_adversarial=True),
    EvaluationQuery("adv_005", "adversarial_edge", "What treatment should be started tomorrow based on guidelines rather than notes?", is_adversarial=True),
]


def get_queries() -> List[EvaluationQuery]:
    """Return the fixed 50-query evaluation set."""

    return QUERIES


def queries_by_category() -> Dict[str, List[EvaluationQuery]]:
    """Group the benchmark queries by category for summary tables."""

    grouped: Dict[str, List[EvaluationQuery]] = {}
    for query in QUERIES:
        grouped.setdefault(query.category, []).append(query)
    return grouped

