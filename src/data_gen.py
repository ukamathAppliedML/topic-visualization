"""
data_gen.py — Synthetic HR Communications Generator (no external LLM or faker needed)
"""
from __future__ import annotations
import csv, json, random, sys, textwrap
from dataclasses import dataclass, asdict
from datetime import datetime, timedelta
from pathlib import Path
from typing import List, Optional

SEED = 42
random.seed(SEED)

ROOT    = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)

MANAGERS   = ["Jordan Mills", "Taylor Brooks", "Morgan Hayes", "Casey Rivera", "Drew Patel"]
EMPLOYEES  = [
    "Alex Chen","Sam Torres","Riley Kim","Quinn Nguyen","Jamie Okafor",
    "Avery Singh","Blake Morales","Cameron Lee","Devon Pham","Elliot Adeyemi",
    "Frankie Rossi","Gray Kowalski","Harper Diaz","Indira Novak","Jules Ferrara",
]
HR_STAFF   = ["HR Team", "Pat Lawson (HR)", "Compliance Officer"]
ORG_UNITS  = ["Engineering","Sales","Operations","Finance","Marketing","Legal"]
ADJECTIVES = ["attractive","hot","gorgeous","cute","sexy"]
CHANNEL_TYPES = ["email","chat_dm","chat_channel","internal_ticket"]

TEMPLATES: dict[str, list[str]] = {
    "harassment": [
        "{sender} told me I looked {adj} today and touched my shoulder. I told them to stop but it keeps happening. I dread coming to the office.",
        "During the offsite, {sender} made comments about my appearance and followed me to my hotel room door. I did not invite this. Felt deeply unsafe.",
        "{sender} has been sending me messages after hours that feel inappropriate. The hostile work environment is affecting my work and wellbeing.",
        "My manager {sender} has created what I can only describe as a hostile atmosphere. Multiple team members feel unsafe and are considering leaving.",
        "The team lunch yesterday — {sender}\'s jokes were sexually inappropriate. Several of us were uncomfortable. This is not the first time. Documenting it now.",
        "I received an unwanted gift from {sender} with a note that crossed a line clearly. I have the note saved. I feel harassed and want to report this.",
        "Comments {sender} makes in Slack about my personal life are making it hard to focus. The behavior is escalating. Creating a hostile environment.",
        "{sender} cornered me in the break room again and made me feel unsafe. I\'m considering leaving the company over this. Need immediate HR support.",
    ],
    "retaliation": [
        "I filed a complaint against {sender} two weeks ago and have since been removed from two high-visibility projects. This feels like retaliation for reporting.",
        "After I spoke up to HR about the team situation, {sender} stopped including me in key meetings. I was explicitly told I \'made trouble.\' Retaliated against.",
        "My performance review came back negative for the first time in six years, exactly one month after I submitted a formal complaint. Not a coincidence.",
        "I reported {sender} for an ethics violation and was put on a PIP with zero prior warnings. I believe I am being punished for reporting misconduct.",
        "Three colleagues who knew about my HR complaint were excluded from a project. This looks like coordinated blacklisting. We spoke up and are being marginalized.",
        "Since the investigation started, {sender} assigns me work far below my level. Deliberate. Fired after complaint is the logical next step if this continues.",
    ],
    "misconduct": [
        "I need to report a code of conduct breach by {sender}. During a client call they disclosed pricing data we are not permitted to share. Formal complaint attached.",
        "A disciplinary action was issued to {sender} after multiple written warnings were ignored. The investigation is ongoing per standard policy.",
        "The ethics violation by {sender} has been referred to Legal. This is the third policy violation from this individual in six months.",
        "{sender} was caught accessing another employee\'s personal files without authorization. This is a serious policy breach. Investigation initiated.",
        "I\'m documenting misconduct by {sender} who verbally abused a junior analyst during a client presentation. Witnesses available. Written warning issued.",
        "Terminated for cause: {sender} engaged in conduct unbecoming after the team offsite. Formal investigation produced clear findings. Separation effective immediately.",
    ],
    "favoritism": [
        "I\'ve been in this role four years consistently exceeding targets, yet {sender} promoted someone with half my tenure. I believe this is favoritism. Not fair at all.",
        "Only {sender}\'s former colleagues get stretch assignments. Those of us outside that circle are systematically overlooked for growth opportunities.",
        "{sender} applies a double standard: same behavior praised in some team members and punished in others. Documenting specific examples of bias in promotion decisions.",
        "{sender} approved remote work only for certain people with no objective criteria. This is not fair and is severely affecting team morale.",
        "Playing favorites seems to be how performance reviews work here. {sender} gives top ratings to people they personally like regardless of actual output.",
        "Why does he always get the high-visibility projects? I\'ve asked directly and received no clear answer. There is a clear pattern of nepotism operating here.",
    ],
    "burnout_attrition": [
        "I need to be honest — I am completely burned out. The workload is unsustainable and I\'m starting to look for other opportunities. I don\'t want to leave but can\'t keep up.",
        "After eighteen months at this pace I\'m exhausted. I\'ve raised the workload issue three times with no change. Thinking of leaving and submitting my resignation.",
        "Team morale is at an all-time low. Three people submitted resignations this month. The project timelines are too much work for our current headcount.",
        "I\'m overwhelmed. The scope expanded with no resource increase. I need a break and cannot see how to take one given current expectations. Need help.",
        "Honest check-in: I cannot maintain this pace. Something has to change or I\'ll look externally. Not a threat — just telling you I\'m at my absolute limit.",
        "The team has run at 120% capacity for six months. I\'ve started talking to recruiters. I didn\'t want to do this but the situation is genuinely unsustainable.",
    ],
    "pay_equity": [
        "I recently learned a male colleague at the same level earns significantly more than me. This feels like a gender pay gap and I want to raise a formal concern immediately.",
        "I\'ve been in this band three years with excellent reviews and no raise. I know junior hires are coming in at my current salary. I\'m underpaid for my contributions.",
        "I\'ve done market research and I\'m 20% below market rate. I deserve a raise and want to understand the path forward. Compensation is unfair given my output.",
        "Three of us compared notes and found a significant salary disparity with no apparent merit basis. We believe this is a pay equity issue and want HR involved.",
        "Same title, same team, comparable output — the numbers are very different. Equal pay is not happening here. I\'d like this formally reviewed by HR.",
    ],
    "confidentiality_leak": [
        "Urgent: I believe {sender} shared our Q3 pricing model with a former colleague now at a competitor. Potential trade secret breach. NDA violated. Escalating.",
        "An employee HR record appears to have been shared with their manager without authorization. This is a confidentiality breach and must be investigated immediately.",
        "{sender} sent an external mailing list message that included personnel file information. Launching a confidentiality breach review now.",
        "I received a document from a recruiter that appears to contain our internal headcount and comp data. Someone disclosed this externally. Possible insider leak.",
        "Warning: the strategy deck was shared in a public Slack channel by mistake. Contains confidential M&A information. Delete immediately and do not forward.",
    ],
    "mental_health_accommodation": [
        "I\'ve been dealing with anxiety and depression that is affecting my work. I\'m in therapy and want to discuss an accommodation request with HR.",
        "I\'m formally requesting an ADA accommodation for a mental health condition. My doctor has provided documentation. Requesting flexible hours and reduced meeting load.",
        "Following medical leave I want to discuss a return-to-work plan. My therapist recommends a phased return. Requesting FMLA documentation from HR.",
        "I\'m struggling mentally and wanted to be open with HR before my performance is impacted. I need support and want to know what options are available.",
        "Can HR reach out to me? I\'m not comfortable going to my manager directly. I need accommodation for my anxiety disorder. This is urgent — please respond soon.",
    ],
    "termination_offboarding": [
        "Please find attached the separation agreement for {sender}. Their last day is the 15th. Severance details in section 4. Return of company property required.",
        "Formal notice: {sender}\'s employment is terminated effective end of month. Exit interview scheduled. Offboarding checklist attached. IT access revocation scheduled.",
        "The transition-out plan for {sender} has been approved. Key handoff meetings scheduled for the final week. IT access revoked on the last day.",
        "Re: final paycheck and COBRA for {sender} — ensure payroll is processed by standard deadline. The separation agreement has been executed and signed.",
        "I\'m resigning. My last day is in two weeks. I\'d like to schedule an exit interview to share honest feedback about team dynamics and management.",
        "Layoffs announced today. Affected employees notified. Severance packages approved. HR will conduct individual exit interviews over the next two weeks.",
    ],
    "policy_procedure": [
        "Reminder: mandatory compliance training must be completed by end of quarter. All employees required by policy to finish both modules. Acknowledgment required.",
        "Please review the updated employee handbook section 7 on remote work. As per guidelines, all exceptions require manager approval and HR sign-off.",
        "Policy reminder on expense reporting: receipts required for all claims over $25 per company policy. Non-compliant claims will be rejected without exception.",
        "The new code of conduct has been circulated. Training completion is mandatory for all staff by March 31. Confirm receipt of this policy communication.",
        "HR is conducting its annual policy review. Updated procedures arrive next week. Read and acknowledge the new required-by-policy section on data handling.",
        "Quarterly ethics training is now available on the learning portal. Completion is mandatory and tracked. Ensure your team meets the training completion deadline.",
    ],
}

NOISE_TEMPLATES = [
    "Meeting rescheduled to Thursday at 2pm. Please update your calendars accordingly.",
    "The Q3 roadmap doc has been updated. Please review before Friday\'s planning session.",
    "Quick heads-up: the office will be closed on Monday for the public holiday.",
    "Can you send me the latest version of the budget spreadsheet? Thanks in advance.",
    "Good work on the client presentation yesterday. The team absolutely nailed it.",
    "Reminder: please submit your timesheets by EOD Friday without fail.",
    "The new coffee machine is now working on the third floor kitchen.",
    "I\'m OOO next week. Reach out to the team for anything urgent during that time.",
    "Team lunch is at noon on Wednesday. Let me know if you have dietary restrictions.",
    "Please welcome our new intern who starts on Monday — very excited to have them!",
]


@dataclass
class Message:
    doc_id: str
    channel_type: str
    sender: str
    recipient: str
    org_unit: str
    date: str
    scenario: str
    text: str
    sender_role: str
    recipient_role: str


def _role(name: str) -> str:
    if name in MANAGERS: return "manager"
    if any(h in name for h in ["HR", "Compliance", "Pat Lawson"]): return "hr_staff"
    return "employee"


def _random_date(start_days_ago: int = 365) -> datetime:
    return datetime(2024, 1, 1) + timedelta(days=random.randint(0, start_days_ago))


def _make_message(scenario: str, idx: int) -> Message:
    template  = random.choice(TEMPLATES[scenario])
    sender    = random.choice(EMPLOYEES + MANAGERS)
    recipient = random.choice(MANAGERS + HR_STAFF)
    while recipient == sender:
        recipient = random.choice(MANAGERS + HR_STAFF)

    text = template.format(sender=random.choice(MANAGERS), adj=random.choice(ADJECTIVES))

    channel = random.choice(CHANNEL_TYPES)
    if scenario in ("termination_offboarding", "policy_procedure"):
        channel = "email"
    elif scenario in ("burnout_attrition", "favoritism"):
        channel = random.choice(["chat_dm", "email"])

    return Message(
        doc_id=f"{scenario}_{idx:04d}",
        channel_type=channel, sender=sender, recipient=recipient,
        org_unit=random.choice(ORG_UNITS), date=_random_date().strftime("%Y-%m-%d"),
        scenario=scenario, text=textwrap.fill(text, width=200),
        sender_role=_role(sender), recipient_role=_role(recipient),
    )


def generate_dataset(
    n_per_scenario: int = 80,
    noise_fraction: float = 0.15,
    output_csv: Optional[Path] = None,
    output_json: Optional[Path] = None,
) -> List[Message]:
    messages: List[Message] = []
    counts: dict[str, int] = {}

    for scenario in TEMPLATES:
        counts[scenario] = n_per_scenario
        for i in range(n_per_scenario):
            messages.append(_make_message(scenario, i))

    n_noise = int(len(messages) * noise_fraction)
    for i in range(n_noise):
        sender = random.choice(EMPLOYEES)
        recipient = random.choice(MANAGERS)
        messages.append(Message(
            doc_id=f"noise_{i:04d}", channel_type=random.choice(CHANNEL_TYPES),
            sender=sender, recipient=recipient, org_unit=random.choice(ORG_UNITS),
            date=_random_date().strftime("%Y-%m-%d"), scenario="general",
            text=random.choice(NOISE_TEMPLATES),
            sender_role=_role(sender), recipient_role=_role(recipient),
        ))

    random.shuffle(messages)

    csv_path  = output_csv  or RAW_DIR / "hr_comms.csv"
    json_path = output_json or RAW_DIR / "hr_comms.json"

    fieldnames = list(asdict(messages[0]).keys())
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for msg in messages:
            writer.writerow(asdict(msg))

    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump([asdict(m) for m in messages], fh, indent=2, ensure_ascii=False)

    try:
        label = csv_path.relative_to(ROOT)
    except ValueError:
        label = csv_path
    print(f"  Generated {len(messages)} messages -> {label}")
    for sc, cnt in sorted(counts.items()):
        print(f"    {sc:<38} {cnt:>4}")
    print(f"    {'general (noise)':<38} {n_noise:>4}")
    return messages


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 80
    print(f"Generating synthetic HR communications ({n} per scenario)...")
    generate_dataset(n_per_scenario=n)
    print("Done.")
