"""Generate synthetic outage logs (TASK-06) and labelled tickets (TASK-05).

Deterministic: same seed -> same files. Labels follow the rubric in docs/architecture.md.
    python -m scripts.generate_data            # writes data/*.csv
    python -m scripts.generate_data --upload   # also uploads to s3://$S3_BUCKET/raw/
"""
import argparse
import os
import random
from dataclasses import dataclass
from datetime import datetime, timedelta

import boto3
import pandas as pd
from dotenv import load_dotenv

from agents.dataset import DATA_DIR, TICKET_FILES
from agents.schemas import Category, Severity

SEED = 42
START = datetime(2026, 11, 1)
DAYS = 30
TEST_EVERY = 6  # every 6th ticket group goes to the test set (~50 of ~300)
LOG_FILE = "outage_logs.csv"

NETWORK, BILLING, DEVICE = Category.NETWORK, Category.BILLING, Category.DEVICE
PROVISIONING, OTHER = Category.PROVISIONING, Category.OTHER
P1, P2, P3, P4 = Severity.P1, Severity.P2, Severity.P3, Severity.P4
SINGLE, MULTIPLE, ENTERPRISE, UNKNOWN = "single_customer", "multiple_customers", "enterprise", "unknown"
MOBILE, VOICE, FIBER, LEASED_LINE = "mobile_data", "voice", "fiber_broadband", "enterprise_leased_line"

REGIONS = {  # code: (region, area name used in ticket text)
    "BLR-WF": ("Bengaluru", "Whitefield"), "BLR-KR": ("Bengaluru", "Koramangala"),
    "MUM-AN": ("Mumbai", "Andheri"), "MUM-PW": ("Mumbai", "Powai"),
    "DEL-DW": ("Delhi", "Dwarka"), "DEL-SK": ("Delhi", "Saket"),
    "PUN-HJ": ("Pune", "Hinjewadi"), "CHN-OM": ("Chennai", "OMR"),
    "HYD-GB": ("Hyderabad", "Gachibowli"), "KOL-SL": ("Kolkata", "Salt Lake"),
}
SITES = [f"{code}-{n:03d}" for code in REGIONS for n in (1, 2, 3)]


@dataclass(frozen=True)
class AlarmType:
    noc_severity: str
    hours: tuple[int, int]      # how long an event lasts
    region_wide: bool           # hits every site in the region
    priority: Severity | None   # ticket priority it causes; None = no customer impact
    count: int                  # events to generate
    messages: tuple[str, ...]   # first message, then follow-ups


ALARM_TYPES = {  # order matters: it fixes the random draws, so the output stays the same
    "fiber_cut": AlarmType("critical", (3, 8), True, P1, 4, (
        "LOS on aggregation ring, fiber cut suspected near {area}", "Field team dispatched for splice at {area} ring",
        "Traffic rerouted partially, splicing in progress")),
    "site_power_failure": AlarmType("critical", (1, 4), False, P1, 5, (
        "Mains failure, DG did not start at {site}", "Battery backup exhausted at {site}, site down",
        "Power team on the way to {site}")),
    "cell_down": AlarmType("major", (1, 3), False, P2, 5, (
        "All sectors down on {site}, eNodeB unreachable", "Remote reset attempted on {site}",
        "Awaiting RF engineer for {site}")),
    "backhaul_degraded": AlarmType("major", (2, 6), False, P2, 5, (
        "Packet loss 12% on microwave link for {site}", "Throughput degraded on {site} backhaul",
        "Link flapping on {site}, rain fade suspected")),
    "battery_low": AlarmType("minor", (1, 2), False, None, 4, (
        "Battery bank below 30% at {site}, mains OK", "Battery health check scheduled for {site}")),
    "high_temperature": AlarmType("minor", (1, 2), False, None, 4, (
        "Shelter temperature 41C at {site}", "Cooling unit alarm at {site}, traffic normal")),
}
NOISE = [
    ("config_backup", "info", "Nightly config backup completed"),
    ("cpu_spike", "warning", "CPU 85% for 3 min on baseband unit"),
    ("door_open", "warning", "Shelter door opened by scheduled maintenance"),
    ("license_check", "info", "Feature license check OK"),
]
NOISE_ROWS = 150
LOG_COLUMNS = ["timestamp", "event_id", "site_id", "alarm_type", "severity", "message"]

# Ticket templates: (category, priority, customer_impact, service, [texts])
T = [
    (NETWORK, P3, SINGLE, MOBILE, [
        "My mobile data is very slow at home in {area} since yesterday, calls are fine.",
        "4G keeps dropping to 2G in {area}, only on my phone. Friends have network.",
        "Internet not working on my number since morning. Restarted phone already. Location {area}.",
        "Video calls keep freezing on mobile data in {area}, speed test shows 0.5 Mbps."]),
    (NETWORK, P3, SINGLE, VOICE, [
        "Calls drop after 1-2 minutes when I am at my office in {area}.",
        "People say my voice breaks on calls. Started 3 days ago, {area}.",
        "Cannot receive incoming calls, outgoing works. Number active, {area}."]),
    (NETWORK, P2, ENTERPRISE, LEASED_LINE, [
        "Our leased line at the {area} branch is down since {hhmm}. 40 staff cannot work. No alarm from your side?",
        "Enterprise link to {area} office has 30% packet loss, our payment terminals are timing out."]),
    (BILLING, P3, SINGLE, MOBILE, [
        "I was charged Rs {amount} twice for the same recharge. Please refund.",
        "Roaming charges of Rs {amount} on my bill but I never left {region}.",
        "My postpaid bill shows a plan I never subscribed to, extra Rs {amount}.",
        "Auto-debit took Rs {amount} even though I cancelled the add-on last month."]),
    (BILLING, P4, SINGLE, MOBILE, [
        "Please send me a copy of my October invoice.",
        "What is the difference between the 599 and 799 plans?",
        "How do I change my billing email address?"]),
    (DEVICE, P3, SINGLE, FIBER, [
        "My fibre router restarts every 20 minutes since yesterday, the light turns red. {area}.",
        "Wi-Fi router LOS light is blinking red, no internet. Other neighbours are fine. {area}.",
        "Router gets very hot and Wi-Fi disconnects every hour."]),
    (DEVICE, P3, SINGLE, MOBILE, [
        "Phone shows 'No SIM card' after the software update.",
        "New SIM not detected in my phone, old SIM works in the same phone."]),
    (DEVICE, P4, SINGLE, FIBER, [
        "How do I change my Wi-Fi password on the router you installed?",
        "Can I use my own router instead of the one provided?"]),
    (PROVISIONING, P3, SINGLE, MOBILE, [
        "Port-in request from my old operator is stuck for 5 days.",
        "New connection bought on {date} is still not active.",
        "SIM swap done at the store but the new SIM shows no service after 24 hours.",
        "Plan upgrade to 799 was paid but benefits are not added yet."]),
    (PROVISIONING, P4, SINGLE, MOBILE, [
        "I want to add international roaming before my trip next month.",
        "How long does a port-out take?"]),
    (OTHER, P4, SINGLE, MOBILE, [
        "The store staff in {area} were very helpful, thank you.",
        "Please stop sending me promotional SMS.",
        "Suggestion: your app should show data usage per day."]),
]
TEMPLATE_WEIGHTS = {NETWORK: 3, BILLING: 3, DEVICE: 2, PROVISIONING: 2, OTHER: 1}
EVERYDAY_TICKETS = 170
OUTAGE_TEXTS = [  # tickets raised during a real outage at their site
    (MULTIPLE, MOBILE, "No mobile data for anyone in our {area} office since {hhmm}, calls failing too."),
    (MULTIPLE, VOICE, "Entire {area} area has no signal since {hhmm}. My whole family's phones show no service."),
    (SINGLE, MOBILE, "No network at all in {area} since {hhmm}. Is there an outage?"),
    (ENTERPRISE, LEASED_LINE, "Our {area} branch link is down since {hhmm}, all ATMs offline. Urgent."),
    (MULTIPLE, FIBER, "Fibre internet down for the whole apartment block in {area}."),
]
DEGRADED_TEXTS = [
    (MULTIPLE, MOBILE, "Data is extremely slow for everyone in {area} since {hhmm}, pages don't load."),
    (SINGLE, VOICE, "Calls keep dropping in {area} since {hhmm}, my colleagues have the same issue."),
    (MULTIPLE, MOBILE, "Network keeps going on and off in {area} this afternoon."),
]
OUTAGE_TICKETS = {P1: (OUTAGE_TEXTS, (6, 9)), P2: (DEGRADED_TEXTS, (3, 5))}  # priority: (texts, how many)
AFTER_OUTAGE_TEXT = "Still no internet in {area} even after the outage."
EDGE = (  # (edge_case, category, priority, text)
    [("vague", OTHER, P3, text) for text in (
        "It's not working again, please fix asap.", "Same problem as last time. Nobody called me back.",
        "Very bad service!!!", "help")]
    + [("empty", OTHER, P4, "")]
    + [("non_english", cat, P3, text) for cat, text in (
        (NETWORK, "मेरा इंटरनेट कल से काम नहीं कर रहा है, कृपया जल्दी ठीक करें।"),
        (BILLING, "Bill mein Rs {amount} extra charge laga hai, refund chahiye."),
        (NETWORK, "Ghar pe signal bilkul nahi aa raha, {area} mein."),
        (DEVICE, "Router ka light laal ho gaya hai aur net nahi chal raha."))]
    + [("mixed", NETWORK, P3, "No signal at home in {area} for 2 days AND I was still charged full rental. "
                              "Fix the network first."),
       ("mixed", BILLING, P3, "Refund the Rs {amount} double charge. Also the app is slow sometimes.")]
)
DUPLICATES = 12
AMOUNTS = [199, 349, 599, 1249, 2360]


@dataclass(frozen=True)
class Event:
    event_id: str
    alarm_type: str
    sites: list[str]
    start: datetime
    end: datetime
    priority: Severity | None
    area: str

    def active(self, site: str, t: datetime) -> bool:
        return site in self.sites and self.start <= t <= self.end

    def minutes(self) -> int:
        return int((self.end - self.start).total_seconds() // 60)


def rand_time(rng, start=START, days=DAYS):
    return start + timedelta(minutes=rng.randrange(days * 24 * 60))


# ---- Outage logs ----
def new_event(rng, event_id: str, alarm_type: str, spec: AlarmType) -> Event:
    site = rng.choice(SITES)
    sites = [s for s in SITES if s[:6] == site[:6]] if spec.region_wide else [site]
    start = rand_time(rng, days=DAYS - 1)
    lo, hi = spec.hours
    end = start + timedelta(minutes=rng.randint(lo * 60, hi * 60))
    return Event(event_id, alarm_type, sites, start, end, spec.priority, REGIONS[site[:6]][1])


def site_logs(rng, event: Event, spec: AlarmType, site: str) -> list[tuple]:
    """Log rows for one event at one site: first alarm, follow-ups while it lasts, then cleared."""
    def row(t, severity, message):
        return t, event.event_id, site, event.alarm_type, severity, message

    first, *updates = spec.messages
    t = event.start + timedelta(minutes=rng.randint(0, 3))
    rows = [row(t, spec.noc_severity, first.format(area=event.area, site=site))]
    for msg in updates:
        t += timedelta(minutes=rng.randint(10, 45))
        if t < event.end:
            rows.append(row(t, spec.noc_severity, msg.format(area=event.area, site=site)))
    rows.append(row(event.end, "cleared", f"{event.alarm_type} cleared at {site}"))
    return rows


def noise_row(rng) -> tuple:
    alarm_type, severity, message = rng.choice(NOISE)
    return rand_time(rng), "", rng.choice(SITES), alarm_type, severity, message


def make_events(rng) -> tuple[list[Event], pd.DataFrame]:
    events, logs = [], []
    for alarm_type, spec in ALARM_TYPES.items():
        for _ in range(spec.count):
            event = new_event(rng, f"EVT-{len(events) + 1:03d}", alarm_type, spec)
            events.append(event)
            for site in event.sites:
                logs += site_logs(rng, event, spec, site)
    logs += [noise_row(rng) for _ in range(NOISE_ROWS)]
    df = pd.DataFrame(logs, columns=LOG_COLUMNS)
    return events, df.sort_values("timestamp").reset_index(drop=True)


# ---- Tickets ----
class TicketBuilder:
    """Collects labelled ticket rows. All randomness comes from one rng, in a fixed order, so output is repeatable."""

    def __init__(self, rng, events: list[Event]):
        self.rng, self.events, self.rows = rng, events, []

    def add(self, t, site, impact, service, text, cat, pri, related="", edge="none", since=None):
        code = site[:6]
        region, area = REGIONS[code]
        since = since or t - timedelta(minutes=self.rng.randint(20, 90))  # "down since HH:MM" in the text
        text = text.format(area=area, region=region, amount=self.rng.choice(AMOUNTS),
                           hhmm=since.strftime("%H:%M"), date=(t - timedelta(days=4)).strftime("%d %b"))
        self.rows.append({"created_at": t, "site_id": site, "region": region, "service": service,
                          "customer_impact": impact, "text": text, "category": cat, "priority": pri,
                          "related_event_id": related, "edge_case": edge, "duplicate_of": ""})

    def quiet_slot(self):
        """A site/time with no customer-impacting outage, so the label depends on the text only."""
        while True:
            site, t = self.rng.choice(SITES), rand_time(self.rng)
            if not any(e.priority for e in self.events if e.active(site, t)):
                return site, t

    def outage_tickets(self, e: Event):
        """Tickets raised during an outage take its priority; one more comes in after it clears."""
        if e.priority not in OUTAGE_TICKETS:  # minor alarm: tickets nearby are still judged on their own text
            site = self.rng.choice(e.sites)
            t = e.start + (e.end - e.start) / 2
            impact, service, text = SINGLE, MOBILE, T[0][4][0]
            self.add(t, site, impact, service, text, NETWORK, P3, e.event_id, "minor_alarm_nearby")
            return
        pool, (lo, hi) = OUTAGE_TICKETS[e.priority]
        for _ in range(self.rng.randint(lo, hi)):
            impact, service, text = self.rng.choice(pool)
            t = e.start + timedelta(minutes=self.rng.randint(10, max(11, e.minutes() - 5)))
            self.add(t, self.rng.choice(e.sites), impact, service, text, NETWORK, e.priority, e.event_id,
                     since=e.start)
        # no longer active, so judged on its own
        t = e.end + timedelta(minutes=self.rng.randint(60, 180))
        self.add(t, self.rng.choice(e.sites), SINGLE, MOBILE, AFTER_OUTAGE_TEXT, NETWORK, P3, "", "after_outage")

    def everyday_tickets(self):
        weighted = [x for x in T for _ in range(TEMPLATE_WEIGHTS[x[0]])]
        for _ in range(EVERYDAY_TICKETS):
            cat, pri, impact, service, texts = self.rng.choice(weighted)
            site, t = self.quiet_slot()
            self.add(t, site, impact, service, self.rng.choice(texts), cat, pri)

    def edge_case_tickets(self):
        for edge, cat, pri, text in EDGE * 2:
            site, t = self.quiet_slot()
            self.add(t, site, UNKNOWN, MOBILE, text, cat, pri, edge=edge)

    def duplicates(self, df: pd.DataFrame) -> pd.DataFrame:
        """Same customer re-submits within the hour; the copy keeps the original's labels."""
        ends = {e.event_id: e.end for e in self.events}
        dups = []
        for i, (_, r) in enumerate(df[df.edge_case == "none"].sample(DUPLICATES, random_state=SEED).iterrows(),
                                   start=len(df) + 1):
            room = 50  # an outage ticket's duplicate must still fall inside the outage, or its label would be wrong
            if r.related_event_id:
                room = min(room, int((ends[r.related_event_id] - r.created_at).total_seconds() // 60) - 1)
            delay = timedelta(minutes=self.rng.randint(min(5, room), room))
            dups.append(r.to_dict() | {"ticket_id": f"TKT-{i:05d}", "created_at": r.created_at + delay,
                                       "edge_case": "duplicate", "duplicate_of": r.ticket_id})
        return pd.DataFrame(dups)


def make_tickets(rng, events: list[Event]) -> pd.DataFrame:
    b = TicketBuilder(rng, events)
    for e in events:
        b.outage_tickets(e)
    b.everyday_tickets()
    b.edge_case_tickets()
    df = pd.DataFrame(b.rows).sort_values("created_at").reset_index(drop=True)
    df.insert(0, "ticket_id", [f"TKT-{i:05d}" for i in range(1, len(df) + 1)])
    return pd.concat([df, b.duplicates(df)]).sort_values("created_at").reset_index(drop=True)


def split(df):
    # Keep each duplicate with its original so the test set has no near-copies of training rows,
    # and take every Nth group per (priority, edge_case) so every label and edge case is tested.
    group = df.duplicate_of.where(df.duplicate_of != "", df.ticket_id)
    originals = df[df.edge_case != "duplicate"].sample(frac=1, random_state=SEED)
    test_groups = set()
    for _, g in originals.groupby(["priority", "edge_case"]):
        test_groups.update(g.ticket_id.iloc[::TEST_EVERY])
    is_test = group.isin(test_groups)
    return df[~is_test], df[is_test]


def upload(names):
    load_dotenv(override=True)  # .env must win over a shell AWS_PROFILE that points at another account
    bucket = os.environ["S3_BUCKET"]
    s3 = boto3.client("s3", region_name=os.getenv("AWS_REGION"))
    for name in names:
        s3.upload_file(str(DATA_DIR / name), bucket, f"raw/{name}")
        print(f"uploaded s3://{bucket}/raw/{name}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--upload", action="store_true", help="upload the CSVs to s3://$S3_BUCKET/raw/")
    args = ap.parse_args()

    rng = random.Random(SEED)
    events, logs = make_events(rng)
    tickets = make_tickets(rng, events)
    train, test = split(tickets)

    DATA_DIR.mkdir(exist_ok=True)
    out = {LOG_FILE: logs, TICKET_FILES["train"]: train, TICKET_FILES["test"]: test}
    for name, df in out.items():
        df.to_csv(DATA_DIR / name, index=False, date_format="%Y-%m-%dT%H:%M:%S")
    print(f"{LOG_FILE}: {len(logs)} rows, {logs.event_id.replace('', None).nunique()} events")
    print(f"{TICKET_FILES['train']}: {len(train)} | {TICKET_FILES['test']}: {len(test)}")
    print(tickets.groupby(["category", "priority"]).size().unstack(fill_value=0).to_string())
    if args.upload:
        upload(out)


if __name__ == "__main__":
    main()
