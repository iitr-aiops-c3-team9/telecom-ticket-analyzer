"""Generate synthetic outage logs (TASK-06) and labelled tickets (TASK-05).

Deterministic: same seed -> same files. Labels follow the rubric in docs/architecture.md.
    python scripts/generate_data.py            # writes data/*.csv
    python scripts/generate_data.py --upload   # also uploads to s3://$S3_BUCKET/raw/
"""
import argparse
import os
import random
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

SEED = 42
DATA = Path(__file__).resolve().parent.parent / "data"
START = datetime(2026, 11, 1)
DAYS = 30
TEST_EVERY = 6  # every 6th ticket group goes to the test set (~50 of ~300)

REGIONS = {  # code: (region, area name used in ticket text)
    "BLR-WF": ("Bengaluru", "Whitefield"), "BLR-KR": ("Bengaluru", "Koramangala"),
    "MUM-AN": ("Mumbai", "Andheri"), "MUM-PW": ("Mumbai", "Powai"),
    "DEL-DW": ("Delhi", "Dwarka"), "DEL-SK": ("Delhi", "Saket"),
    "PUN-HJ": ("Pune", "Hinjewadi"), "CHN-OM": ("Chennai", "OMR"),
    "HYD-GB": ("Hyderabad", "Gachibowli"), "KOL-SL": ("Kolkata", "Salt Lake"),
}
SITES = [f"{code}-{n:03d}" for code in REGIONS for n in (1, 2, 3)]

# alarm_type: (NOC severity, hours range, region-wide?, ticket priority it causes or None)
EVENT_TYPES = {
    "fiber_cut":          ("critical", (3, 8), True,  "P1"),
    "site_power_failure": ("critical", (1, 4), False, "P1"),
    "cell_down":          ("major",    (1, 3), False, "P2"),
    "backhaul_degraded":  ("major",    (2, 6), False, "P2"),
    "battery_low":        ("minor",    (1, 2), False, None),   # no customer impact
    "high_temperature":   ("minor",    (1, 2), False, None),
}
EVENT_COUNTS = {"fiber_cut": 4, "site_power_failure": 5, "cell_down": 5, "backhaul_degraded": 5,
                "battery_low": 4, "high_temperature": 4}
MESSAGES = {
    "fiber_cut": ["LOS on aggregation ring, fiber cut suspected near {area}", "Field team dispatched for splice at {area} ring",
                  "Traffic rerouted partially, splicing in progress"],
    "site_power_failure": ["Mains failure, DG did not start at {site}", "Battery backup exhausted at {site}, site down",
                           "Power team on the way to {site}"],
    "cell_down": ["All sectors down on {site}, eNodeB unreachable", "Remote reset attempted on {site}", "Awaiting RF engineer for {site}"],
    "backhaul_degraded": ["Packet loss 12% on microwave link for {site}", "Throughput degraded on {site} backhaul",
                          "Link flapping on {site}, rain fade suspected"],
    "battery_low": ["Battery bank below 30% at {site}, mains OK", "Battery health check scheduled for {site}"],
    "high_temperature": ["Shelter temperature 41C at {site}", "Cooling unit alarm at {site}, traffic normal"],
}
NOISE = [("config_backup", "info", "Nightly config backup completed"), ("cpu_spike", "warning", "CPU 85% for 3 min on baseband unit"),
         ("door_open", "warning", "Shelter door opened by scheduled maintenance"), ("license_check", "info", "Feature license check OK")]

# Ticket templates: (category, priority, customer_impact, service, [texts])
T = [
    ("network", "P3", "single_customer", "mobile_data", [
        "My mobile data is very slow at home in {area} since yesterday, calls are fine.",
        "4G keeps dropping to 2G in {area}, only on my phone. Friends have network.",
        "Internet not working on my number since morning. Restarted phone already. Location {area}.",
        "Video calls keep freezing on mobile data in {area}, speed test shows 0.5 Mbps."]),
    ("network", "P3", "single_customer", "voice", [
        "Calls drop after 1-2 minutes when I am at my office in {area}.",
        "People say my voice breaks on calls. Started 3 days ago, {area}.",
        "Cannot receive incoming calls, outgoing works. Number active, {area}."]),
    ("network", "P2", "enterprise", "enterprise_leased_line", [
        "Our leased line at the {area} branch is down since {hhmm}. 40 staff cannot work. No alarm from your side?",
        "Enterprise link to {area} office has 30% packet loss, our payment terminals are timing out."]),
    ("billing", "P3", "single_customer", "mobile_data", [
        "I was charged Rs {amount} twice for the same recharge. Please refund.",
        "Roaming charges of Rs {amount} on my bill but I never left {region}.",
        "My postpaid bill shows a plan I never subscribed to, extra Rs {amount}.",
        "Auto-debit took Rs {amount} even though I cancelled the add-on last month."]),
    ("billing", "P4", "single_customer", "mobile_data", [
        "Please send me a copy of my October invoice.",
        "What is the difference between the 599 and 799 plans?",
        "How do I change my billing email address?"]),
    ("device", "P3", "single_customer", "fiber_broadband", [
        "My fibre router restarts every 20 minutes since yesterday, the light turns red. {area}.",
        "Wi-Fi router LOS light is blinking red, no internet. Other neighbours are fine. {area}.",
        "Router gets very hot and Wi-Fi disconnects every hour."]),
    ("device", "P3", "single_customer", "mobile_data", [
        "Phone shows 'No SIM card' after the software update.",
        "New SIM not detected in my phone, old SIM works in the same phone."]),
    ("device", "P4", "single_customer", "fiber_broadband", [
        "How do I change my Wi-Fi password on the router you installed?",
        "Can I use my own router instead of the one provided?"]),
    ("provisioning", "P3", "single_customer", "mobile_data", [
        "Port-in request from my old operator is stuck for 5 days.",
        "New connection bought on {date} is still not active.",
        "SIM swap done at the store but the new SIM shows no service after 24 hours.",
        "Plan upgrade to 799 was paid but benefits are not added yet."]),
    ("provisioning", "P4", "single_customer", "mobile_data", [
        "I want to add international roaming before my trip next month.",
        "How long does a port-out take?"]),
    ("other", "P4", "single_customer", "mobile_data", [
        "The store staff in {area} were very helpful, thank you.",
        "Please stop sending me promotional SMS.",
        "Suggestion: your app should show data usage per day."]),
]
OUTAGE_TEXTS = [  # tickets raised during a real outage at their site
    ("multiple_customers", "mobile_data", "No mobile data for anyone in our {area} office since {hhmm}, calls failing too."),
    ("multiple_customers", "voice", "Entire {area} area has no signal since {hhmm}. My whole family's phones show no service."),
    ("single_customer", "mobile_data", "No network at all in {area} since {hhmm}. Is there an outage?"),
    ("enterprise", "enterprise_leased_line", "Our {area} branch link is down since {hhmm}, all ATMs offline. Urgent."),
    ("multiple_customers", "fiber_broadband", "Fibre internet down for the whole apartment block in {area}."),
]
DEGRADED_TEXTS = [
    ("multiple_customers", "mobile_data", "Data is extremely slow for everyone in {area} since {hhmm}, pages don't load."),
    ("single_customer", "voice", "Calls keep dropping in {area} since {hhmm}, my colleagues have the same issue."),
    ("multiple_customers", "mobile_data", "Network keeps going on and off in {area} this afternoon."),
]
EDGE = [  # (edge_case, category, priority, text)
    ("vague", "other", "P3", "It's not working again, please fix asap."),
    ("vague", "other", "P3", "Same problem as last time. Nobody called me back."),
    ("vague", "other", "P3", "Very bad service!!!"),
    ("vague", "other", "P3", "help"),
    ("empty", "other", "P4", ""),
    ("non_english", "network", "P3", "मेरा इंटरनेट कल से काम नहीं कर रहा है, कृपया जल्दी ठीक करें।"),
    ("non_english", "billing", "P3", "Bill mein Rs {amount} extra charge laga hai, refund chahiye."),
    ("non_english", "network", "P3", "Ghar pe signal bilkul nahi aa raha, {area} mein."),
    ("non_english", "device", "P3", "Router ka light laal ho gaya hai aur net nahi chal raha."),
    ("mixed", "network", "P3", "No signal at home in {area} for 2 days AND I was still charged full rental. Fix the network first."),
    ("mixed", "billing", "P3", "Refund the Rs {amount} double charge. Also the app is slow sometimes."),
]


def rand_time(rng, start=START, days=DAYS):
    return start + timedelta(minutes=rng.randrange(days * 24 * 60))


def make_events(rng):
    events, logs = [], []
    n = 0
    for etype, count in EVENT_COUNTS.items():
        sev, (lo, hi), wide, priority = EVENT_TYPES[etype]
        for _ in range(count):
            n += 1
            eid = f"EVT-{n:03d}"
            site = rng.choice(SITES)
            sites = [s for s in SITES if s[:6] == site[:6]] if wide else [site]
            start = rand_time(rng, days=DAYS - 1)
            end = start + timedelta(minutes=rng.randint(lo * 60, hi * 60))
            area = REGIONS[site[:6]][1]
            events.append(dict(event_id=eid, alarm_type=etype, sites=sites, start=start, end=end, priority=priority, area=area))
            for s in sites:
                t = start + timedelta(minutes=rng.randint(0, 3))
                logs.append((t, eid, s, etype, sev, MESSAGES[etype][0].format(area=area, site=s)))
                for msg in MESSAGES[etype][1:]:
                    t += timedelta(minutes=rng.randint(10, 45))
                    if t < end:
                        logs.append((t, eid, s, etype, sev, msg.format(area=area, site=s)))
                logs.append((end, eid, s, etype, "cleared", f"{etype} cleared at {s}"))
    for _ in range(150):
        a, sev, msg = rng.choice(NOISE)
        logs.append((rand_time(rng), "", rng.choice(SITES), a, sev, msg))
    df = pd.DataFrame(logs, columns=["timestamp", "event_id", "site_id", "alarm_type", "severity", "message"])
    return events, df.sort_values("timestamp").reset_index(drop=True)


def active_events(events, site, t):
    return [e for e in events if site in e["sites"] and e["start"] <= t <= e["end"]]


def fill(text, rng, area, region, t, since):
    return text.format(area=area, region=region, amount=rng.choice([199, 349, 599, 1249, 2360]),
                       hhmm=since.strftime("%H:%M"), date=(t - timedelta(days=4)).strftime("%d %b"))


def make_tickets(rng, events):
    rows = []

    def add(t, site, impact, service, text, cat, pri, related="", edge="none", since=None):
        code = site[:6]
        since = since or t - timedelta(minutes=rng.randint(20, 90))  # "down since HH:MM" in the text
        rows.append(dict(created_at=t, site_id=site, region=REGIONS[code][0], service=service, customer_impact=impact,
                         text=fill(text, rng, REGIONS[code][1], REGIONS[code][0], t, since), category=cat, priority=pri,
                         related_event_id=related, edge_case=edge, duplicate_of=""))

    def quiet_slot():  # a site/time with no customer-impacting outage, so the label depends on the text only
        while True:
            site, t = rng.choice(SITES), rand_time(rng)
            if not [e for e in active_events(events, site, t) if e["priority"]]:
                return site, t

    # 1. Tickets raised during real outages -> priority comes from the outage
    for e in events:
        if e["priority"] == "P1":
            pool, n = OUTAGE_TEXTS, rng.randint(6, 9)
        elif e["priority"] == "P2":
            pool, n = DEGRADED_TEXTS, rng.randint(3, 5)
        else:  # minor alarm: tickets nearby are still judged on their own text (decoys)
            site = rng.choice(e["sites"])
            t = e["start"] + (e["end"] - e["start"]) / 2
            add(t, site, "single_customer", "mobile_data", T[0][4][0], "network", "P3", e["event_id"], "minor_alarm_nearby")
            continue
        for _ in range(n):
            impact, service, text = rng.choice(pool)
            t = e["start"] + timedelta(minutes=rng.randint(10, max(11, int((e["end"] - e["start"]).total_seconds() // 60) - 5)))
            add(t, rng.choice(e["sites"]), impact, service, text, "network", e["priority"], e["event_id"], since=e["start"])
        # one complaint shortly after the outage cleared: no longer active, so judged on its own
        t = e["end"] + timedelta(minutes=rng.randint(60, 180))
        add(t, rng.choice(e["sites"]), "single_customer", "mobile_data", "Still no internet in {area} even after the outage.",
            "network", "P3", "", "after_outage")

    # 2. Everyday tickets with no outage
    weights = {"network": 3, "billing": 3, "device": 2, "provisioning": 2, "other": 1}
    for _ in range(170):
        cat, pri, impact, service, texts = rng.choice([x for x in T for _ in range(weights[x[0]])])
        site, t = quiet_slot()
        add(t, site, impact, service, rng.choice(texts), cat, pri)

    # 3. Edge cases
    for edge, cat, pri, text in EDGE * 2:
        site, t = quiet_slot()
        add(t, site, "unknown", "mobile_data", text, cat, pri, edge=edge)

    df = pd.DataFrame(rows).sort_values("created_at").reset_index(drop=True)
    df.insert(0, "ticket_id", [f"TKT-{i:05d}" for i in range(1, len(df) + 1)])

    # 4. Duplicates: same customer re-submits within the hour; keep the original's labels
    dups = []
    ends = {e["event_id"]: e["end"] for e in events}
    for _, r in df[df.edge_case == "none"].sample(12, random_state=SEED).iterrows():
        d = r.to_dict()
        room = 50  # an outage ticket's duplicate must still fall inside the outage, or its label would be wrong
        if r.related_event_id:
            room = min(room, int((ends[r.related_event_id] - r.created_at).total_seconds() // 60) - 1)
        d.update(created_at=r.created_at + timedelta(minutes=rng.randint(min(5, room), room)), edge_case="duplicate",
                 duplicate_of=r.ticket_id)
        dups.append(d)
    for i, d in enumerate(dups, start=len(df) + 1):
        d["ticket_id"] = f"TKT-{i:05d}"
    return pd.concat([df, pd.DataFrame(dups)]).sort_values("created_at").reset_index(drop=True)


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--upload", action="store_true", help="upload the CSVs to s3://$S3_BUCKET/raw/")
    args = ap.parse_args()

    rng = random.Random(SEED)
    events, logs = make_events(rng)
    tickets = make_tickets(rng, events)
    train, test = split(tickets)

    DATA.mkdir(exist_ok=True)
    out = {"outage_logs.csv": logs, "tickets.csv": train, "tickets_test.csv": test}
    for name, df in out.items():
        df.to_csv(DATA / name, index=False, date_format="%Y-%m-%dT%H:%M:%S")
    print(f"outage_logs.csv: {len(logs)} rows, {logs.event_id.replace('', None).nunique()} events")
    print(f"tickets.csv: {len(train)} | tickets_test.csv: {len(test)}")
    print(tickets.groupby(["category", "priority"]).size().unstack(fill_value=0).to_string())

    if args.upload:
        import boto3
        from dotenv import load_dotenv
        load_dotenv(override=True)  # .env must win over a shell AWS_PROFILE that points at another account
        s3 = boto3.client("s3", region_name=os.getenv("AWS_REGION"))
        for name in out:
            s3.upload_file(str(DATA / name), os.environ["S3_BUCKET"], f"raw/{name}")
            print(f"uploaded s3://{os.environ['S3_BUCKET']}/raw/{name}")


if __name__ == "__main__":
    main()
