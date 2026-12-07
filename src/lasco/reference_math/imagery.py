from datetime import datetime,timezone
import re

def observation_time(header):
    date = str(header.get("DATE-OBS", header.get("DATE_OBS", ""))).strip()
    if re.match(r"^\d{4}/\d{2}/\d{2}(?:T|$)", date):
        # Historical LASCO uses an unambiguous year-first slash date. Normalize
        # only for parsing; the source header and its original text stay intact.
        date = date[:10].replace("/", "-")+date[10:]
    if "T" not in date and len(date) <= 10:
        clock = header.get("TIME-OBS", header.get("TIME_OBS"))
        if clock is None or not str(clock).strip():
            raise ValueError("Date-only observation requires an explicit observing time")
        date += "T" + str(clock).strip()
    try:
        instant = datetime.fromisoformat(date.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError("Missing or unsupported DATE-OBS: " + date) from exc
    return instant.replace(tzinfo=timezone.utc) if instant.tzinfo is None else instant.astimezone(timezone.utc)
