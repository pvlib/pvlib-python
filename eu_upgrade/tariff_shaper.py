"""Time-of-use tariff shaping for PV self-consumption estimates."""


def split_slots(interval_minutes, day_minutes=1440):
    if interval_minutes <= 0 or day_minutes <= 0:
        raise ValueError("interval and day must be positive")
    slots = []
    t = 0
    while t < day_minutes:
        end = min(t + interval_minutes, day_minutes)
        slots.append((t, end))
        t = end
    return slots


def slot_price(minute_of_day, peak_start=480, peak_end=1200,
               peak_price=0.28, off_peak_price=0.11):
    minute_of_day = minute_of_day % 1440
    if peak_start <= minute_of_day < peak_end:
        return peak_price
    return off_peak_price


def estimate_bill(profile, peak_start=480, peak_end=1200,
                  peak_price=0.28, off_peak_price=0.11):
    total = sum(
        kwh * slot_price(m, peak_start, peak_end, peak_price, off_peak_price)
        for m, kwh in profile
    )
    return round(total, 6)


def self_consumed(production, load):
    return round(sum(min(p, l) for p, l in zip(production, load)), 6)
