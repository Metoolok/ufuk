GROUPS = {
    "Cargo": "yük",
    "Tanker": "yük",
    "Passenger": "yolcu",
    "HSC": "yolcu",
    "Fishing": "balıkçı",
}

# İşi gereği başka gemilere yanaşan, sık durup dönen gemiler.
SERVICE = {"Tug", "Towing", "Towing long/wide", "Pilot", "SAR", "Port tender", "Dredging"}
SERVICE |= {"Law enforcement", "Military", "Anti-pollution", "Diving", "Medical"}

# 10 Şubat 2025 verisinde evaluate_groups.py ile ölçüldü.
Q_BY_GROUP = {"yük": 0.004, "balıkçı": 0.007, "yolcu": 0.02, "diğer": 0.02}


def group_of(ship_type):
    """Listede olmayan ya da bilinmeyen türler "diğer" sayılır."""
    return GROUPS.get(ship_type, "diğer")


def q_of(ship_type):
    return Q_BY_GROUP[group_of(ship_type)]
