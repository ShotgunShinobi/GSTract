"""GST state and union territory codes (first two digits of a GSTIN)."""

from __future__ import annotations

STATES: dict[str, str] = {
    "01": "Jammu and Kashmir",
    "02": "Himachal Pradesh",
    "03": "Punjab",
    "04": "Chandigarh",
    "05": "Uttarakhand",
    "06": "Haryana",
    "07": "Delhi",
    "08": "Rajasthan",
    "09": "Uttar Pradesh",
    "10": "Bihar",
    "11": "Sikkim",
    "12": "Arunachal Pradesh",
    "13": "Nagaland",
    "14": "Manipur",
    "15": "Mizoram",
    "16": "Tripura",
    "17": "Meghalaya",
    "18": "Assam",
    "19": "West Bengal",
    "20": "Jharkhand",
    "21": "Odisha",
    "22": "Chhattisgarh",
    "23": "Madhya Pradesh",
    "24": "Gujarat",
    "25": "Daman and Diu",  # legacy code; merged into 26 in 2020 but still seen on old GSTINs
    "26": "Dadra and Nagar Haveli and Daman and Diu",
    "27": "Maharashtra",
    "28": "Andhra Pradesh (old)",
    "29": "Karnataka",
    "30": "Goa",
    "31": "Lakshadweep",
    "32": "Kerala",
    "33": "Tamil Nadu",
    "34": "Puducherry",
    "35": "Andaman and Nicobar Islands",
    "36": "Telangana",
    "37": "Andhra Pradesh",
    "38": "Ladakh",
    "97": "Other Territory",
    "99": "Centre Jurisdiction",
}

# Union territories without a legislature charge UTGST instead of SGST; the schema
# records it in the SGST field, labelled "SGST/UTGST" on such invoices.
UTGST_CODES = {"04", "26", "31", "35", "38"}

# States the generator draws suppliers from, with the regional language used for
# bilingual labels. Others print English only.
REGIONAL_LANGUAGE: dict[str, str] = {
    "05": "hi", "06": "hi", "07": "hi", "08": "hi", "09": "hi", "10": "hi",
    "20": "hi", "22": "hi", "23": "hi", "02": "hi",
    "33": "ta", "34": "ta",
}

# Cities by state, used by the address generator.
CITIES: dict[str, list[tuple[str, str]]] = {
    "07": [("New Delhi", "110001"), ("Dwarka", "110075"), ("Okhla", "110020")],
    "06": [("Gurugram", "122001"), ("Faridabad", "121001"), ("Panipat", "132103")],
    "09": [("Lucknow", "226001"), ("Noida", "201301"), ("Kanpur", "208001")],
    "08": [("Jaipur", "302001"), ("Jodhpur", "342001"), ("Udaipur", "313001")],
    "23": [("Indore", "452001"), ("Bhopal", "462001")],
    "10": [("Patna", "800001"), ("Gaya", "823001")],
    "27": [("Mumbai", "400001"), ("Pune", "411001"), ("Nagpur", "440001"), ("Thane", "400601")],
    "24": [("Ahmedabad", "380001"), ("Surat", "395003"), ("Vadodara", "390001")],
    "29": [("Bengaluru", "560001"), ("Mysuru", "570001"), ("Hubballi", "580020")],
    "33": [("Chennai", "600001"), ("Coimbatore", "641001"), ("Madurai", "625001"), ("Tiruppur", "641601")],
    "34": [("Puducherry", "605001")],
    "32": [("Kochi", "682001"), ("Thiruvananthapuram", "695001")],
    "36": [("Hyderabad", "500001"), ("Warangal", "506002")],
    "19": [("Kolkata", "700001"), ("Howrah", "711101")],
    "37": [("Visakhapatnam", "530001"), ("Vijayawada", "520001")],
    "04": [("Chandigarh", "160017")],
    "05": [("Dehradun", "248001")],
    "22": [("Raipur", "492001")],
    "20": [("Ranchi", "834001"), ("Jamshedpur", "831001")],
    "03": [("Ludhiana", "141001"), ("Amritsar", "143001")],
    "30": [("Panaji", "403001")],
}


def is_valid_state_code(code: str | None) -> bool:
    return code is not None and str(code).zfill(2) in STATES


def state_name(code: str | None) -> str | None:
    if code is None:
        return None
    return STATES.get(str(code).zfill(2))


def code_for_name(name: str) -> str | None:
    """Find a state code from a printed name such as 'Tamil Nadu' or '33-Tamil Nadu'."""
    import re

    text = name.strip()
    m = re.match(r"^\s*(\d{1,2})\b", text)
    if m and is_valid_state_code(m.group(1).zfill(2)):
        return m.group(1).zfill(2)
    low = re.sub(r"[^a-z ]", " ", text.lower())
    low = " ".join(low.split())
    best = None
    for code, nm in STATES.items():
        key = " ".join(re.sub(r"[^a-z ]", " ", nm.lower()).split())
        if key and key in low and (best is None or len(key) > len(STATES[best])):
            best = code
    return best
