"""Dev set for comparing retrieval setups.

Each question has a list of acceptable (file-substring, page) pairs. A retrieved
chunk is a hit if its source file name contains the substring and its page matches.
Off-topic questions have no expected pages (the system should find nothing good).
"""

# File substrings: "UNIT 1" = info security unit 1, "UNIT 2" = system security,
# "MAD-Unit-1" / "MAD-Unit-2" = mobile app dev units.
DEV_QUESTIONS = [
    ("What is the difference between DAC, MAC and RBAC?",
     [("UNIT 1", 15), ("UNIT 1", 16), ("UNIT 2", 24), ("UNIT 2", 25), ("UNIT 2", 26)]),
    ("What are the states of the Android activity lifecycle?",
     [("MAD-Unit-2", 4), ("MAD-Unit-2", 5)]),
    ("How does a stateful inspection firewall work?",
     [("UNIT 2", 11), ("UNIT 1", 37)]),
    ("What is the difference between explicit and implicit intents?",
     [("MAD-Unit-2", 10)]),
    ("What is a DMZ?",
     [("UNIT 2", 12), ("UNIT 1", 40)]),
    ("What is the difference between symmetric and asymmetric encryption?",
     [("UNIT 2", 36)]),
    ("What is a honeypot?",
     [("UNIT 2", 19), ("UNIT 2", 20), ("UNIT 1", 28)]),
    ("How does the TLS handshake work?",
     [("UNIT 2", 14), ("UNIT 2", 15)]),
    ("What is a content URI in Android?",
     [("MAD-Unit-2", 30)]),
    ("What are the lifecycle methods of an Android service?",
     [("MAD-Unit-2", 21), ("MAD-Unit-2", 22)]),
    ("What is SQL injection and how is it prevented?",
     [("UNIT 2", 31), ("UNIT 2", 36), ("UNIT 2", 37)]),
    ("What is the difference between a toast and a notification?",
     [("MAD-Unit-2", 14), ("MAD-Unit-2", 16)]),
    ("What are the types of firewalls?",
     [("UNIT 2", 11), ("UNIT 1", 37), ("UNIT 1", 38)]),
]

# Not in the documents: no expected pages.
OFF_TOPIC_QUESTIONS = [
    "Who won the football world cup in 2018?",
    "How do I bake sourdough bread?",
]
