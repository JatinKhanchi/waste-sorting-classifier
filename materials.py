"""What to do with each material. Advice is general: city rules can differ."""

# The four household streams in India's Solid Waste Management Rules, 2026.
STREAMS = [
    ("Wet waste", "Fruit peels, leftovers, tea leaves, flowers", "Compost it at home if you can."),
    ("Dry waste", "Paper, plastic, metal, glass, cardboard, wrappers", "Keep it clean and dry. This is what WasteWise sorts."),
    ("Sanitary waste", "Pads, nappies, used bandages", "Wrap it securely and keep it separate."),
    ("Special care waste", "Batteries, bulbs, paint tins, old medicines", "Hand it to a collection point. Never mix it in."),
]

MATERIALS = {
    "cardboard": {
        "examples": "Delivery boxes, cartons, shoe boxes",
        "bin": "Dry waste", "recyclable": True,
        "tips": ["Flatten the box so it takes less space.",
                 "Pull off plastic tape and packing.",
                 "Tear away greasy or wet parts. They can't be recycled."],
    },
    "glass": {
        "examples": "Bottles, jars, drinking glasses",
        "bin": "Dry waste", "recyclable": True,
        "tips": ["Empty and rinse it.",
                 "Take off the cap and sort it separately.",
                 "If it's broken, wrap it in thick paper and label it so nobody gets cut."],
    },
    "metal": {
        "examples": "Drink cans, food tins, clean foil",
        "bin": "Dry waste", "recyclable": True,
        "tips": ["Empty and rinse cans and tins.",
                 "Push sharp lids inside the tin.",
                 "Keep batteries and spray cans out. They are special care waste."],
    },
    "paper": {
        "examples": "Newspapers, flyers, envelopes, notebooks",
        "bin": "Dry waste", "recyclable": True,
        "tips": ["Keep it dry and clean.",
                 "Stack it flat instead of crumpling it.",
                 "Used tissues and food-stained paper don't belong with it."],
    },
    "plastic": {
        "examples": "Water bottles, tubs, food containers",
        "bin": "Dry waste", "recyclable": True,
        "tips": ["Empty and rinse it so food doesn't spoil the rest.",
                 "Crush bottles and put the cap back on.",
                 "Thin wrappers are harder to recycle. Collect them in one bag."],
    },
    "trash": {
        "examples": "Snack wrappers, coated cups, foil packets",
        "bin": "Dry waste", "recyclable": False,
        "tips": ["Wrappers, foil packets and coated cups usually can't be recycled.",
                 "Shake out any food first. Food goes in wet waste.",
                 "Used masks, pads and nappies are sanitary waste. Wrap them separately."],
    },
}
