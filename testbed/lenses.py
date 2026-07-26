"""The 15 lenses handed to the AI — labels + one-line hints (the only 'vocabulary' it sees).
futures + macro-intermarket added for the new gap-fill books. Their units have no dedicated unit
CATEGORY (they landed in options/risk/general/trend-framework), so those two lenses select candidates
purely by TAG membership (see run.py path_lens_tag) — LENS_TO_CATEGORIES leaves them empty."""

LENSES = {
    "crowd-psychology":  "manias, panic, herding, mass emotion",
    "trader-psychology": "discipline, fear/greed, tilt, patience",
    "behavioral-bias":   "loss aversion, anchoring, overconfidence, randomness",
    "chart-pattern":     "reversal/continuation formations (H&S, tops/bottoms, triangles, flags, cup-and-handle)",
    "candlestick":       "session-level emotion (doji, hammer, engulfing)",
    "volume":            "smart-money accumulation/distribution, effort vs result",
    "price-action":      "bar-by-bar structure, trends, ranges, breakouts",
    "trend-framework":   "Dow theory, Wyckoff, Elliott wave",
    "indicator":         "RSI/MACD/oscillators, moving averages",
    "risk":              "position sizing, stops, survival, expectancy",
    "options":           "implied volatility, the price of fear, Greeks, spreads/strategies",
    "news-reaction":     "how the market discounts information / earnings / events",
    "india-context":     "NSE/BSE, Bank Nifty/Nifty, F&O, SEBI/STT, expiry, FII/DII",
    "futures":           "futures mechanics: contango/backwardation, roll yield, basis, cost of carry, curve, expiry/rollover",
    "macro-intermarket": "carry trades, central-bank/rates, dollar/EM flows, bonds↔equities, risk-on/off, reflexivity/narrative regimes",
}

# categories used in the units (map onto the lenses above; chart-pattern spans reversal+continuation).
# futures + macro-intermarket = [] → candidate selection falls back to TAG membership (their units are
# scattered across options/risk/general with no dedicated category).
LENS_TO_CATEGORIES = {
    "crowd-psychology":  ["psychology"],
    "trader-psychology": ["psychology"],
    "behavioral-bias":   ["behavioral-bias"],
    "chart-pattern":     ["reversal", "continuation"],
    "candlestick":       ["candlestick"],
    "volume":            ["volume"],
    "price-action":      ["price-action"],
    "trend-framework":   ["trend-framework"],
    "indicator":         ["indicator"],
    "risk":              ["risk"],
    "options":           ["options"],
    "news-reaction":     ["general", "price-action"],
    "india-context":     ["india-context"],
    "futures":           [],
    "macro-intermarket": [],
}
