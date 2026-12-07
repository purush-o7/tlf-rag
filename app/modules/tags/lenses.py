"""The 15 lenses: each is one kind of question a reader can ask of a market situation.

In `map` mode the lenses group the knowledge map: every canonical tag under its lens with its passage
count, which Claude reads before writing its search questions (`retrieval/questions.py`). In `tlf` mode
the LLM sees only these labels and one-line hints (`retrieval/frame.py`).
"""

LENSES: dict[str, str] = {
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
    "macro-intermarket": "carry trades, central-bank/rates, dollar/EM flows, bonds<->equities, risk-on/off, reflexivity/narrative regimes",
}

LENS_NAMES: list[str] = list(LENSES)


def lens_block() -> str:
    return "\n".join(f"- {k}: {v}" for k, v in LENSES.items())
