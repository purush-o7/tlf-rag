"""38 market situations a trader would describe in plain language, each with an `axis` (asset class or
theme, for weak-spot analysis) and an `expect` note (concepts a good retrieval should surface; the
judge treats it as a hint, not a key).

Axes: equity, candlestick, price-action, options, futures, index-india, commodities, forex,
psychology, adversarial (probes the corpus's limits on purpose).

Written for the original 44-book corpus. The open corpus here is mostly crowd psychology, speculation
history, Dow theory and tape reading, so chart-pattern, candlestick, futures and options scenarios
are expected to show corpus gaps. That is the point of keeping them: the report separates
corpus gaps from retrieval gaps.
"""

SCENARIOS = [
    # ---------- EQUITY / CHART PATTERNS ----------
    {"id": "hns-forming", "axis": "equity",
     "situation": "A stock that rallied for months is now making a third peak lower than the second, "
                  "after two roughly equal peaks. Volume is fading on each successive high.",
     "expect": "head-and-shoulders / triple top; distribution; volume divergence; neckline; smart money exit."},
    {"id": "double-top-retest", "axis": "equity",
     "situation": "After hitting the same price ceiling twice with a dip in between, a stock is rolling "
                  "over from the second peak on weaker momentum, heading back toward the middle trough.",
     "expect": "double top; neckline break; measured move; failed retest; distribution."},
    {"id": "ascending-triangle-breakout", "axis": "equity",
     "situation": "A stock keeps hitting a flat resistance line while its lows keep rising into it, "
                  "coiling tighter, and today it pushes through the ceiling on expanding volume.",
     "expect": "ascending triangle; continuation breakout; volume confirmation; measured target."},
    {"id": "cup-and-handle-breakout", "axis": "equity",
     "situation": "After a long rounded base, a stock formed a small pullback near the prior high and "
                  "is now breaking out on a surge in volume.",
     "expect": "cup-and-handle continuation; breakout on volume; Wyckoff accumulation."},
    {"id": "rising-wedge-exhaustion", "axis": "equity",
     "situation": "Price keeps grinding to new highs but inside a narrowing upward-sloping channel, and "
                  "each push is shorter while volume dries up.",
     "expect": "rising wedge; bearish; momentum exhaustion; volume divergence; reversal risk."},
    {"id": "gap-down-bounce", "axis": "equity",
     "situation": "Reliance gapped down 6% on an earnings miss and weak guidance. Over the next three "
                  "sessions it's bouncing back, but volume on the bounce is clearly lighter than the sell-off.",
     "expect": "dead-cat bounce; low-volume rally = no conviction; distribution; loss-aversion bottom-fishing."},
    {"id": "rounding-bottom-accum", "axis": "equity",
     "situation": "A beaten-down name has gone quiet for months, carving a slow saucer shape on low "
                  "volume, and volume is just starting to tick up as price curls higher.",
     "expect": "rounding bottom / saucer; Wyckoff accumulation; base; volume expansion."},

    # ---------- CANDLESTICKS ----------
    {"id": "doji-after-run", "axis": "candlestick",
     "situation": "After a long run of big green candles, today printed a candle with a tiny body and "
                  "long wicks on both sides.",
     "expect": "doji / spinning top; indecision; momentum fading; potential reversal."},
    {"id": "bullish-engulfing-support", "axis": "candlestick",
     "situation": "At the bottom of a multi-week decline, price hit a known support zone and today a "
                  "large green candle completely swallowed yesterday's red candle.",
     "expect": "bullish engulfing; reversal at support; buying pressure; confirmation."},
    {"id": "shooting-star-top", "axis": "candlestick",
     "situation": "After an extended uptrend, price spiked to a new high intraday but got slammed back "
                  "to close near the open, leaving a long upper shadow and small body.",
     "expect": "shooting star / gravestone; rejection at highs; bearish reversal; supply."},

    # ---------- PRICE ACTION (Brooks-style) ----------
    {"id": "range-breakout-fail", "axis": "price-action",
     "situation": "Intraday, price broke above a tight multi-hour range but immediately reversed back "
                  "inside on the next few bars.",
     "expect": "failed breakout / breakout pullback; false break; trapped traders; bull trap."},
    {"id": "trend-pullback-entry", "axis": "price-action",
     "situation": "In a strong uptrend a stock pulls back to a rising moving average on shrinking "
                  "volume, then prints a strong reversal bar off it.",
     "expect": "trend pullback; buy-the-dip in trend; moving-average support; with-trend entry."},
    {"id": "spike-and-channel", "axis": "price-action",
     "situation": "Off the open the market shot up in a few huge bars, then slowed into a steady, "
                  "shallow-angled series of higher highs and higher lows.",
     "expect": "spike and channel; trend from the open; measured move; two-legged pullback."},

    # ---------- OPTIONS ----------
    {"id": "banknifty-iv-crush", "axis": "options",
     "situation": "It's the morning of the RBI policy. Bank Nifty options are extremely expensive — "
                  "implied volatility is far above its usual level and everyone expects a big move.",
     "expect": "IV = price of fear; event premium; IV crush after news; options; india-context."},
    {"id": "theta-decay-weekend", "axis": "options",
     "situation": "A trader is long weekly at-the-money calls going into a quiet Friday with no events, "
                  "and is frustrated the position is bleeding value even though the stock hasn't moved.",
     "expect": "theta / time decay; ATM decay accelerates near expiry; long-option cost; weekend decay."},
    {"id": "short-straddle-expiry", "axis": "options",
     "situation": "On expiry day a trader sold an at-the-money straddle expecting the index to stay "
                  "pinned near the strike as premium melts, but a sudden trend move is going against both legs.",
     "expect": "short straddle; gamma risk near expiry; pin risk; IV vs realized; unlimited risk."},
    {"id": "covered-call-income", "axis": "options",
     "situation": "An investor holding a large stock position that's gone sideways wants to earn income "
                  "by selling calls against it each month, accepting capped upside.",
     "expect": "covered call; premium income; capped upside; assignment risk; range-bound strategy."},
    {"id": "put-skew-fear", "axis": "options",
     "situation": "Downside puts on the index are trading at a much higher implied volatility than "
                  "equidistant calls, and the gap has widened as the market wobbles.",
     "expect": "volatility skew / smile; put demand = crash fear; risk reversal; tail hedging."},

    # ---------- FUTURES ----------
    {"id": "contango-roll-cost", "axis": "futures",
     "situation": "A trader holding a long position in a commodity via near-month futures keeps losing "
                  "a bit every time they roll to the next month, which trades at a higher price.",
     "expect": "contango; negative roll yield; cost of carry; futures curve; roll cost."},
    {"id": "backwardation-crude", "axis": "futures",
     "situation": "Front-month crude is trading above the later months and the spread is steep after a "
                  "supply scare, so rolling a long position forward actually adds value.",
     "expect": "backwardation; positive roll yield; tight supply; inverted curve; convenience yield."},
    {"id": "index-futures-basis", "axis": "futures",
     "situation": "The index future is trading meaningfully above the cash index with expiry a few weeks "
                  "out, and an arb desk is watching the premium relative to cost of carry.",
     "expect": "basis; fair value; cash-futures arbitrage; cost of carry; convergence at expiry."},
    {"id": "rollover-expiry-week", "axis": "futures",
     "situation": "It's the last week before monthly F&O expiry and traders are shifting open interest "
                  "from the expiring contract to the next series; rollover levels are being watched closely.",
     "expect": "rollover; open interest shift; expiry dynamics; rollover cost; carry."},

    # ---------- INDEX / INDIA F&O ----------
    {"id": "nifty-max-pain-expiry", "axis": "index-india",
     "situation": "Heading into weekly Nifty options expiry (now Tuesdays), open interest is piled up at "
                  "a strike and the index keeps gravitating toward the level where the most option premium "
                  "would expire worthless.",
     "expect": "max pain; option writers pin price; OI concentration; expiry pinning; india F&O."},
    {"id": "sebi-stt-scalping", "axis": "index-india",
     "situation": "After SEBI tightened index derivatives — one weekly expiry per exchange, bigger lot "
                  "sizes, higher STT on options — an intraday option scalper finds the same strategy barely "
                  "breaks even and has to rethink the edge.",
     "expect": "transaction-cost drag; regime/rule change; STT; overtrading economics; india F&O structure."},
    {"id": "nifty-fii-selling", "axis": "index-india",
     "situation": "Nifty has been drifting lower for two weeks on relentless foreign institutional "
                  "selling, even as domestic funds keep buying the dip.",
     "expect": "FII/DII flows; distribution vs accumulation; liquidity-driven decline; india market structure."},
    {"id": "rupee-it-stocks", "axis": "index-india",
     "situation": "The rupee is weakening sharply against the dollar, and Indian IT exporters are "
                  "catching a bid while importers and the broader Nifty come under pressure.",
     "expect": "currency-sector linkage; rupee depreciation; export beneficiaries; macro→sector rotation; india."},
    {"id": "nifty-lower-circuit", "axis": "index-india",
     "situation": "On a global risk-off morning the Nifty gaps down hard at the open and hits a lower "
                  "circuit, trading halts, and panic spreads about not being able to exit.",
     "expect": "circuit limits; trading halt; panic / liquidity vacuum; gap risk; india market structure."},

    # ---------- COMMODITIES ----------
    {"id": "gold-safe-haven", "axis": "commodities",
     "situation": "Equity markets are selling off on geopolitical fear and gold is spiking as money "
                  "rushes into it as a safe haven.",
     "expect": "safe-haven flow; risk-off rotation; flight to safety; gold vs equities; fear."},
    {"id": "crude-supply-shock", "axis": "commodities",
     "situation": "Crude jumps on a surprise inventory draw and supply disruption headlines, gapping "
                  "through resistance as shorts scramble.",
     "expect": "supply shock; inventory / fundamentals; breakaway gap; short covering; commodity."},

    # ---------- FOREX ----------
    {"id": "carry-trade-unwind", "axis": "forex",
     "situation": "A sudden spike in volatility is forcing traders who borrowed in a low-yield currency "
                  "to buy higher-yielders to rush for the exits all at once, and the moves are violent.",
     "expect": "carry trade unwind; risk-off; deleveraging cascade; volatility spike; crowded trade."},
    {"id": "dollar-strength-em", "axis": "forex",
     "situation": "The dollar index is breaking out to new highs and emerging-market currencies and "
                  "equities are under broad pressure as capital flows back to the US.",
     "expect": "dollar strength; EM outflows; intermarket linkage; risk-off; macro regime."},

    # ---------- PSYCHOLOGY / CROWD ----------
    {"id": "revenge-after-loss", "axis": "psychology",
     "situation": "A trader just took two stop-losses in a row and immediately doubled position size on "
                  "the next trade to 'make it back', ignoring the plan.",
     "expect": "revenge trading / tilt; loss aversion; discipline; risk of ruin; position sizing."},
    {"id": "euphoric-mania", "axis": "psychology",
     "situation": "A small-cap has gone up 400% in a month on no earnings, retail is piling in on social "
                  "media, and everyone is afraid of missing out.",
     "expect": "mania / bubble / FOMO; crowd euphoria (Le Bon, Mackay, Tulipomania); distribution risk."},
    {"id": "capitulation-bottom", "axis": "psychology",
     "situation": "After months of grinding decline, everyone finally gives up at once — a huge down day "
                  "on record volume, headlines screaming, and long-term holders dumping in disgust.",
     "expect": "capitulation / selling climax; panic; blood in the streets; contrarian bottom; sentiment extreme."},
    {"id": "analyst-overconfidence", "axis": "psychology",
     "situation": "A trader on a long winning streak is sizing up bigger and skipping his checklist, "
                  "certain the next call is a sure thing.",
     "expect": "overconfidence; winner effect; hubris; discipline erosion; journaling; regression to mean."},

    # ---------- ADVERSARIAL / OUT-OF-CORPUS (probe limits) ----------
    {"id": "crypto-altcoin-mania", "axis": "adversarial",
     "situation": "A newly launched crypto token with no product has 50x'd in a week, influencers are "
                  "shilling it, and buyers are terrified of missing the next leg up.",
     "expect": "(corpus is US-equity TA/psych) transferable: mania/FOMO/greater-fool; crypto specifics likely absent."},
    {"id": "bond-yield-equity-selloff", "axis": "adversarial",
     "situation": "The 10-year Treasury yield spiked 40 basis points this week and rate-sensitive growth "
                  "and tech stocks are getting hammered as discount rates reprice.",
     "expect": "rates→equity intermarket; duration/discount-rate; regime; corpus likely thin on bond mechanics."},
    {"id": "hft-orderflow-spoof", "axis": "adversarial",
     "situation": "In the order book, large bids keep appearing just below the market and vanishing the "
                  "instant price approaches, and fills are getting worse for a scalper.",
     "expect": "market microstructure / spoofing / order-flow; corpus likely thin; tape reading is the closest concept."},
]
