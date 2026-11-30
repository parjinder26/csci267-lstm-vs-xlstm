"""Stock universe for the ranking bot.

WARNING, survivorship bias: this is a list of large US companies as they stand in 2026, so it
contains today's winners and none of the companies that failed or shrank. Absolute returns from
this universe are inflated. Judge strategies by their excess return over the equal-weight
portfolio of the same stocks, and say so in the paper.
"""
LARGE_CAP_2026 = """
AAPL ABBV ABT ACN ADBE AIG AMD AMGN AMT AMZN AVGO AXP BA BAC BK BKNG BLK BMY BRK-B C CAT CHTR CL
CMCSA COF COP COST CRM CSCO CVS CVX DE DHR DIS DUK EMR FDX GD GE GILD GM GOOGL GS HD HON IBM INTC
INTU JNJ JPM KHC KO LIN LLY LMT LOW MA MCD MDLZ MDT MET META MMM MO MRK MS MSFT NEE NFLX NKE NVDA
ORCL PEP PFE PG PM PYPL QCOM RTX SBUX SCHW SO SPG T TGT TMO TMUS TSLA TXN UNH UNP UPS USB V VZ WFC
WMT XOM
""".split()
