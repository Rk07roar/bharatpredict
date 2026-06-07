"""
setup_stocks.py  —  Run once to pre-populate NSE & BSE stock lists.

Usage:
    cd backend
    python setup_stocks.py
"""

import sys, logging
logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")

from data.stock_loader import load_nse, load_bse, LISTS_DIR

print("=" * 60)
print("BharatPredict — Stock List Setup")
print("=" * 60)

print(f"\nLists will be saved to: {LISTS_DIR.resolve()}\n")

print("[1/2] NSE equities...")
nse = load_nse()
print(f"      ✓  {len(nse)} NSE equities loaded")

print("\n[2/2] BSE scrips...")
bse = load_bse()
if bse:
    print(f"      ✓  {len(bse)} BSE scrips loaded")
else:
    print("      ⚠  BSE download failed.")
    print("         To get BSE list manually:")
    print("           1. Visit https://www.bseindia.com/corporates/List_Scrips.aspx")
    print("           2. Segment=Equity, Status=Active → Submit → Download")
    print(f"           3. Save as {LISTS_DIR / 'BSE_scrips.csv'}")

print("\n" + "=" * 60)
print(f"NSE: {len(nse):>6,} stocks")
print(f"BSE: {len(bse):>6,} stocks")
print("=" * 60)
print("\nAll done! Start the backend with:  python app.py\n")
