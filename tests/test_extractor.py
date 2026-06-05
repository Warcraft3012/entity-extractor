import sys
import os
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from extractor import EntityExtractor, _rule_extract

extractor = EntityExtractor(use_ml_fallback=False)


class TestRuleExtraction:

    def test_upi_basic(self):
        assert _rule_extract("upi-swiggy-swiggyupi@axisbank-utib0000000-209323473444-food") == "swiggy"

    def test_upi_personal(self):
        assert _rule_extract("upi-vanidevirpatel-ranchhodaram98@okicici-bacb0000017-209274725322-upi") == "vanidevirpatel"

    def test_upi_business(self):
        assert _rule_extract("upi-sheetalcollection-9920116622@okbizaxis-utib0000000-300807591262-shopping") == "sheetalcollection"

    def test_imps(self):
        assert _rule_extract("imps-209400523291-googleindiadigital-utib-xxxxxxxxxxx2063-") == "googleindiadigital"

    def test_neft_cr(self):
        assert _rule_extract("neftcr-pytm0123456-one97communicationslimited-narpatsinghrajput-pytm123") == "one97communicationslimited"

    def test_neft_dr(self):
        assert _rule_extract("neftdr-hdfc0000001-acmetraders-ref001-20230401") == "acmetraders"

    def test_no_match(self):
        assert _rule_extract("openingbalance") is None

    def test_pos_no_match(self):
        assert _rule_extract("pos416021xxxxxx1430winecentre") is None


class TestExtractor:

    def test_returns_string(self):
        result = extractor.extract("upi-googlepay-goog-payment@okaxis-123-earnedforusingg")
        assert isinstance(result, str) and len(result) > 0

    def test_unknown_fallback(self):
        assert extractor.extract("openingbalance") == "unknown"

    def test_batch(self):
        narrations = pd.Series([
            "upi-swiggy-swiggyupi@axisbank-utib0000000-123-food",
            "imps-209400523291-googleindiadigital-utib-xxxxxxxxxxx2063-",
            "openingbalance",
        ])
        results = extractor.extract_batch(narrations)
        assert results.iloc[0] == "swiggy"
        assert results.iloc[1] == "googleindiadigital"
        assert results.iloc[2] == "unknown"

    def test_case_insensitive(self):
        a = extractor.extract("upi-swiggy-swiggyupi@axisbank-utib0000000-123-food")
        b = extractor.extract("UPI-SWIGGY-SWIGGYUPI@AXISBANK-UTIB0000000-123-FOOD")
        assert a == b
