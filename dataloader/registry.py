"""The known datasets.

Column names follow the canonical public release of each dataset. If your copy
differs, either rename the columns in the CSV or patch the spec here — the
loader reports the mismatch with the columns it actually found, so you will not
be guessing.

Adding a dataset means adding a :class:`~dataloader.spec.DatasetSpec` to
``DATASET_SPECS``; nothing else in the package needs to change.
"""
from __future__ import annotations

from typing import Dict, List

from .pums_codes import OCCP_CODES, POBP_CODES, ST_CODES
from .spec import DatasetSpec

# Sentinels the FICO HELOC release uses for "no record" / "not applicable".
_HELOC_NA = (-9, -8, -7)

# ACS columns that are numeric; every other ACS column is a coded category.
_ACS_NUMERIC = ("AGEP", "WKHP", "PINCP")


def _pums_levels(codes) -> tuple:
    """A PUMS code list as loader level strings ("1.0"), in string order.

    String order is a fixed, data-independent function of the public list, so
    the integer code a level receives depends on the dictionary alone.
    """
    return tuple(sorted(f"{float(c)}" for c in codes))


DATASET_SPECS: Dict[str, DatasetSpec] = {
    # ------------------------------------------------------------------ adult
    "adult": DatasetSpec(
        name="adult",
        target="target",
        positive_class=None,  # this copy is already 0/1
        favourable_class=1,
        drop=("fnlwgt", "education","capital-gain","capital-loss",),  # sampling weight; education == education-num
        categorical=(
            "workclass",
            "marital-status",
            "occupation",
            "relationship",
            "race",
            "sex",
            "native-country",
        ),
        numerical=(
            "age",
            "education-num",
            "hours-per-week",
        ),
        immutable=(),
        # immutable=("race", "sex", "native-country"),
        # change_cost={
        #     "education-num": 4.0,
        #     "occupation": 3.0,
        #     "workclass": 2.0,
        #     "marital-status": 3.0,
        #     "relationship": 3.0,
        #     "hours-per-week": 1.0,
        #     "capital-gain": 2.0,
        #     "capital-loss": 2.0,
        # },
        na_values=("?",),
        description="UCI Adult / Census Income. Label: income > $50K.",
        # Public domain, from the UCI adult.names dictionary rather than from
        # the file. This copy of the data ships the categoricals already
        # integer-coded, 0..N-1, so the declared levels are those codes; the
        # counts are what the documentation fixes them to be:
        #
        #   workclass        8 documented + the "?" level            =  9
        #   marital-status   7 documented                            =  7
        #   occupation      14 documented + the "?" level            = 15
        #   relationship     6 documented                            =  6
        #   race             5 documented                            =  5
        #   sex              2 documented                            =  2
        #   native-country  41 documented + the "?" level            = 42
        #
        # "?" is a level here, not a gap: na_values marks it, and it survives
        # coding as its own category, so a domain that left it out would make
        # every row carrying it out-of-domain.
        #
        # Numeric bounds are padded, on the compas rule: round, generous
        # ceilings, because a bound the data can exceed voids the guarantee
        # while slack only costs noise. The documented values are age 17..90
        # (extraction condition age > 16, Census top-code 90) and
        # hours-per-week 1..99 (top-code 99); both are widened to round
        # numbers no plausible record reaches, so a re-extraction or a
        # different vintage of the file cannot land outside them.
        #
        # education-num is the exception and is left exact: it is a closed
        # enumeration of the 16 documented education levels, not a quantity.
        # There is no seventeenth level to guard against, so padding it would
        # widen the Laplace scale on that column for nothing.
        domain={
            "workclass":      tuple(str(i) for i in range(9)),
            "marital-status": tuple(str(i) for i in range(7)),
            "occupation":     tuple(str(i) for i in range(15)),
            "relationship":   tuple(str(i) for i in range(6)),
            "race":           tuple(str(i) for i in range(5)),
            "sex":            ("0", "1"),
            "native-country": tuple(str(i) for i in range(42)),
            "age":            ("int", 16, 100),   # documented 17..90
            "education-num":  ("int", 1, 16),     # closed set, see above
            "hours-per-week": ("int", 1, 120),    # documented 1..99
        },
    ),
    # ------------------------------------------------------------------ heloc
    "heloc": DatasetSpec(
        name="heloc",
        target="RiskPerformance",
        positive_class=None,  # this copy is already 0/1
        favourable_class=1,
        categorical=("MaxDelq2PublicRecLast12M", "MaxDelqEver"),
        numerical=None,  # everything else is numeric
        immutable=(),
        # credit history length cannot shrink
        # immutable=("MSinceOldestTradeOpen",),
        # change_cost={
        #     "ExternalRiskEstimate": 5.0,
        #     "NumSatisfactoryTrades": 3.0,
        #     "PercentTradesNeverDelq": 4.0,
        #     "NetFractionRevolvingBurden": 1.0,
        #     "NetFractionInstallBurden": 1.0,
        #     "NumInqLast6M": 2.0,
        # },
        na_values=_HELOC_NA,
        description="FICO HELOC. Label: RiskPerformance == 'Good'.",
        # Public domain from the FICO xML Challenge data dictionary and from
        # credit-reporting rules, not from the file. These are a priori design
        # choices; the observed maxima are quoted only to show the headroom.
        #
        # Categorical levels: the dictionary defines MaxDelq2PublicRecLast12M
        # on 0..9 (0 derogatory comment, 1-4 120/90/60/30 days delinquent,
        # 5-6 unknown delinquency, 7 current and never delinquent, 8-9 all
        # other) and MaxDelqEver on 1..9 (1 no such value, 2 derogatory, 3-6
        # 120/90/60/30 days, 7 unknown, 8 current and never delinquent, 9 all
        # other). The file shows 9 and 7 of those levels.
        #
        # Numeric bounds, by kind:
        #   * percentages, and the 0..100 risk-score scale: exactly [0, 100];
        #   * months of credit history: 1000 (83 years -- a borrower of 101
        #     who opened a line at 18). Observed oldest trade 803;
        #   * MSinceMostRecentDelq: 84. Under the FCRA a delinquency leaves
        #     the report after seven years, which is why the file stops at 83;
        #   * MSinceMostRecentInqexcl7days: 24. Hard inquiries stay on the
        #     report for two years; observed 24;
        #   * trade counts: 150 for totals (observed 104), 50 for sub-counts
        #     (observed <= 32); inquiries in six months 100 (observed 66);
        #   * net fraction burdens are percentages that exceed 100 when the
        #     balance exceeds the limit, with no hard ceiling. Capped by policy
        #     at 300 (revolving, observed 232) and 500 (installment, observed
        #     471); a different vintage of the file could exceed them, and
        #     domain.check() would then warn.
        #
        # NOTE: the -7/-8/-9 sentinels become NaN and numeric NaNs are filled
        # with the column median (loader.py). That median is a statistic of the
        # data; the imputed value is not covered by the guarantee. It is also
        # why ten columns are declared "float": the median of an even count
        # can be x.5, so those columns are not integer after imputation.
        domain={
            "MaxDelq2PublicRecLast12M": tuple(f"{i}.0" for i in range(0, 10)),
            "MaxDelqEver":              tuple(f"{i}.0" for i in range(1, 10)),
            "ExternalRiskEstimate":           ("float", 0, 100),
            "MSinceOldestTradeOpen":          ("float", 0, 1000),
            "MSinceMostRecentTradeOpen":      ("int", 0, 1000),
            "AverageMInFile":                 ("int", 0, 1000),
            "NumSatisfactoryTrades":          ("int", 0, 150),
            "NumTrades60Ever2DerogPubRec":    ("int", 0, 50),
            "NumTrades90Ever2DerogPubRec":    ("int", 0, 50),
            "PercentTradesNeverDelq":         ("int", 0, 100),
            "MSinceMostRecentDelq":           ("float", 0, 84),
            "NumTotalTrades":                 ("int", 0, 150),
            "NumTradesOpeninLast12M":         ("int", 0, 50),
            "PercentInstallTrades":           ("int", 0, 100),
            "MSinceMostRecentInqexcl7days":   ("float", 0, 24),
            "NumInqLast6M":                   ("int", 0, 100),
            "NumInqLast6Mexcl7days":          ("int", 0, 100),
            "NetFractionRevolvingBurden":     ("float", 0, 300),
            "NetFractionInstallBurden":       ("float", 0, 500),
            "NumRevolvingTradesWBalance":     ("float", 0, 50),
            "NumInstallTradesWBalance":       ("float", 0, 50),
            "NumBank2NatlTradesWHighUtilization": ("float", 0, 50),
            "PercentTradesWBalance":          ("float", 0, 100),
        },
    ),
    # ----------------------------------------------------------------- compas
    "compas": DatasetSpec(
        name="compas",
        target="low_risk",
        positive_class=None,  # already 0/1
        favourable_class=1,   # low_risk == 1 is the good outcome
        drop=(),
        categorical=("sex", "race", "c_charge_degree"),
        numerical=(
            "age",
            "priors_count",
            "juv_fel_count",
            "juv_misd_count",
            "juv_other_count",
        ),
        immutable=(),
        # immutable=("sex", "race", "age", "age_cat"),
        # change_cost={
        #     "priors_count": 5.0,
        #     "juv_fel_count": 5.0,
        #     "juv_misd_count": 5.0,
        #     "juv_other_count": 5.0,
        #     "c_charge_degree": 3.0,
        # },
        description="ProPublica COMPAS. Label: two-year recidivism.",
        # Public domain, declared from the ProPublica data description rather
        # than from the file. The coded levels are the loader's string codes.
        # Numeric upper bounds are round, generous ceilings -- the sensitivity
        # is the range, so every unit of slack is noise, but a bound the data
        # can exceed voids the guarantee. Adjust from documentation, not data.
        domain={
            "sex":             ("1", "2"),
            "race":            ("1", "2", "3", "4", "5", "6"),
            "c_charge_degree": ("1", "2"),
            "age":             ("int", 18, 100),
            "priors_count":    ("int", 0, 50),
            "juv_fel_count":   ("int", 0, 25),
            "juv_misd_count":  ("int", 0, 25),
            "juv_other_count": ("int", 0, 25),
        },
    ),
    # ------------------------------------------------------------- acs_income
    "acs_income": DatasetSpec(
        name="acs_income",
        target="income",
        positive_class=None,  # already 0/1
        favourable_class=1,
        categorical=("COW", "SCHL", "MAR", "OCCP", "POBP", "RELP", "SEX", "RAC1P"),
        numerical=("AGEP", "WKHP"),
        immutable=(),
        # immutable=("AGEP", "SEX", "RAC1P", "POBP"),
        # change_cost={"SCHL": 4.0, "OCCP": 3.0, "COW": 2.0, "WKHP": 1.0, "MAR": 3.0},
        description="folktables ACSIncome. Label: personal income > $50K.",
        # From the ACS PUMS data dictionary. AGEP and WKHP are top-coded at 99
        # by the Census Bureau, so 99 is the genuine ceiling. Level lists use
        # the loader's string codes ("1.0", not 1). OCCP (530 codes) and POBP
        # (224 codes) come from the 2018 dictionary via dataloader/pums_codes.py
        # (generated by scripts/build_pums_codes.py; the lists are identical in
        # 2019 and 2021). They are a superset of the file -- e.g. OCCP 9920,
        # "unemployed", which the folktables filter never produces.
        #
        # Declaring POBP renumbers its codes (five dictionary codes the file
        # lacks sort among the observed ones), so the dataset artifact must be
        # rebuilt (explainer_train.py --refresh-dataset) and the models
        # retrained. An artifact built before this change still loads, but
        # public_domain_for falls back to the observed codebook and DP-NICE
        # refuses it.
        domain={
            "OCCP":  _pums_levels(OCCP_CODES),
            "POBP":  _pums_levels(POBP_CODES),
            "COW":   tuple(f"{i}.0" for i in range(1, 10)),
            "SCHL":  tuple(f"{i}.0" for i in range(1, 25)),
            "MAR":   tuple(f"{i}.0" for i in range(1, 6)),
            "RELP":  tuple(f"{i}.0" for i in range(0, 18)),
            "SEX":   ("1.0", "2.0"),
            "RAC1P": tuple(f"{i}.0" for i in range(1, 10)),
            "AGEP":  ("int", 0, 99),
            "WKHP":  ("int", 1, 99),
        },
    ),
    # ------------------------------------------------------- acs_pub_coverage
    "acs_pub_coverage": DatasetSpec(
        name="acs_pub_coverage",
        target="PUBCOV",
        positive_class=None,
        favourable_class=1,
        categorical=(
            "SCHL", "MAR", "SEX", "DIS", "ESP", "CIT", "MIG", "MIL", "ANC",
            "NATIVITY", "DEAR", "DEYE", "DREM", "ESR", "ST", "FER", "RAC1P",
        ),
        numerical=("AGEP", "PINCP"),
        immutable=(),
        # immutable=("AGEP", "SEX", "RAC1P", "NATIVITY", "DEAR", "DEYE", "DREM"),
        # change_cost={"SCHL": 4.0, "PINCP": 2.0, "ESR": 3.0, "MAR": 3.0},
        description="folktables ACSPublicCoverage. Label: has public coverage.",
        # As acs_pubcov_catx below, except that this is the nationwide task, so
        # ST is every state code in the PUMS dictionary (50 states, DC and
        # Puerto Rico; dataloader/pums_codes.py).
        domain={
            "SCHL":     tuple(f"{i}.0" for i in range(1, 25)),
            "MAR":      tuple(f"{i}.0" for i in range(1, 6)),
            "SEX":      ("1.0", "2.0"),
            "DIS":      ("1.0", "2.0"),
            "ESP":      tuple(f"{i}.0" for i in range(0, 9)),
            "CIT":      tuple(f"{i}.0" for i in range(1, 6)),
            "MIG":      tuple(f"{i}.0" for i in range(1, 4)),
            "MIL":      tuple(f"{i}.0" for i in range(0, 5)),
            "ANC":      tuple(f"{i}.0" for i in range(1, 5)),
            "NATIVITY": ("1.0", "2.0"),
            "DEAR":     ("1.0", "2.0"),
            "DEYE":     ("1.0", "2.0"),
            "DREM":     ("1.0", "2.0"),
            "ESR":      tuple(f"{i}.0" for i in range(0, 7)),
            "ST":       _pums_levels(ST_CODES),
            "FER":      tuple(f"{i}.0" for i in range(0, 3)),
            "RAC1P":    tuple(f"{i}.0" for i in range(1, 10)),
            "AGEP":     ("int", 0, 64),
            "PINCP":    ("int", -19998, 30000),
        },
    ),
    # --------------------------------------------- acs_pubcov_catx
    "acs_pubcov_catx": DatasetSpec(
        name="acs_pubcov_catx",
        target="target",
        positive_class=None,     # already boolean; the loader maps False/True to 0/1
        favourable_class=1,      # having public coverage is the good outcome
        categorical=(
            "SCHL", "MAR", "SEX", "DIS", "ESP", "CIT", "MIG", "MIL", "ANC",
            "NATIVITY", "DEAR", "DEYE", "DREM", "ESR", "ST", "FER", "RAC1P",
        ),
        numerical=("AGEP", "PINCP"),
        immutable=(),
        # immutable=("AGEP", "SEX", "RAC1P", "NATIVITY", "DEAR", "DEYE", "DREM"),
        description="folktables ACSPublicCoverage, CA+TX extract. "
                    "Label: has public health coverage.",
        # Public domain from the ACS PUMS data dictionary and the folktables
        # task definition, not from the file. Levels are the loader's string
        # codes ("1.0", not 1), as for acs_income.
        #
        # Several recodes use 0 for "not applicable" -- ESP for a person who is
        # not an own child, MIL under 17, ESR and FER under 16 -- and that 0 is
        # a level here, not a gap: it survives coding as its own category, so a
        # domain omitting it would put every such row out of domain.
        #
        # ST is declared as the two states this extract covers rather than all
        # 56 FIPS codes. A wider declaration cannot be represented by a
        # codebook built from two states, so public_domain_for would discard it
        # and fall back to the observed levels -- the same result, reached less
        # honestly.
        #
        # Numeric bounds come from the task's own filter (folktables
        # public_coverage_filter keeps AGEP < 65 and PINCP <= 30000) and from
        # the ACS bottom-code on income (-19998). Those are documented
        # ceilings, so they are used as-is rather than padded.
        domain={
            "SCHL":     tuple(f"{i}.0" for i in range(1, 25)),
            "MAR":      tuple(f"{i}.0" for i in range(1, 6)),
            "SEX":      ("1.0", "2.0"),
            "DIS":      ("1.0", "2.0"),
            "ESP":      tuple(f"{i}.0" for i in range(0, 9)),
            "CIT":      tuple(f"{i}.0" for i in range(1, 6)),
            "MIG":      tuple(f"{i}.0" for i in range(1, 4)),
            "MIL":      tuple(f"{i}.0" for i in range(0, 5)),
            "ANC":      tuple(f"{i}.0" for i in range(1, 5)),
            "NATIVITY": ("1.0", "2.0"),
            "DEAR":     ("1.0", "2.0"),
            "DEYE":     ("1.0", "2.0"),
            "DREM":     ("1.0", "2.0"),
            "ESR":      tuple(f"{i}.0" for i in range(0, 7)),
            "ST":       ("6.0", "48.0"),
            "FER":      tuple(f"{i}.0" for i in range(0, 3)),
            "RAC1P":    tuple(f"{i}.0" for i in range(1, 10)),
            "AGEP":     ("int", 0, 64),
            "PINCP":    ("int", -19998, 30000),
        },
    ),
    # -------------------------------------------------- GiveMeSomeCredit
    "GiveMeSomeCredit": DatasetSpec(
        name="GiveMeSomeCredit",
        target="SeriousDlqin2yrs",
        positive_class=None,
        favourable_class=0,  # a good outcome is *no* delinquency
        drop=("Unnamed: 0",),  # Kaggle's unnamed row index
        categorical=(),  # entirely numeric
        numerical=None,
        immutable=(),
        # immutable=("age",),
        # change_cost={
        #     "RevolvingUtilizationOfUnsecuredLines": 1.0,
        #     "DebtRatio": 1.0,
        #     "MonthlyIncome": 3.0,
        #     "NumberOfOpenCreditLinesAndLoans": 2.0,
        #     "NumberRealEstateLoansOrLines": 3.0,
        #     "NumberOfDependents": 5.0,
        #     "NumberOfTime30-59DaysPastDueNotWorse": 4.0,
        #     "NumberOfTimes90DaysLate": 4.0,
        #     "NumberOfTime60-89DaysPastDueNotWorse": 4.0,
        # },
        description="Kaggle Give Me Some Credit. Label: 90-day delinquency.",
        # PROVISIONAL. Kaggle's data dictionary gives types but no ranges, and
        # this file has extreme outliers (utilisation ratios in the tens of
        # thousands, a DebtRatio above 300,000). The bounds below are wide
        # enough to contain the file, which makes the Laplace scale on the two
        # ratio columns enormous. The defensible alternative is a *semantic*
        # domain -- utilisation in [0, 1], DebtRatio capped at a policy value
        # -- which would make those rows out-of-domain and is a modelling
        # decision to take deliberately. The count columns use 98 as a
        # sentinel code in the source, hence the 100 ceiling.
        #
        # Headroom over the observed maxima, which is what the padding buys:
        # utilisation 1.18x, DebtRatio 1.21x, MonthlyIncome 1.16x, open lines
        # 1.72x, real-estate lines 1.85x, dependents 1.50x. Those are already
        # generous and are left alone -- widening them further would raise the
        # Laplace scale on the worst columns for no gain, and utilisation and
        # DebtRatio are the two that hurt.
        #
        # age is the exception: 109 observed against a 110 ceiling is a single
        # year of slack, and unlike the count columns 110 is not a documented
        # code -- a different vintage of this file with one 111-year-old would
        # void the guarantee. Widened to 120, which costs ~9% more noise on a
        # column whose range is already the largest of the count-like ones.
        domain={
            "RevolvingUtilizationOfUnsecuredLines": ("float", 0.0, 60000.0),
            "age":                                  ("int", 0, 120),
            "NumberOfTime30-59DaysPastDueNotWorse": ("int", 0, 100),
            "DebtRatio":                            ("float", 0.0, 400000.0),
            "MonthlyIncome":                        ("int", 0, 3500000),
            "NumberOfOpenCreditLinesAndLoans":      ("int", 0, 100),
            "NumberOfTimes90DaysLate":              ("int", 0, 100),
            "NumberRealEstateLoansOrLines":         ("int", 0, 100),
            "NumberOfTime60-89DaysPastDueNotWorse": ("int", 0, 100),
            "NumberOfDependents":                   ("int", 0, 30),
        },
    ),

    # --------------------------------------------- hospital_discharge
    # NY SPARCS inpatient discharges, 80,000 rows. The columns arrive already
    # integer-encoded, so the levels below are the encoded codes, not the
    # original SPARCS labels. Some columns were re-encoded densely (Gender
    # 1-3, Zip 1-51) and some kept their original sparse code space (CCS
    # Diagnosis spans 1-917 with 261 distinct values).
    "hospital_discharge": DatasetSpec(
        name="hospital_discharge",
        target="Total Costs",
        # Continuous target, binarised at the mean of $14,803 -- 27.1% of stays
        # are above it, so the majority-class baseline is 0.729. A median split
        # would have been balanced; the mean was chosen deliberately, to ask
        # about above-average cost rather than the upper half.
        positive_threshold=14803.0,
        # Low cost is the good outcome, so a counterfactual for a stay
        # predicted expensive aims at 0.
        favourable_class=0,
        # Dropped: idx is a row identifier; Total Charges is target leakage
        # (correlation 0.92 with Total Costs -- a depth-3 tree on it alone
        # predicts this label at 86%); Discharge Year is constant; Health
        # Service Area and Hospital County are the coarse geography.
        drop=("idx", "Total Charges", "Discharge Year",
              "Health Service Area", "Hospital County"),
        categorical=(
            "Zip Code - 3 digits", "Gender", "Race", "Ethnicity",
            "Type of Admission", "Patient Disposition",
            "APR Medical Surgical Description",
            "Payment Typology 1", "Payment Typology 2", "Payment Typology 3",
            "Abortion Edit Indicator", "Emergency Department Indicator",
        ),
        # The clinical code columns are carried as numeric by explicit choice.
        # They are nominal in the source -- DRG 141 is not greater than DRG
        # 140 -- so HEOM will compute distances between arbitrary code numbers
        # and a counterfactual may propose moving between adjacent codes. The
        # alternative, one-hot encoding 312 + 261 + 226 levels, was rejected on
        # cost: it takes the encoded width from ~125 to ~1,300, and every
        # explainer query pays for that width. Worth stating in the paper
        # rather than leaving as a silent assumption.
        numerical=(
            "Age Group", "Length of Stay", "CCS Diagnosis Code",
            "CCS Procedure Code", "APR DRG Code", "APR MDC Code",
            "APR Severity of Illness Code", "APR Risk of Mortality",
            "Birth Weight",
        ),
        immutable=(),
        # Gender 3 occurs once in 80,000 records. A level with a single record
        # cannot be learned, cannot appear in more than one of the three
        # splits, and as a sensitive attribute it would add a candidate value
        # the attack can never be right about. Excluded, which also makes
        # Gender genuinely binary and lets its declared domain say so.
        exclude_rows={"Gender": ("3",)},
        description="NY SPARCS inpatient discharges. Label: total cost above "
                    "the $14,803 mean.",
        # Bounds are the encoded code space, which for this file is what the
        # documentation amounts to: the dense columns are declared over their
        # full 1..N range, the sparse code columns over the code space they are
        # drawn from rather than the 261 values this extract happens to show.
        domain={
            "Age Group":                    ("int", 1, 5),
            "Length of Stay":               ("int", 1, 120),
            "CCS Diagnosis Code":           ("int", 1, 917),
            "CCS Procedure Code":           ("int", 0, 999),
            "APR DRG Code":                 ("int", 1, 955),
            "APR MDC Code":                 ("int", 1, 25),
            "APR Severity of Illness Code": ("int", 0, 4),
            "APR Risk of Mortality":        ("int", 1, 5),
            "Birth Weight":                 ("int", 0, 6500),
            "Zip Code - 3 digits":    tuple(str(i) for i in range(1, 52)),
            "Gender":                 ("1", "2"),   # 3 excluded, see above
            "Race":                   ("1", "2", "3", "4"),
            "Ethnicity":              ("1", "2", "3", "4"),
            "Type of Admission":      tuple(str(i) for i in range(1, 7)),
            "Patient Disposition":    tuple(str(i) for i in range(1, 20)),
            "APR Medical Surgical Description": ("1", "2", "3"),
            "Payment Typology 1":     tuple(str(i) for i in range(1, 11)),
            "Payment Typology 2":     tuple(str(i) for i in range(1, 12)),
            "Payment Typology 3":     tuple(str(i) for i in range(1, 12)),
            "Abortion Edit Indicator":        ("1", "2"),
            "Emergency Department Indicator": ("1", "2"),
        },
    ),
}


def list_datasets() -> List[str]:
    """Names accepted by :func:`get_spec` / ``--dataset``."""
    return sorted(DATASET_SPECS)


def get_spec(name: str) -> DatasetSpec:
    try:
        return DATASET_SPECS[name]
    except KeyError:
        raise KeyError(
            f"unknown dataset {name!r}. Known: {', '.join(list_datasets())}"
        ) from None
