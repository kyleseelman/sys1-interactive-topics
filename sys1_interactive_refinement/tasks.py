"""Pre-registered coupled multi-topic partitions and coarse zero-shot codebook seeds.

36 target fine-grained topics across 3 real corpora with gold labels:
  1. bills_20 (Congressional Bills, zli12321/Bills): 20 fine-grained CAP subtopics
     grouped into 5 coupled intra-macro sibling clusters of 4 subtopics each + Other slack.
     Chronological zero-leakage split: fit = 110th-111th Congress, dev = 112th Congress,
     test = 113th-114th Congress.
  2. ng20_10 (20 Newsgroups, bydate headers/footers/quotes stripped): 10 sibling groups
     grouped into 3 near-miss clusters (comp.*, sci.*, talk/religion) + Other slack.
  3. ohsumed_6 (OHSUMED MEDLINE clinical abstracts): 6 near-miss MeSH major-topic
     descriptors grouped into 3 clinical sibling pairs + Other clinical near-miss slack.
     Chronological zero-leakage split: fit/dev = 1987, test = 1988-1991.

CRITICAL: Every topic's zero-shot seed contains ONLY the coarse codebook label and a generic
one-line topic gloss — NEVER mentioning exclusions, sibling contrasts, or corpus-specific quirks.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TopicSpec:
    tid: str
    pool: str
    macro_group: str
    gold_key: tuple[str, str] | str
    title: str
    seed_desc: str


@dataclass(frozen=True)
class PoolSpec:
    pool_id: str
    corpus_name: str
    fit_per_topic: int
    fit_other: int
    dev_per_topic: int
    dev_other: int
    test_per_topic: int
    test_other: int
    macro_groups: tuple[str, ...]


POOLS: dict[str, PoolSpec] = {
    "bills_20": PoolSpec(
        pool_id="bills_20",
        corpus_name="U.S. Congressional Bills (CAP Fine-Grained Subtopics)",
        fit_per_topic=21,
        fit_other=100,
        dev_per_topic=12,
        dev_other=60,
        test_per_topic=21,
        test_other=100,
        macro_groups=("Health", "Domestic Commerce", "Energy", "Law and Crime", "Environment"),
    ),
    "ng20_10": PoolSpec(
        pool_id="ng20_10",
        corpus_name="20 Newsgroups (Bydate Stripped Sibling Partitions)",
        fit_per_topic=25,
        fit_other=70,
        dev_per_topic=15,
        dev_other=50,
        test_per_topic=26,
        test_other=80,
        macro_groups=("Computing", "Science", "Politics & Religion"),
    ),
    "ohsumed_6": PoolSpec(
        pool_id="ohsumed_6",
        corpus_name="OHSUMED Clinical Abstracts (MeSH Major-Topic Near-Misses)",
        fit_per_topic=28,
        fit_other=52,
        dev_per_topic=19,
        dev_other=36,
        test_per_topic=30,
        test_other=60,
        macro_groups=("Cardiovascular", "Oncology", "Endocrine"),
    ),
}


TOPICS: tuple[TopicSpec, ...] = (
    # --- Pool 1: Congressional Bills (20 fine-grained subtopics across 5 macro-topics) ---
    # Health (4)
    TopicSpec("bills_health_ins", "bills_20", "Health", ("Health", "Insurance"),
              "Health Insurance", "Legislation concerning health insurance coverage and benefits."),
    TopicSpec("bills_health_reform", "bills_20", "Health", ("Health", "Health Care Reform"),
              "Health Care Reform", "Legislation concerning systemic health care delivery and payment reform."),
    TopicSpec("bills_health_drug", "bills_20", "Health", ("Health", "Drug Industry"),
              "Pharmaceutical & Drug Industry", "Legislation concerning prescription drugs and pharmaceutical regulation."),
    TopicSpec("bills_health_fac", "bills_20", "Health", ("Health", "Medical Facilities"),
              "Medical Facilities", "Legislation concerning hospitals, clinics, and medical facilities."),
    # Domestic Commerce (4)
    TopicSpec("bills_comm_fin", "bills_20", "Domestic Commerce", ("Domestic Commerce", "Consumer Finance"),
              "Consumer Finance", "Legislation concerning consumer credit, mortgages, and financial protection."),
    TopicSpec("bills_comm_bank", "bills_20", "Domestic Commerce", ("Domestic Commerce", "Banking"),
              "Banking Institutions", "Legislation concerning banks, depository institutions, and banking oversight."),
    TopicSpec("bills_comm_smb", "bills_20", "Domestic Commerce", ("Domestic Commerce", "Small Businesses"),
              "Small Businesses", "Legislation concerning small business loans, programs, and assistance."),
    TopicSpec("bills_comm_sec", "bills_20", "Domestic Commerce", ("Domestic Commerce", "Securities & Commodities"),
              "Securities & Commodities", "Legislation concerning securities markets, exchanges, and commodities."),
    # Energy (4)
    TopicSpec("bills_energy_oil", "bills_20", "Energy", ("Energy", "Natural Gas & Oil"),
              "Natural Gas & Oil", "Legislation concerning petroleum, oil drilling, and natural gas production."),
    TopicSpec("bills_energy_ren", "bills_20", "Energy", ("Energy", "Alternative & Renewable"),
              "Alternative & Renewable Energy", "Legislation concerning solar, wind, biofuels, and renewable energy."),
    TopicSpec("bills_energy_cons", "bills_20", "Energy", ("Energy", "Conservation"),
              "Energy Conservation", "Legislation concerning energy efficiency and conservation standards."),
    TopicSpec("bills_energy_elec", "bills_20", "Energy", ("Energy", "Electricity"),
              "Electric Power & Grid", "Legislation concerning electric utilities, power generation, and transmission."),
    # Law and Crime (4)
    TopicSpec("bills_law_fam", "bills_20", "Law and Crime", ("Law and Crime", "Family Issues"),
              "Domestic & Family Law", "Legislation concerning family law, domestic relations, and juvenile matters."),
    TopicSpec("bills_law_drugs", "bills_20", "Law and Crime", ("Law and Crime", "Illegal Drugs"),
              "Controlled Substances & Illegal Drugs", "Legislation concerning illicit drug trafficking and enforcement."),
    TopicSpec("bills_law_court", "bills_20", "Law and Crime", ("Law and Crime", "Court Administration"),
              "Courts & Judicial Administration", "Legislation concerning federal courts, judgeships, and judicial procedure."),
    TopicSpec("bills_law_code", "bills_20", "Law and Crime", ("Law and Crime", "Criminal & Civil Code"),
              "Criminal & Civil Code", "Legislation amending criminal offenses, sentencing, and civil liability."),
    # Environment (4)
    TopicSpec("bills_env_spec", "bills_20", "Environment", ("Environment", "Species & Forest"),
              "Species & Forest Protection", "Legislation concerning wildlife conservation, endangered species, and forests."),
    TopicSpec("bills_env_air", "bills_20", "Environment", ("Environment", "Air Pollution"),
              "Air Quality & Emissions", "Legislation concerning air pollution, emissions, and clean air regulation."),
    TopicSpec("bills_env_water", "bills_20", "Environment", ("Environment", "Drinking Water"),
              "Safe Drinking Water", "Legislation concerning drinking water quality and municipal water safety."),
    TopicSpec("bills_env_waste", "bills_20", "Environment", ("Environment", "Hazardous Waste"),
              "Hazardous Waste & Toxics", "Legislation concerning toxic substances, Superfund, and hazardous waste."),

    # --- Pool 2: 20 Newsgroups (10 fine-grained sibling topics across 3 clusters) ---
    TopicSpec("ng_ibm_hw", "ng20_10", "Computing", "comp.sys.ibm.pc.hardware",
              "IBM PC Hardware", "Discussions about IBM PC compatible computer hardware and components."),
    TopicSpec("ng_mac_hw", "ng20_10", "Computing", "comp.sys.mac.hardware",
              "Apple Macintosh Hardware", "Discussions about Apple Macintosh computer hardware and peripherals."),
    TopicSpec("ng_mswin", "ng20_10", "Computing", "comp.os.ms-windows.misc",
              "Microsoft Windows OS", "Discussions about the Microsoft Windows operating system and software."),
    TopicSpec("ng_winx", "ng20_10", "Computing", "comp.windows.x",
              "X Window System", "Discussions about the X11 Window System on Unix workstations."),
    TopicSpec("ng_elec", "ng20_10", "Science", "sci.electronics",
              "Electronics & Circuits", "Discussions about electronic circuits, components, and electrical engineering."),
    TopicSpec("ng_med", "ng20_10", "Science", "sci.med",
              "Medicine & Health Science", "Discussions about medical conditions, clinical treatments, and health."),
    TopicSpec("ng_space", "ng20_10", "Science", "sci.space",
              "Space & Astronautics", "Discussions about space exploration, spacecraft, and astronomy."),
    TopicSpec("ng_christ", "ng20_10", "Politics & Religion", "soc.religion.christian",
              "Christianity", "Discussions about Christian faith, theology, and church doctrine."),
    TopicSpec("ng_atheism", "ng20_10", "Politics & Religion", "alt.atheism",
              "Atheism & Secularism", "Discussions about atheism, skepticism, and secular philosophy."),
    TopicSpec("ng_guns", "ng20_10", "Politics & Religion", "talk.politics.guns",
              "Firearms Policy & Politics", "Discussions about gun laws, firearms regulation, and Second Amendment politics."),

    # --- Pool 3: OHSUMED (6 clinical MeSH near-miss sibling topics) ---
    TopicSpec("ohs_mi", "ohsumed_6", "Cardiovascular", "Myocardial Infarction",
              "Myocardial Infarction", "Clinical studies primarily focused on acute myocardial infarction."),
    TopicSpec("ohs_angina", "ohsumed_6", "Cardiovascular", "Angina Pectoris",
              "Angina Pectoris", "Clinical studies primarily focused on angina pectoris chest pain syndromes."),
    TopicSpec("ohs_breast_ca", "ohsumed_6", "Oncology", "Breast Neoplasms",
              "Breast Neoplasms", "Clinical studies primarily focused on breast cancer diagnosis and therapy."),
    TopicSpec("ohs_lung_ca", "ohsumed_6", "Oncology", "Lung Neoplasms",
              "Lung Neoplasms", "Clinical studies primarily focused on lung and bronchial carcinoma."),
    TopicSpec("ohs_t1d", "ohsumed_6", "Endocrine", "Diabetes Mellitus, Insulin-Dependent",
              "Insulin-Dependent Diabetes", "Clinical studies primarily focused on insulin-dependent diabetes mellitus."),
    TopicSpec("ohs_t2d", "ohsumed_6", "Endocrine", "Diabetes Mellitus, Non-Insulin-Dependent",
              "Non-Insulin-Dependent Diabetes", "Clinical studies primarily focused on non-insulin-dependent diabetes mellitus."),
)


def topics_for_pool(pool_id: str) -> list[TopicSpec]:
    return [t for t in TOPICS if t.pool == pool_id]


def topic_by_id(tid: str) -> TopicSpec:
    for t in TOPICS:
        if t.tid == tid:
            return t
    raise KeyError(tid)
