from pathlib import Path

DIR_DATA = Path("data")
DIR_CSV_CLEAN = Path("export/csv_clean")
DIR_CSV_TIDY = Path("export/csv_tidy")
DIR_STATS = Path("export/stats")
DIR_FIGURES = Path("figure")

FILE_ROSTER = "_students.json"
FILE_DEMOGRAPHICS = "0_Demographics.csv"
FILE_PARTICIPANTS = "participants.csv"
FILE_CHOICES_BINARY = "choices_binary.csv"
FILE_CHOICES_RANKING = "choices_ranking.csv"

STUDY_WAVE_1_PILOT = "wave_1_pilot"
STUDY_WAVE_2_FIDELITY_AGENCY = "wave_2_fidelity_agency"
STUDY_WAVE_2_LAYERING = "wave_2_layering"

WAVE_1_SURVEY_FILES = {
    "E01": "1_Panorama-Mobile-Lumion_vs_Panorama-Mobile-Unity.csv",
    "E02": "2_Panorama-HMD-Lumion_vs_Panorama-HMD-Unity.csv",
    "E03": "3_Panorama-Mobile-Lumion_vs_Panorama-HMD-Lumion.csv",
    "E04": "4_Panorama-Mobile-Unity_vs_Panorama-HMD-Unity.csv",
    "E05": "5_Panorama-HMD-Unity_vs_Interactive-PC-Unity.csv",
    "E06": "6_Interactive-PC-Unity_vs_Interactive-HMD-Unity.csv",
}

WAVE_2_SURVEY_FILES = {
    "S1.1": "S1.1 Panorama Lumion.csv",
    "S1.2": "S1.2 Panorama Unity.csv",
    "S1.3": "S1.3 Panorama Mobile.csv",
    "S1.4": "S1.4 Panorama PC.csv",
    "S1.5": "S1.5 Panorama HMD.csv",
    "S2.2": "S2.2 Interactive Unity.csv",
    "S2.3": "S2.3 Mobile Unity.csv",
    "S2.4": "S2.4 PC Unity.csv",
    "S2.5": "S2.5 HMD Unity.csv",
    "S3.2": "S3.2 Interactive Unity Layered.csv",
    "S3.3": "S3.3 Interactive Mobile Unity.csv",
    "S3.4": "S3.4 Interactive PC Unity.csv",
    "S3.5": "S3.5 Interactive HMD Unity.csv",
}

SURVEY_FILES = {**WAVE_1_SURVEY_FILES, **WAVE_2_SURVEY_FILES}

DEVICES = ["Mobile", "PC", "HMD"]
DEVICE_PAIRS = [("Mobile", "PC"), ("Mobile", "HMD"), ("PC", "HMD")]
DEVICE_COLORS = {"Mobile": "#1976D2", "PC": "#455A64", "HMD": "#C2185B"}

CONSTRUCT_ORDER = [
    "Presence",
    "Visual Fidelity",
    "Usability",
    "Spatial Cognition",
    "Visual Comfort",
    "Overall Preference",
]

QUESTION_CONSTRUCTS = {
    "Q01": "Presence",
    "Q02": "Presence",
    "Q03": "Visual Fidelity",
    "Q04": "Visual Fidelity",
    "Q05": "Usability",
    "Q06": "Usability",
    "Q07": "Spatial Cognition",
    "Q08": "Spatial Cognition",
    "Q09": "Visual Comfort",
    "Q10": "Overall Preference",
}

PERCEPTUAL_ITEMS = {
    "Q01",
    "Q02",
    "Q03",
    "Q04",
    "Q07",
    "Q08",
}

ERGONOMIC_ITEMS = {
    "Q05",
    "Q06",
    "Q09",
}

BINARY_SURVEY_PAIRS = {
    "E01": ("Lumion", "Unity"),
    "E02": ("Lumion", "Unity"),
    "E03": ("Mobile", "HMD"),
    "E04": ("Mobile", "HMD"),
    "E05": ("Panorama HMD", "Interactive PC"),
    "E06": ("PC", "HMD"),
    "S1.3": ("Lumion", "Unity"),
    "S1.4": ("Lumion", "Unity"),
    "S1.5": ("Lumion", "Unity"),
    "S2.3": ("Panorama", "Interactive"),
    "S2.4": ("Panorama", "Interactive"),
    "S2.5": ("Panorama", "Interactive"),
    "S3.3": ("Standard", "Layered"),
    "S3.4": ("Standard", "Layered"),
    "S3.5": ("Standard", "Layered"),
}

SUBGROUP_SPECS = [
    ("vr_exposure", "naive", "exposed"),
    ("gender", "male", "female"),
]