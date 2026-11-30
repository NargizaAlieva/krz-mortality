"""Add English names next to the original Russian (NSC) names in the Task 3 data and tables.

The NSC yearbooks publish territory and cause names in Russian; scripts 08-12 keep those names as join keys.
This script only ADDS English columns (territory_en, a_en/b_en, cause_class_en), so all other scripts keep
working. Run it last:  python scripts/15_add_english_names.py
"""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

RAYON = {
    "Айтматовский": "Aitmatov", "Ак-Суйский": "Ak-Suu", "Ак-Талинский": "Ak-Talaa", "Аксыйский": "Aksy",
    "Ала-Букинский": "Ala-Buka", "Алайский": "Alay", "Аламудунский": "Alamudun", "Араванский": "Aravan",
    "Ат-Башынский": "At-Bashy", "Базар-Коргонский": "Bazar-Korgon", "Бакай-Атинский": "Bakai-Ata",
    "Баткенский": "Batken", "Жайылский": "Jayil", "Жети-Огузский": "Jeti-Oguz", "Жумгальский": "Jumgal",
    "Иссык-Кульский": "Issyk-Kul", "Кадамжайский": "Kadamjay", "Кара-Кулжинский": "Kara-Kulja",
    "Кара-Сууский": "Kara-Suu", "Кеминский": "Kemin", "Кочкорский": "Kochkor", "Лейлекский": "Leilek",
    "Манасский": "Manas", "Московский": "Moskva", "Нарынский": "Naryn", "Ноокатский": "Nookat",
    "Ноокенский": "Nooken", "Панфиловский": "Panfilov", "Сокулукский": "Sokuluk", "Сузакский": "Suzak",
    "Таласский": "Talas", "Тогуз-Тороуский": "Toguz-Toro", "Токтогульский": "Toktogul", "Тонский": "Tong",
    "Тюпский": "Tup", "Узгенский": "Uzgen", "Чаткальский": "Chatkal", "Чон-Алайский": "Chong-Alay",
    "Чуйский": "Chui", "Ысык-Атинский": "Ysyk-Ata",
}
TOWN = {
    "Базар-Коргон": "Bazar-Korgon", "Балыкчы": "Balykchy", "Баткен": "Batken", "Кадамжай": "Kadamjay",
    "Кара-Куль": "Kara-Kul", "Каракол": "Karakol", "Кербен": "Kerben", "Кызыл-Кия": "Kyzyl-Kiya",
    "Майлуу-Суу": "Mailuu-Suu", "Манас": "Manas", "Нарын": "Naryn", "Раззаков": "Razzakov",
    "Сулюкта": "Sulukta", "Талас": "Talas", "Таш-Кумыр": "Tash-Kumyr", "Токмок": "Tokmok",
}
CAUSE = {
    "COVID-19": "COVID-19",
    "Всего умерших от всех причин": "All causes",
    "беременности, родов и послеродового периода": "Pregnancy, childbirth and the puerperium",
    "болезней кожи и подкожной клетчатки": "Diseases of the skin and subcutaneous tissue",
    "болезней костно-мышечной системы и соединительной ткани": "Diseases of the musculoskeletal system and connective tissue",
    "болезней крови, кроветворных органов и отдельных нарушений, вовлекающих иммунный механизм":
        "Diseases of the blood and blood-forming organs and certain immune disorders",
    "болезней мочеполовой системы": "Diseases of the genitourinary system",
    "болезней нервной системы": "Diseases of the nervous system",
    "болезней органов дыхания": "Diseases of the respiratory system",
    "болезней органов пищеварения": "Diseases of the digestive system",
    "болезней системы кровообращения": "Diseases of the circulatory system",
    "болезней уха и сосцевидного отростка": "Diseases of the ear and mastoid process",
    "болезней эндокринной системы, расстройства питания и нарушения обмена веществ":
        "Endocrine, nutritional and metabolic diseases",
    "врожденных аномалий (пороков развития), деформаций и хромосомных нарушений":
        "Congenital malformations, deformations and chromosomal abnormalities",
    "некоторых инфекционных и паразитарных болезней": "Certain infectious and parasitic diseases",
    "новообразований": "Neoplasms",
    "отдельных состояний, возникающих в перинатальном периоде": "Certain conditions originating in the perinatal period",
    "психических расстройств и расстройств поведения": "Mental and behavioural disorders",
    "симптомов, признаков и отклонений от норм, выявленных при клинических и лабораторных исследованиях, "
    "не классифицированных в других рубриках": "Symptoms, signs and abnormal findings, not elsewhere classified (ill-defined)",
    "травм, отравлений и некоторых других последствий воздействия внешних причин":
        "Injury, poisoning and other consequences of external causes",
}


def to_en(name):
    if not isinstance(name, str):
        return name
    s = name.strip()
    if s.endswith(" район"):
        return RAYON[s[:-6]] + " District"
    if s.startswith("г. "):
        return TOWN[s[3:]] + " (town)"
    return s  # oblasts / cities are already in English in these files


def insert_after(df, col, new, values):
    if new in df.columns:
        df = df.drop(columns=new)
    df.insert(df.columns.get_loc(col) + 1, new, values)
    return df


def main():
    jobs = [("data/clean/district_forecasts.csv", ["territory"]), ("data/clean/district_panel.csv", ["territory"]),
            ("data/clean/district_units.csv", ["territory"]), ("data/clean/yb_sdr_territory.csv", ["territory"]),
            ("data/clean/district_neighbours.csv", ["a", "b"]), ("tables/T3_01_district_sdr_periods.csv", ["territory"]),
            ("tables/T3_03_lisa_clusters.csv", ["territory"])]
    for rel, cols in jobs:
        p = ROOT / rel
        df = pd.read_csv(p)
        for c in cols:
            df = insert_after(df, c, f"{c}_en", df[c].map(to_en))
        df.to_csv(p, index=False)
        print("updated", rel)

    p = ROOT / "tables/T3_12_shap_rayon_values.csv"
    df = pd.read_csv(p, index_col=0)
    df.index.name = "territory"
    df = df.reset_index()
    df = insert_after(df, "territory", "territory_en", df["territory"].map(to_en))
    df.to_csv(p, index=False)
    print("updated", p.relative_to(ROOT))

    p = ROOT / "data/clean/yb_cause_rates_region.csv"
    df = pd.read_csv(p)
    missing = set(df.cause_class_ru) - set(CAUSE)
    assert not missing, missing
    df = insert_after(df, "cause_class_ru", "cause_class_en", df.cause_class_ru.map(CAUSE))
    df.to_csv(p, index=False)
    print("updated", p.relative_to(ROOT))


if __name__ == "__main__":
    main()
