import numpy as np
import pandas as pd


def build_rich_tabular(rows: pd.DataFrame) -> pd.DataFrame:
    df = pd.DataFrame(index=rows.index)
    for c in [
        "Type", "Age", "Breed1", "Breed2", "Gender", "Color1", "Color2", "Color3",
        "MaturitySize", "FurLength", "Vaccinated", "Dewormed", "Sterilized",
        "Health", "Quantity", "Fee", "State", "VideoAmt", "PhotoAmt",
    ]:
        df[c] = pd.to_numeric(rows[c], errors="coerce").fillna(0.0).astype(np.float32)

    desc = rows["Description"].fillna("").astype(str)
    name = rows["Name"].fillna("").astype(str).str.strip()
    dl = desc.str.lower()
    nl = name.str.lower()

    df["age_log"] = np.log1p(np.maximum(df["Age"], 0.0))
    df["fee_log"] = np.log1p(np.maximum(df["Fee"], 0.0))
    df["is_free"] = (df["Fee"] == 0).astype(np.float32)
    df["fee_per_pet"] = df["Fee"] / np.maximum(df["Quantity"], 1.0)
    df["photos_per_pet"] = df["PhotoAmt"] / np.maximum(df["Quantity"], 1.0)
    df["has_photo"] = (df["PhotoAmt"] > 0).astype(np.float32)
    df["has_video"] = (df["VideoAmt"] > 0).astype(np.float32)
    df["is_cat"] = (df["Type"] == 2).astype(np.float32)
    df["is_kitten"] = ((df["Type"] == 2) & (df["Age"] <= 4)).astype(np.float32)
    df["is_puppy"] = ((df["Type"] == 1) & (df["Age"] <= 4)).astype(np.float32)
    df["is_young"] = (df["Age"] <= 6).astype(np.float32)
    df["is_adult"] = ((df["Age"] >= 12) & (df["Age"] < 60)).astype(np.float32)
    df["is_senior"] = (df["Age"] >= 60).astype(np.float32)
    df["is_litter"] = (df["Quantity"] > 1).astype(np.float32)
    df["cat_x_age"] = df["is_cat"] * df["age_log"]
    df["is_mixed_breed"] = ((df["Breed1"] == 307) | (df["Breed2"] > 0)).astype(np.float32)
    df["is_purebred"] = ((df["Breed1"] != 307) & (df["Breed1"] != 266) & (df["Breed2"] == 0)).astype(np.float32)
    df["is_dsh_cat"] = (df["Breed1"] == 266).astype(np.float32)
    df["care_done"] = ((df["Vaccinated"] == 1).astype(int) + (df["Dewormed"] == 1).astype(int) + (df["Sterilized"] == 1).astype(int)).astype(np.float32)
    df["care_not_done"] = ((df["Vaccinated"] == 2).astype(int) + (df["Dewormed"] == 2).astype(int) + (df["Sterilized"] == 2).astype(int)).astype(np.float32)
    df["care_unknown"] = ((df["Vaccinated"] == 3).astype(int) + (df["Dewormed"] == 3).astype(int) + (df["Sterilized"] == 3).astype(int)).astype(np.float32)
    df["num_colors"] = ((df["Color1"] > 0).astype(int) + (df["Color2"] > 0).astype(int) + (df["Color3"] > 0).astype(int)).astype(np.float32)
    df["is_black"] = (df["Color1"] == 1).astype(np.float32)
    df["breed_x_state"] = df["Breed1"] * 1000 + df["State"] % 1000
    df["type_x_gender_x_ster"] = df["Type"] * 16 + df["Gender"] * 4 + df["Sterilized"]

    # Rich description & name linguistics (EN + Bahasa Melayu + Manglish)
    df["desc_len"] = desc.str.len().astype(np.float32)
    df["desc_log_len"] = np.log1p(df["desc_len"])
    df["desc_words"] = desc.str.split().str.len().astype(np.float32)
    df["desc_excl"] = desc.str.count("!").astype(np.float32)
    df["desc_digits"] = desc.str.count(r"\d").astype(np.float32)
    df["desc_upper_ratio"] = (desc.str.count(r"[A-Z]") / np.maximum(df["desc_len"], 1.0)).astype(np.float32)
    df["has_name"] = (name.str.len() > 0).astype(np.float32)
    df["name_len"] = name.str.len().astype(np.float32)
    df["name_generic"] = nl.isin(["", "no name", "noname", "puppy", "puppies", "kitten", "kittens", "baby", "cat", "dog", "unnamed", "boy", "girl"]).astype(np.float32)
    df["has_contact"] = dl.str.contains(r"(?:whatsapp|sms|call|contact|01\d|hp|tel|pm me|email|@)", regex=True).astype(np.float32)
    df["has_malay"] = dl.str.contains(r"\b(?:kucing|anjing|anak|comel|bela|rumah|makan|sakit|tolong|cari|tuan|untuk|yang|dan|tidak|sudah|belum|percuma|bantu|selamat)\b", regex=True).astype(np.float32)
    df["has_urgent"] = dl.str.contains(r"\b(?:urgent|asap|emergency|immediately|please help|pls help|desperate|euthan|shelter full|pound|stray)\b", regex=True).astype(np.float32)
    df["has_medical"] = dl.str.contains(r"\b(?:injur|sick|blind|deaf|mange|fungus|parvo|fiv|felv|limp|surgery|vet|treat|disabled|amput|skin|wound)\b", regex=True).astype(np.float32)
    df["has_foster"] = dl.str.contains(r"\b(?:foster|boarding|temporary|adopt|rehome|forever home|loving home|good home)\b", regex=True).astype(np.float32)
    df["has_friendly"] = dl.str.contains(r"\b(?:friendly|playful|sweet|gentle|affectionate|active|cute|adorable|manja|comel|loving|calm|toilet|litter trained)\b", regex=True).astype(np.float32)
    df["has_cond_req"] = dl.str.contains(r"\b(?:indoors? only|spay|neuter|contract|home visit|adoption fee|must be|serious adopter|no cage|chained)\b", regex=True).astype(np.float32)
    return df




def corrected_listing_features(rows):
    """Offline schema only. A single named breed does not establish pedigree."""
    df = build_rich_tabular(rows)
    primary, secondary = df.Breed1, df.Breed2
    repeated = primary.eq(secondary) & primary.gt(0)
    second = secondary.gt(0) & ~repeated
    domestic = primary.isin([264,265,266])
    df["is_mixed_breed"] = (primary.eq(307) | secondary.eq(307) | (primary.gt(0) & second)).astype("f")
    df = df.drop(columns="is_purebred")
    df["single_named_breed"] = (primary.gt(0) & ~domestic & ~primary.eq(307) & ~second).astype("f")
    df["domestic_cat"] = (df.Type.eq(2) & domestic).astype("f")
    df["breed_repeated"] = repeated.astype("f")
    df["breed_unknown"] = primary.eq(0).astype("f")
    df["Breed2"] = secondary.mask(repeated,0)
    text = rows.Description.fillna("").str.lower()
    df["has_contact"] = text.str.contains(
        r"\b(?:whatsapp|sms|call|contact|hp|tel(?:ephone)?|pm me|email)\b|@|(?<!\d)01\d[- .]?\d{3}[- .]?\d{4,5}\b").astype("f")
    df["has_medical"] = text.str.contains(
        r"\b(?:injur(?:y|ies|ed)|sick|blind|deaf|mange|fungus|parvo|fiv|felv|limp(?:ing)?|surgery|vet|treat(?:ed|ment)?|disabled|amputat(?:ed|ion)|skin|wounds?)\b").astype("f")
    return df
