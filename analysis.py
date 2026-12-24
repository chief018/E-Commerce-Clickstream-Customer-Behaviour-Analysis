from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parent
DATA = BASE / "Data"
CHARTS = BASE / "outputs" / "charts"
REPORTS = BASE / "outputs" / "reports"
files = [p for p in DATA.iterdir() if p.is_file() and p.suffix.lower() == ".csv"] if DATA.exists() else []
if len(files) != 1:
    raise FileNotFoundError("Place exactly one CSV file in the Data folder.")
CHARTS.mkdir(parents=True, exist_ok=True)
REPORTS.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(files[0], sep=None, engine="python")
original_columns = df.columns.tolist()
required = {"year", "month", "day", "order", "country", "session ID", "page 1 (main category)", "page 2 (clothing model)", "colour", "location", "model photography", "price", "price 2", "page"}
missing = required - set(df.columns)
if missing:
    raise ValueError(f"Missing required columns: {', '.join(sorted(missing))}")

maps = {
    "Category": ("page 1 (main category)", {1: "Trousers", 2: "Skirts", 3: "Blouses", 4: "Sale"}),
    "Country": ("country", {1: "Australia", 2: "Austria", 3: "Belgium", 4: "British Virgin Islands", 5: "Cayman Islands", 6: "Christmas Island", 7: "Croatia", 8: "Cyprus", 9: "Czech Republic", 10: "Denmark", 11: "Estonia", 12: "Unidentified", 13: "Faroe Islands", 14: "Finland", 15: "France", 16: "Germany", 17: "Greece", 18: "Hungary", 19: "Iceland", 20: "India", 21: "Ireland", 22: "Italy", 23: "Latvia", 24: "Lithuania", 25: "Luxembourg", 26: "Mexico", 27: "Netherlands", 28: "Norway", 29: "Poland", 30: "Portugal", 31: "Romania", 32: "Russia", 33: "San Marino", 34: "Slovakia", 35: "Slovenia", 36: "Spain", 37: "Sweden", 38: "Switzerland", 39: "Ukraine", 40: "United Arab Emirates", 41: "United Kingdom", 42: "USA", 43: "Domain .biz", 44: "Domain .com", 45: "Domain .int", 46: "Domain .net", 47: "Domain .org"}),
    "Colour": ("colour", {1: "Beige", 2: "Black", 3: "Blue", 4: "Brown", 5: "Burgundy", 6: "Gray", 7: "Green", 8: "Navy blue", 9: "Multicolour", 10: "Olive", 11: "Pink", 12: "Red", 13: "Violet", 14: "White"}),
    "Photo Position": ("location", {1: "Top left", 2: "Top middle", 3: "Top right", 4: "Bottom left", 5: "Bottom middle", 6: "Bottom right"}),
    "Photography": ("model photography", {1: "En face", 2: "Profile"}),
    "Price Group": ("price 2", {1: "Above category average", 2: "Not above category average"})
}
for name, (column, mapping) in maps.items():
    df[name] = df[column].map(mapping).fillna("Unknown")
df["Date"] = pd.to_datetime(df[["year", "month", "day"]], errors="coerce")

def save_bar(values, title, xlabel, ylabel, filename, horizontal=False):
    values = values.sort_values(ascending=horizontal)
    plt.figure(figsize=(9, 5))
    if horizontal:
        plt.barh(values.index.astype(str), values.values)
    else:
        plt.bar(values.index.astype(str), values.values)
        plt.xticks(rotation=20, ha="right")
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.tight_layout()
    plt.savefig(CHARTS / filename, dpi=300, bbox_inches="tight")
    plt.close()

def save_heatmap(table, title, filename, xlabel, ylabel):
    fig, ax = plt.subplots(figsize=(9, 5))
    image = ax.imshow(table.values, aspect="auto", cmap="Blues")
    ax.set_xticks(range(len(table.columns)), table.columns.astype(str), rotation=20, ha="right")
    ax.set_yticks(range(len(table.index)), table.index.astype(str))
    ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
    fig.colorbar(image, ax=ax, label="Value")
    fig.tight_layout()
    fig.savefig(CHARTS / filename, dpi=300, bbox_inches="tight")
    plt.close(fig)

def frequency(column, label):
    result = df[column].value_counts().rename_axis(label).to_frame("Interactions")
    result["Share (%)"] = (result["Interactions"] / len(df) * 100).round(2)
    return result

def iqr_bounds(values):
    q1, q3 = values.quantile([0.25, 0.75])
    spread = q3 - q1
    return q1 - 1.5 * spread, q3 + 1.5 * spread

print(f"\nDATASET: {files[0].name} | RECORDS: {len(df):,} | COLUMNS: {len(original_columns)}")
quality = pd.DataFrame({"Data Type": df[original_columns].dtypes.astype(str), "Missing Values": df[original_columns].isna().sum(), "Unique Values": df[original_columns].nunique()})
print("\nDATA QUALITY\n", quality.to_string(), sep="")
print(f"Duplicate records: {df.duplicated().sum():,} | Invalid dates: {df['Date'].isna().sum():,}")
quality.to_csv(REPORTS / "data_quality.csv")
numeric = df[["order", "price"]].describe().round(2)
print("\nNUMERICAL SUMMARY\n", numeric.to_string(), sep="")
numeric.to_csv(REPORTS / "numerical_summary.csv")

category = df.groupby("Category").agg(Interactions=("Category", "size"), Sessions=("session ID", "nunique"), Products=("page 2 (clothing model)", "nunique"), Average_Price_USD=("price", "mean")).sort_values("Interactions", ascending=False)
category["Share (%)"] = (category["Interactions"] / len(df) * 100).round(2)
category["Average_Price_USD"] = category["Average_Price_USD"].round(2)
print("\nPRODUCT CATEGORY ATTENTION\n", category.to_string(), sep="")
category.to_csv(REPORTS / "category_analysis.csv")
save_bar(category["Interactions"], "Product Category Attention", "Recorded interactions", "Category", "category_attention.png", True)

page = df.groupby("page").agg(Interactions=("page", "size"), Sessions=("session ID", "nunique")).sort_values("Interactions", ascending=False)
page["Share (%)"] = (page["Interactions"] / len(df) * 100).round(2)
print("\nWEBSITE PAGE ACTIVITY\n", page.to_string(), sep="")
page.to_csv(REPORTS / "page_analysis.csv")
save_bar(page["Interactions"], "Website Page Activity", "Page number", "Recorded interactions", "page_activity.png")

country_data = df[df["country"].between(1, 42) & (df["country"] != 12)]
country = country_data.groupby("Country").agg(Interactions=("Country", "size"), Sessions=("session ID", "nunique")).sort_values("Sessions", ascending=False)
country["Interaction Share (%)"] = (country["Interactions"] / len(df) * 100).round(2)
print("\nTOP 10 COUNTRIES BY SESSIONS\n", country.head(10).to_string(), sep="")
country.to_csv(REPORTS / "country_activity.csv")
save_bar(country.head(10)["Sessions"], "Top 10 Countries by Unique Sessions", "Unique sessions", "Country", "country_activity.png", True)
origins = df[~df["country"].between(1, 42) | (df["country"] == 12)]["Country"].value_counts()
origins.rename("Interactions").to_csv(REPORTS / "other_origins.csv")

for column, filename in [("Photo Position", "photo_position.csv"), ("Colour", "colour_activity.csv"), ("Photography", "photography_activity.csv"), ("Price Group", "price_group_activity.csv")]:
    result = frequency(column, column)
    print(f"\n{column.upper()} FREQUENCY\n", result.to_string(), sep="")
    result.to_csv(REPORTS / filename)
    if column == "Photo Position":
        save_bar(result["Interactions"], "Interactions by Product Photo Position", "Recorded interactions", "Photo position", "photo_position.png", True)

products = df.groupby(["Category", "page 2 (clothing model)"], as_index=False).agg(Price_USD=("price", "first"), Price_Group=("Price Group", "first"), Clicks=("session ID", "size"), Sessions=("session ID", "nunique"))
products.to_csv(REPORTS / "product_engagement.csv", index=False)
price_group = products.groupby("Price_Group").agg(Products=("page 2 (clothing model)", "count"), Average_Price_USD=("Price_USD", "mean"), Average_Sessions=("Sessions", "mean"), Median_Sessions=("Sessions", "median"), Total_Clicks=("Clicks", "sum")).round(2)
print("\nPRICE GROUP VS PRODUCT ENGAGEMENT\n", price_group.to_string(), sep="")
price_group.to_csv(REPORTS / "price_group_engagement.csv")
price_rho = products["Price_USD"].corr(products["Sessions"], method="spearman")
category_rho = pd.Series({name: group["Price_USD"].corr(group["Sessions"], method="spearman") for name, group in products.groupby("Category")}, name="Spearman correlation")
print(f"\nPRICE VS PRODUCT ENGAGEMENT SPEARMAN CORRELATION: {price_rho:.3f}\n", category_rho.round(3).to_string(), sep="")
category_rho.to_csv(REPORTS / "price_category_correlations.csv")

plt.figure(figsize=(9, 5))
for name, group in products.groupby("Category"):
    plt.scatter(group["Price_USD"], group["Sessions"], alpha=0.7, label=name)
plt.title("Product Price vs Unique Sessions")
plt.xlabel("Product price (USD)")
plt.ylabel("Unique sessions per product")
plt.legend(title="Category")
plt.tight_layout()
plt.savefig(CHARTS / "price_vs_engagement.png", dpi=300, bbox_inches="tight")
plt.close()
save_bar(price_group["Average_Sessions"], "Average Product Sessions by Price Group", "Price group", "Average sessions", "price_group_engagement.png")

category_page = pd.crosstab(df["Category"], df["page"])
category_page.to_csv(REPORTS / "category_by_page.csv")
save_heatmap(category_page, "Category Activity Across Website Pages", "category_by_page.png", "Website page", "Category")
pd.crosstab(df["Category"], df["Price Group"], normalize="index").mul(100).round(2).to_csv(REPORTS / "category_by_price_group.csv")

sessions = df.groupby("session ID").agg(Clicks=("order", "size"), Unique_Products=("page 2 (clothing model)", "nunique"), Unique_Categories=("Category", "nunique"), Country=("Country", "first"), Date=("Date", "first"))
sessions["Repeated_Product_Interactions"] = sessions["Clicks"] - sessions["Unique_Products"]
print("\nSESSION BEHAVIOUR\n", sessions[["Clicks", "Unique_Products", "Unique_Categories", "Repeated_Product_Interactions"]].describe().round(2).to_string(), sep="")
print(f"Sessions with repeated product interactions: {(sessions['Repeated_Product_Interactions'] > 0).sum():,}")
sessions.to_csv(REPORTS / "session_analysis.csv")
session_corr = sessions[["Clicks", "Unique_Products", "Unique_Categories", "Repeated_Product_Interactions"]].corr(method="spearman")
session_corr.to_csv(REPORTS / "session_correlations.csv")
save_heatmap(session_corr, "Session Engagement Correlations", "session_correlations.png", "Engagement measure", "Engagement measure")

plt.figure(figsize=(8, 5))
plt.hist(sessions["Clicks"], bins=30, edgecolor="black")
plt.title("Clicks per Customer Session")
plt.xlabel("Recorded clicks")
plt.ylabel("Number of sessions")
plt.tight_layout()
plt.savefig(CHARTS / "session_activity.png", dpi=300, bbox_inches="tight")
plt.close()
daily = df.groupby("Date").size().sort_index()
daily.rename("Interactions").to_csv(REPORTS / "daily_activity.csv")
df.groupby("month").size().rename("Interactions").to_csv(REPORTS / "monthly_activity.csv")
plt.figure(figsize=(10, 5))
plt.plot(daily.index, daily.values)
plt.title("Daily Website Activity")
plt.xlabel("Date")
plt.ylabel("Recorded interactions")
plt.xticks(rotation=30)
plt.tight_layout()
plt.savefig(CHARTS / "daily_activity.png", dpi=300, bbox_inches="tight")
plt.close()

outlier_results = []
for label, values in [("Product price", products["Price_USD"]), ("Clicks per session", sessions["Clicks"]), ("Sessions per product", products["Sessions"])]:
    lower, upper = iqr_bounds(values)
    flagged = (values < lower) | (values > upper)
    outlier_results.append({"Variable": label, "Lower bound": round(lower, 2), "Upper bound": round(upper, 2), "Potential outliers": int(flagged.sum()), "Share (%)": round(flagged.mean() * 100, 2)})
outliers = pd.DataFrame(outlier_results)
print("\nOUTLIER ANALYSIS\n", outliers.to_string(index=False), sep="")
outliers.to_csv(REPORTS / "outlier_analysis.csv")
session_upper = iqr_bounds(sessions["Clicks"])[1]
sessions[sessions["Clicks"] > session_upper].sort_values("Clicks", ascending=False).to_csv(REPORTS / "unusual_sessions.csv")

for values, title, ylabel, filename in [(sessions["Clicks"], "Potential Outliers in Session Click Counts", "Clicks per session", "session_outliers.png"), (products["Price_USD"], "Product Price Distribution", "Price (USD)", "price_outliers.png")]:
    plt.figure(figsize=(8, 5))
    plt.boxplot(values)
    plt.title(title)
    plt.ylabel(ylabel)
    plt.tight_layout()
    plt.savefig(CHARTS / filename, dpi=300, bbox_inches="tight")
    plt.close()

top_country = country.index[0] if not country.empty else "Unavailable"
conversion_note = "Purchase conversion cannot be measured because the dataset has no purchase or conversion indicator. The order field is the click sequence within a session."
recommendations = [f"Test increased visibility for {category.index[0]}, the category with the most recorded interactions.", f"Review product discovery beyond page {page.index[0]}, which has the highest interaction volume.", f"Consider {top_country} for further engagement research; session activity does not prove sales demand.", "Use controlled pricing experiments; the observed association does not establish that price causes engagement.", "Review high-activity sessions and repeated product interactions to distinguish strong interest from navigation friction.", "Add purchase or conversion tracking to measure completed purchases and factors associated with conversion."]
summary = [f"Dataset: {files[0].name}", f"Records: {len(df):,}", f"Sessions: {df['session ID'].nunique():,}", f"Top category: {category.index[0]}", f"Most active page: {page.index[0]}", f"Top country by sessions: {top_country}", f"Price-session Spearman correlation: {price_rho:.3f}", conversion_note, "", "Business recommendations:", *[f"{i}. {text}" for i, text in enumerate(recommendations, 1)]]
(REPORTS / "business_summary.txt").write_text("\n".join(summary), encoding="utf-8")
print("\n" + "\n".join(summary))
print(f"\nANALYSIS COMPLETE\nCharts: {CHARTS}\nReports: {REPORTS}")
