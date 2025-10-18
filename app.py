import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# -------------------- PAGE CONFIG --------------------
st.set_page_config(
    page_title="Lulu Insights Dashboard (Matplotlib)",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# -------------------- DATA HELPERS --------------------
@st.cache_data(show_spinner=False)
def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = (
        df.columns.str.strip()
        .str.lower()
        .str.replace(" ", "_")
        .str.replace("-", "_")
    )
    return df

@st.cache_data(show_spinner=False)
def to_csv_download(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8")

DATA_PATH = "lulu_all_combined_dataset.csv"

# --- LOAD DATA ---
try:
    df = load_data(DATA_PATH)
except Exception as e:
    st.error(f"Failed to load dataset at {DATA_PATH}: {e}")
    st.stop()

# -------------------- COLUMN GUESSES --------------------
def first_existing(cols):
    for c in cols:
        if c and c in df.columns:
            return c
    return None

def first_numeric_matching(candidates):
    for c in df.columns:
        cl = c.lower()
        if any(tok in cl for tok in candidates):
            if pd.api.types.is_numeric_dtype(df[c]):
                return c
    return None

def nonempty_series(s: pd.Series) -> bool:
    try:
        return s is not None and not s.dropna().empty
    except Exception:
        return False

def counts_df(series: pd.Series, top: int | None = None):
    if series is None:
        return None
    try:
        s = series.dropna().astype(str)
    except Exception:
        return None
    if s.empty:
        return None
    vc = s.value_counts()
    if top:
        vc = vc.head(top)
    out = vc.reset_index()
    out.columns = ["label", "count"]
    return out

# Core categorical candidates
seg_col = first_existing(["business_segment", "customer_customer_segment", "segment"])
cat_col = first_existing(["product_category", "transaction_category", "category"])
brand_col = first_existing(["product_brand", "brand"])
tier_col = first_existing(["customer_loyalty_tier", "loyalty_tier", "tier"])
gender_col = first_existing(["customer_gender", "gender"])

# IDs
cust_id_col = first_existing(["customer_customer_id", "customer_id"])
prod_id_col = first_existing(["product_product_id", "product_id"])

# Numeric revenue/amount/price
revenue_col = first_numeric_matching(
    ["revenue", "amount", "sales", "total", "price", "net", "gross", "line"]
) or first_existing(["customer_total_spent"])
qty_col = first_numeric_matching(["qty", "quantity", "units", "unit", "sold"])

# -------------------- STYLES --------------------
st.markdown(
    """
    <style>
        .kpi {
            background: #000000;
            border: 1px solid #222;
            padding: 16px;
            border-radius: 16px;
            box-shadow: 0 2px 10px rgba(0,0,0,.30);
            color: #ffffff;
        }
        .kpi h2 { color: #ffffff !important; }
        .smallcaps { letter-spacing: 0.08em; text-transform: uppercase; font-size: 0.78rem; color: #cccccc; }
        .insight { margin-top: 8px; line-height: 1.4; }
        .insight b { color: #111; }
    </style>
    """,
    unsafe_allow_html=True,
)

# -------------------- SIDEBAR FILTERS --------------------
st.sidebar.title("🔎 Filters")
st.sidebar.caption("Filters apply to all charts and KPIs.")

def unique_vals(col):
    if col and col in df.columns:
        return sorted([x for x in df[col].dropna().unique()])
    return []

seg_sel = st.sidebar.multiselect("Segment", unique_vals(seg_col)) if seg_col else []
cat_sel = st.sidebar.multiselect("Category", unique_vals(cat_col)) if cat_col else []
brand_sel = st.sidebar.multiselect("Brand", unique_vals(brand_col)) if brand_col else []
tier_sel = st.sidebar.multiselect("Loyalty Tier", unique_vals(tier_col)) if tier_col else []
gender_sel = st.sidebar.multiselect("Gender", unique_vals(gender_col)) if gender_col else []

filt = df.copy()
if seg_col and seg_sel:
    filt = filt[filt[seg_col].isin(seg_sel)]
if cat_col and cat_sel:
    filt = filt[filt[cat_col].isin(cat_sel)]
if brand_col and brand_sel:
    filt = filt[filt[brand_col].isin(brand_sel)]
if tier_col and tier_sel:
    filt = filt[filt[tier_col].isin(tier_sel)]
if gender_col and gender_sel:
    filt = filt[filt[gender_col].isin(gender_sel)]

# -------------------- HEADER & KPIs --------------------
st.title("📊 Lulu Insights Dashboard (Matplotlib)")
st.caption("Unified view from transactions, business insights, customer and product masters.")

c1, c2, c3, c4 = st.columns(4)
with c1:
    n_rows = len(filt)
    st.markdown(
        f'<div class="kpi"><div class="smallcaps">Rows (after filters)</div>'
        f'<h2 style="margin:4px 0;">{n_rows:,}</h2></div>',
        unsafe_allow_html=True,
    )
with c2:
    unique_customers = filt[cust_id_col].nunique() if cust_id_col else 0
    st.markdown(
        f'<div class="kpi"><div class="smallcaps">Unique Customers</div>'
        f'<h2 style="margin:4px 0;">{unique_customers:,}</h2></div>',
        unsafe_allow_html=True,
    )
with c3:
    unique_products = filt[prod_id_col].nunique() if prod_id_col else 0
    st.markdown(
        f'<div class="kpi"><div class="smallcaps">Unique Products</div>'
        f'<h2 style="margin:4px 0;">{unique_products:,}</h2></div>',
        unsafe_allow_html=True,
    )
with c4:
    total_revenue = (
        float(filt[revenue_col].sum()) if revenue_col and pd.api.types.is_numeric_dtype(filt[revenue_col]) else 0.0
    )
    st.markdown(
        f'<div class="kpi"><div class="smallcaps">{("Total Revenue" if revenue_col else "Total Spend (fallback)")}</div>'
        f'<h2 style="margin:4px 0;">{total_revenue:,.2f}</h2></div>',
        unsafe_allow_html=True,
    )

st.markdown("---")

# -------------------- INSIGHT RENDERING --------------------
def render_insight(insight: str, rec: str):
    st.markdown(f"📌 **Business Insight:** {insight}")
    st.markdown(f"📌 **Recommendation:** {rec}")

# -------------------- TABS --------------------
tab1, tab2, tab3, tab4 = st.tabs(["📈 Overview", "🧑‍🤝‍🧑 Customers", "📦 Products", "🧠 Insight Cards"])

# -------------------- OVERVIEW TAB --------------------
with tab1:
    left, right = st.columns([2, 1])

    # 1) Category bar (horizontal)
    if cat_col and cat_col in filt.columns and nonempty_series(filt[cat_col]):
        cat_counts = counts_df(filt[cat_col])
        if cat_counts is not None and not cat_counts.empty:
            fig, ax = plt.subplots(figsize=(8, 6))
            ax.barh(cat_counts["label"], cat_counts["count"])
            ax.set_xlabel("Count")
            ax.set_ylabel("Category")
            ax.set_title("Records by Category")
            left.pyplot(fig, use_container_width=True)

            top_cat = cat_counts.iloc[0]["label"]
            insight = f"‘{top_cat}’ has the highest record share, indicating stronger assortment or demand visibility."
            rec = f"Deepen inventory and promo focus on ‘{top_cat}’; test cross-sells with the next top categories."
            left.markdown("")
            render_insight(insight, rec)
        else:
            left.info("No category data after filters.")
    else:
        left.info("No category column or no values to plot.")

    # 2) Segment pie
    if seg_col and seg_col in filt.columns and nonempty_series(filt[seg_col]):
        seg_counts = counts_df(filt[seg_col])
        if seg_counts is not None and not seg_counts.empty:
            fig2, ax2 = plt.subplots(figsize=(6, 6))
            ax2.pie(seg_counts["count"].values, labels=seg_counts["label"].values, autopct="%1.1f%%", startangle=90)
            ax2.set_title("Records by Segment")
            right.pyplot(fig2, use_container_width=True)

            dom_seg = seg_counts.iloc[0]["label"]
            insight = f"‘{dom_seg}’ segment dominates record mix—likely a key audience."
            rec = f"Personalize offers for ‘{dom_seg}’ while designing win-back nudges for smaller segments."
            right.markdown("")
            render_insight(insight, rec)
        else:
            right.info("No segment data after filters.")
    else:
        right.info("No segment column or no values to plot.")

    st.markdown("---")

    # 3) Heatmap: Category vs Segment (counts)
    if cat_col and seg_col and nonempty_series(filt[cat_col]) and nonempty_series(filt[seg_col]):
        pivot = pd.crosstab(filt[cat_col].astype(str), filt[seg_col].astype(str))
        # limit size for readability
        pivot = pivot.sort_values(pivot.columns.tolist(), ascending=False).head(12)
        fig_hm, ax_hm = plt.subplots(figsize=(9, 6))
        im = ax_hm.imshow(pivot.values, aspect='auto')
        ax_hm.set_xticks(np.arange(len(pivot.columns)))
        ax_hm.set_yticks(np.arange(len(pivot.index)))
        ax_hm.set_xticklabels(pivot.columns, rotation=30, ha="right")
        ax_hm.set_yticklabels(pivot.index)
        ax_hm.set_title("Heatmap: Category × Segment (Counts)")
        fig_hm.colorbar(im, ax=ax_hm, fraction=0.046, pad=0.04)
        st.pyplot(fig_hm, use_container_width=True)

        max_idx = np.unravel_index(np.argmax(pivot.values), pivot.values.shape)
        hot_cat = pivot.index[max_idx[0]]
        hot_seg = pivot.columns[max_idx[1]]
        insight = f"Strongest intersection is **{hot_cat} × {hot_seg}** — a prime combo for targeted campaigns."
        rec = f"Run bundled offers in {hot_cat} tailored to {hot_seg}; A/B test landing pages for this cohort."
        render_insight(insight, rec)
    else:
        st.info("Need both Category and Segment columns for the heatmap.")

    st.markdown("---")

    # 4) Bubble chart: Brand performance (Count vs Avg Price; size = Revenue/Count)
    if brand_col and nonempty_series(filt[brand_col]):
        bub = filt[[brand_col]].copy()
        if revenue_col and revenue_col in filt.columns and pd.api.types.is_numeric_dtype(filt[revenue_col]):
            bub[revenue_col] = pd.to_numeric(filt[revenue_col], errors="coerce")
        else:
            bub[revenue_col] = np.nan

        price_col = first_existing(["product_price", "price", "unit_price"])
        if price_col and price_col in filt.columns and pd.api.types.is_numeric_dtype(filt[price_col]):
            bub[price_col] = pd.to_numeric(filt[price_col], errors="coerce")
        else:
            price_col = None

        grp = bub.groupby(brand_col).agg(
            count=(brand_col, "size"),
            avg_price=(price_col, "mean") if price_col else (revenue_col, "mean"),
            total_rev=(revenue_col, "sum"),
        ).fillna(0)

        if not grp.empty:
            grp = grp.sort_values("total_rev", ascending=False).head(25)
            x = grp["count"].values
            y = grp["avg_price"].values
            s = (grp["total_rev"].values if "total_rev" in grp.columns else grp["count"].values) + 1e-9
            s_scaled = (s / (s.max() if s.max() > 0 else 1)) * 3000 + 50  # bubble sizes

            figb, axb = plt.subplots(figsize=(9, 5))
            sc = axb.scatter(x, y, s=s_scaled, alpha=0.6)
            for i, label in enumerate(grp.index):
                if i < 12:
                    axb.text(x[i], y[i], str(label), fontsize=8, ha="left", va="bottom")
            axb.set_xlabel("Units / Records (Brand Count)")
            axb.set_ylabel("Avg Price" if price_col else "Avg Amount")
            axb.set_title("Bubble: Brand Volume vs Avg Price (Size = Total Revenue)")
            st.pyplot(figb, use_container_width=True)

            top_brand = grp.index[0]
            insight = f"‘{top_brand}’ contributes the largest revenue bubble; volume & price positioning seem favorable."
            rec = f"Negotiate better terms & expand shelf space for ‘{top_brand}’; scale ads in regions where it under-indexes."
            render_insight(insight, rec)
        else:
            st.info("Not enough numeric data to render brand bubble chart.")
    else:
        st.info("No brand column detected for bubble chart.")

    st.markdown("### 🔍 Quick Peek (Filtered Data)")
    st.dataframe(filt.head(100), use_container_width=True, height=300)
    st.download_button(
        label="⬇️ Download Filtered CSV",
        data=to_csv_download(filt),
        file_name="lulu_filtered_view.csv",
        mime="text/csv",
    )

# -------------------- CUSTOMERS TAB --------------------
with tab2:
    cust_cols = [c for c in df.columns if c.startswith("customer_")]
    if cust_cols:
        cust = filt[cust_cols] if cust_cols else filt
        st.subheader("Customer Snapshot")
        st.dataframe(cust.head(200), use_container_width=True, height=320)

        # Loyalty distribution (bar)
        if tier_col and nonempty_series(filt[tier_col]):
            tier_counts = counts_df(filt[tier_col])
            if tier_counts is not None and not tier_counts.empty:
                fig3, ax3 = plt.subplots(figsize=(8, 4))
                ax3.bar(tier_counts["label"], tier_counts["count"])
                ax3.set_xlabel("Loyalty Tier")
                ax3.set_ylabel("Count")
                ax3.set_title("Loyalty Tier Distribution")
                ax3.tick_params(axis='x', rotation=15)
                st.pyplot(fig3, use_container_width=True)

                top_tier = tier_counts.iloc[0]["label"]
                insight = f"‘{top_tier}’ is the largest tier by members."
                rec = f"Introduce tier-upgrade incentives for lower tiers and exclusive bundles for ‘{top_tier}’ to grow ARPU."
                render_insight(insight, rec)

        # Spend by segment (bar)
        if revenue_col and seg_col and seg_col in filt.columns:
            tmp = filt[[seg_col, revenue_col]].dropna()
            if not tmp.empty and pd.api.types.is_numeric_dtype(tmp[revenue_col]):
                by_seg = tmp.groupby(seg_col, as_index=False)[revenue_col].sum().sort_values(revenue_col, ascending=False)
                fig4, ax4 = plt.subplots(figsize=(8, 4))
                ax4.bar(by_seg[seg_col].astype(str), by_seg[revenue_col].astype(float))
                ax4.set_xlabel("Segment")
                ax4.set_ylabel("Total Revenue")
                ax4.set_title("Total Revenue by Segment")
                ax4.tick_params(axis='x', rotation=20)
                st.pyplot(fig4, use_container_width=True)

                lead_seg = by_seg.iloc[0][seg_col]
                insight = f"‘{lead_seg}’ segment generates the highest revenue."
                rec = f"Double down on lifecycle campaigns for ‘{lead_seg}’ and design look-alike targeting to acquire similar users."
                render_insight(insight, rec)

        # Gender pie (if present)
        if gender_col and nonempty_series(filt[gender_col]):
            g_counts = counts_df(filt[gender_col])
            if g_counts is not None and not g_counts.empty:
                figg, axg = plt.subplots(figsize=(5, 5))
                axg.pie(g_counts["count"], labels=g_counts["label"], autopct="%1.1f%%", startangle=90)
                axg.set_title("Customer Gender Mix")
                st.pyplot(figg, use_container_width=True)

                dom_g = g_counts.iloc[0]["label"]
                insight = f"Customer base skews towards **{dom_g}**."
                rec = f"Tailor creatives and product recommendations to appeal more to {dom_g} preferences; test variant messaging for balance."
                render_insight(insight, rec)

        # Heatmap: Loyalty × Gender
        if tier_col and gender_col and nonempty_series(filt[tier_col]) and nonempty_series(filt[gender_col]):
            p2 = pd.crosstab(filt[tier_col].astype(str), filt[gender_col].astype(str))
            fig_hm2, ax_hm2 = plt.subplots(figsize=(7, 4))
            im2 = ax_hm2.imshow(p2.values, aspect='auto')
            ax_hm2.set_xticks(np.arange(len(p2.columns)))
            ax_hm2.set_yticks(np.arange(len(p2.index)))
            ax_hm2.set_xticklabels(p2.columns, rotation=0)
            ax_hm2.set_yticklabels(p2.index)
            ax_hm2.set_title("Heatmap: Loyalty Tier × Gender")
            fig_hm2.colorbar(im2, ax=ax_hm2, fraction=0.046, pad=0.04)
            st.pyplot(fig_hm2, use_container_width=True)

            max_idx = np.unravel_index(np.argmax(p2.values), p2.values.shape)
            hot_tier = p2.index[max_idx[0]]
            hot_g = p2.columns[max_idx[1]]
            insight = f"Highest concentration at **{hot_tier} × {hot_g}**."
            rec = f"Create tier-specific offers and referral programs that resonate with {hot_g} to lift CLV."
            render_insight(insight, rec)

    else:
        st.info("No customer columns detected.")

# -------------------- PRODUCTS TAB --------------------
with tab3:
    prod_cols = [c for c in df.columns if c.startswith("product_")]
    if prod_cols:
        prod = filt[prod_cols] if prod_cols else filt
        st.subheader("Product Snapshot")
        st.dataframe(prod.head(200), use_container_width=True, height=320)

        # Top brands (barh)
        if brand_col and nonempty_series(filt[brand_col]):
            top_brands = counts_df(filt[brand_col], top=15)
            if top_brands is not None and not top_brands.empty:
                fig5, ax5 = plt.subplots(figsize=(8, 6))
                ax5.barh(top_brands["label"], top_brands["count"])
                ax5.set_xlabel("Count")
                ax5.set_ylabel("Brand")
                ax5.set_title("Top Brands (by record count)")
                st.pyplot(fig5, use_container_width=True)

                b0 = top_brands.iloc[0]["label"]
                insight = f"‘{b0}’ has the highest penetration by count."
                rec = f"Feature ‘{b0}’ in hero slots and test price-elasticity to maximize contribution margin."
                render_insight(insight, rec)

        # Category mix (Top 10)
        if cat_col and nonempty_series(filt[cat_col]):
            top_cats = counts_df(filt[cat_col], top=10)
            if top_cats is not None and not top_cats.empty:
                fig6, ax6 = plt.subplots(figsize=(8, 4))
                ax6.bar(top_cats["label"], top_cats["count"])
                ax6.set_xlabel("Category")
                ax6.set_ylabel("Count")
                ax6.set_title("Category Mix (Top 10)")
                ax6.tick_params(axis='x', rotation=20)
                st.pyplot(fig6, use_container_width=True)

                c0 = top_cats.iloc[0]["label"]
                insight = f"‘{c0}’ leads category presence; tail categories may need curation."
                rec = f"Curate long-tail by pruning low performers; expand depth in ‘{c0}’ to capture demand."
                render_insight(insight, rec)

        # Bubble: Category revenue vs units (if both present)
        if cat_col and (revenue_col or qty_col):
            tmp = filt[[cat_col]].copy()
            if revenue_col and revenue_col in filt.columns:
                tmp["rev"] = pd.to_numeric(filt[revenue_col], errors="coerce")
            else:
                tmp["rev"] = np.nan
            if qty_col and qty_col in filt.columns:
                tmp["qty"] = pd.to_numeric(filt[qty_col], errors="coerce")
            else:
                tmp["qty"] = 1.0

            g = tmp.groupby(cat_col).agg(total_rev=("rev", "sum"), total_qty=("qty", "sum"), count=(cat_col, "size")).fillna(0)
            if not g.empty:
                g = g.sort_values("total_rev", ascending=False).head(20)
                x = g["total_qty"].values
                y = g["total_rev"].values
                s = (g["count"].values / (g["count"].max() if g["count"].max() > 0 else 1)) * 2500 + 50

                figc, axc = plt.subplots(figsize=(9, 5))
                axc.scatter(x, y, s=s, alpha=0.6)
                for i, label in enumerate(g.index):
                    if i < 12:
                        axc.text(x[i], y[i], str(label), fontsize=8, ha="left", va="bottom")
                axc.set_xlabel("Units (or Records)")
                axc.set_ylabel("Total Revenue")
                axc.set_title("Bubble: Category Units vs Revenue (Size = Record Count)")
                st.pyplot(figc, use_container_width=True)

                lead_cat = g.index[0]
                insight = f"‘{lead_cat}’ delivers top revenue at current unit mix."
                rec = f"Safeguard stock, spot vendor constraints, and bundle {lead_cat} with high-margin complements."
                render_insight(insight, rec)

    else:
        st.info("No product columns detected.")

# -------------------- INSIGHTS TAB (Tables) --------------------
with tab4:
    st.subheader("Insight Cards")
    tcols = [c for c in df.columns if c.startswith("transaction_")]
    bcols = [c for c in df.columns if c.startswith("business_")]
    if tcols:
        st.markdown("**Transaction Insights**")
        tshow = df[tcols].rename(columns=lambda c: c.replace("transaction_", ""))
        st.dataframe(tshow.head(100), use_container_width=True, height=280)
    if bcols:
        st.markdown("**Business Insights**")
        bshow = df[bcols].rename(columns=lambda c: c.replace("business_", ""))
        st.dataframe(bshow.head(100), use_container_width=True, height=280)
    if not tcols and not bcols:
        st.info("No insight columns detected.")

st.caption("Tip: Use the filters in the sidebar to slice the view. Export the filtered CSV from the Overview tab.")
