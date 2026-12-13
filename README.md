# 🛒 Shopper Spectrum
**Customer Segmentation and Product Recommendations in E-Commerce**

RFM-based customer segmentation (KMeans) and an item-based collaborative-filtering product recommender, deployed as a Streamlit web app.

🔗 **Live app:** _add your Streamlit link here_ (e.g. `https://shopper-spectrum.streamlit.app`)

---

## 📌 Problem Statement
E-commerce businesses generate huge amounts of transaction data. This project analyses an online-retail dataset to
1. segment customers using **Recency, Frequency, Monetary (RFM)** analysis and clustering, and
2. recommend similar products using **item-based collaborative filtering**.

Business use cases: targeted marketing, personalized recommendations, identifying at-risk customers for retention, inventory planning.

---

## 🧰 Tech Stack
Python, Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn (StandardScaler, KMeans, DBSCAN, Agglomerative, cosine similarity), Joblib, Streamlit.

---

## 📁 Project Files
| File | Purpose |
|---|---|
| `Shopper_Spectrum_Complete.ipynb` | Full analysis: cleaning, EDA, RFM, clustering, recommender, testing |
| `app.py` | Streamlit web app (2 modules) |
| `kmeans_model.pkl` | Trained KMeans model (k=4) |
| `scaler.pkl` | StandardScaler fitted on log-transformed RFM |
| `cluster_labels.pkl` | Cluster number to segment name mapping |
| `similarity_df.pkl` | Product-to-product cosine similarity matrix |
| `requirements.txt` | Dependencies (versions match the saved models) |

---

## ▶️ Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py
```
Open http://localhost:8501

---

## 🔄 Methodology

### 1. Data Cleaning
| Step | Rows removed / effect |
|---|---|
| Raw data | 541,909 rows, 8 columns |
| Missing `CustomerID` | 135,080 rows |
| Cancelled invoices (`InvoiceNo` starts with `C`) | 8,905 more rows |
| Quantity <= 0 | 0 more (already removed with cancellations) |
| UnitPrice <= 0 | 40 more rows |
| Duplicates | 5,192 rows |
| **Clean data** | **392,692 rows (149,217 removed)** |

Extra steps: text cleaning of `Description`, `CustomerID` converted to int, new column `TotalPrice = Quantity x UnitPrice`.

### 2. RFM Features
- **Recency** = (last date in dataset + 1 day) - customer's last purchase date, in days
- **Frequency** = number of unique invoices per customer
- **Monetary** = total spend per customer
- Result: **4,338 customers**

### 3. Preprocessing for Clustering
RFM data is heavily skewed, so `log1p` was applied before `StandardScaler`.

| Feature | Skewness before | Skewness after log |
|---|---|---|
| Recency | 1.25 | -0.38 |
| Frequency | 12.07 | 1.21 |
| Monetary | 19.34 | 0.40 |

### 4. Choosing the Number of Clusters (k = 2 to 10)
| k | Inertia | Silhouette |
|---|---|---|
| 2 | 6484 | **0.433** |
| 3 | 4869 | 0.337 |
| **4** | **3939** | **0.338** |
| 5 | 3297 | 0.316 |
| 6 | 2856 | 0.312 |
| 7 | 2549 | 0.309 |
| 8 | 2336 | 0.303 |
| 9 | 2156 | 0.281 |
| 10 | 2006 | 0.277 |

Silhouette is highest at k=2, but two clusters only separate "good" from "bad" customers. The project needs **4 business segments**, k=4 has the same silhouette as k=3 and sits on the elbow, so **k=4** was chosen.

### 5. Algorithm Comparison
| Algorithm | Clusters | Noise points | Silhouette |
|---|---|---|---|
| **KMeans (k=4)** | 4 | 0 | **0.338** |
| Hierarchical (Ward, k=4) | 4 | 0 | 0.280 |
| DBSCAN (eps=0.5, min_samples=5) | 2 | 62 | 0.293 (noise excluded) |

**Why KMeans:** best silhouette, exactly 4 interpretable segments, every customer gets a cluster, and it supports `predict()` for new customers in the app. DBSCAN and Hierarchical have no `predict()`. DBSCAN also labelled 62 of the biggest spenders (avg spend 43,841) as noise.

### 6. Recommendation System
- Kept products bought by **at least 10 customers**: 2,855 of 3,866 products
- Built a binary **customer x product matrix**: 4,334 x 2,855 (only 2.13% filled)
- **Cosine similarity** between products (matrix transposed)
- Returns the top 5 most similar products

---

## 📊 Results

### Customer Segments
| Segment | Customers | Share | Avg Recency (days) | Avg Frequency | Avg Monetary |
|---|---|---|---|---|---|
| 🏆 High-Value | 713 | 16% | 12.2 | 13.8 | 8,088 |
| 🙂 Regular | 1,166 | 27% | 71.6 | 4.1 | 1,802 |
| 🛍️ Occasional | 837 | 19% | 17.7 | 2.2 | 557 |
| ⚠️ At-Risk | 1,622 | 37% | 181.5 | 1.3 | 341 |

Final model: inertia 3939, silhouette 0.338.

### Sample Recommendations
| Input product | Top recommendations (similarity) |
|---|---|
| GREEN VINTAGE SPOT BEAKER | PINK VINTAGE SPOT BEAKER (0.72), RED VINTAGE SPOT BEAKER (0.70), BLUE VINTAGE SPOT BEAKER (0.69), PINK POLKADOT CUP (0.26), RED RETROSPOT CUP (0.26) |
| WHITE HANGING HEART T-LIGHT HOLDER | RED HANGING HEART T-LIGHT HOLDER (0.54), CANDLEHOLDER PINK HANGING HEART (0.47), HEART OF WICKER LARGE (0.41), HEART OF WICKER SMALL (0.38), WOODEN PICTURE FRAME WHITE FINISH (0.36) |
| JUMBO BAG RED RETROSPOT | JUMBO BAG PINK POLKADOT (0.59), JUMBO BAG STRAWBERRY (0.55), JUMBO BAG APPLES (0.54), JUMBO BAG BAROQUE BLACK WHITE (0.51), JUMBO BAG VINTAGE DOILY (0.50) |
| PARTY BUNTING | SPOTTY BUNTING (0.47), TEA TIME PARTY BUNTING (0.38), REGENCY CAKESTAND 3 TIER (0.35), WHITE HANGING HEART T-LIGHT HOLDER (0.33), ASSORTED COLOUR BIRD ORNAMENT (0.30) |

---

## 🔍 Key Insights

### Data and Sales
1. **UK dominates:** about **89.8%** of all transactions come from the United Kingdom (16,646 invoices). Next are Germany (457), France (389) and EIRE (260).
2. **Strong festive-season growth:** monthly revenue rises from about 0.6 to 0.7 million in mid-year to **1.04 million in Oct** and a peak of **1.16 million in Nov 2023** (2,657 orders). Dec 2023 looks low only because the data ends on 9 Dec.
3. **Peak timing:** Friday is the busiest day (4,032 orders) and 12:00 is the busiest hour (3,130 orders), followed by 13:00 and 11:00.
4. **Top products by quantity:** PAPER CRAFT, LITTLE BIRDIE (80,995), MEDIUM CERAMIC TOP STORAGE JAR (77,916), WORLD WAR 2 GLIDERS (54,319), JUMBO BAG RED RETROSPOT (46,078), WHITE HANGING HEART T-LIGHT HOLDER (36,706).
5. **Top products by revenue:** PAPER CRAFT, LITTLE BIRDIE (168,470), REGENCY CAKESTAND 3 TIER (142,265), WHITE HANGING HEART T-LIGHT HOLDER (100,392). Quantity and revenue rankings differ, so best-sellers by volume are not always best by value.
6. **Spending is highly skewed:** median invoice is about 303, but the largest is 168,470. Median customer spends about 669, mean is 2,049, and the top customer spent 280,206. This is why a log transform was needed.

### Customers
7. **34.4% of customers (1,493) purchased only once.** Improving repeat purchases is the biggest growth lever.
8. **Median customer:** last purchase 51 days ago, 2 purchases, 669 total spend.
9. **High-Value customers are few but powerful:** only 16% of customers, yet each spends about 8,088 on average (roughly 24x an At-Risk customer) and buys 13.8 times.
10. **At-Risk is the largest segment (37%):** they have not bought for about 182 days on average and have mostly purchased once. This is the main target for win-back campaigns.
11. **Occasional customers are recent but light:** last purchase about 18 days ago, only 2.2 purchases. They are good candidates for frequency-building offers.

### Recommender
12. **Colour and size variants are the strongest matches** (similarity 0.5 to 0.7), for example the Vintage Spot Beaker colours and Jumbo Bag designs.
13. **Cross-category links exist:** PARTY BUNTING is also linked with REGENCY CAKESTAND and WHITE HANGING HEART T-LIGHT HOLDER, which is useful for cross-selling and bundles.
14. **The data is very sparse:** only 2.13% of customer-product cells are filled, so a minimum-popularity filter (10 customers) was used to keep similarities reliable.

---

## 💡 Business Recommendations
| Segment | Suggested action |
|---|---|
| 🏆 High-Value | VIP offers, early access, loyalty rewards |
| 🙂 Regular | Upsell and cross-sell using recommendations |
| 🛍️ Occasional | Reminders and seasonal offers to raise frequency |
| ⚠️ At-Risk | Win-back campaigns: discounts, "we miss you" emails |

Also: stock up and run campaigns from September to November, schedule promotions around Friday and midday, and use product recommendations on product pages and in the cart for bundles.

---

## 📱 Streamlit App
**1. Customer Segmentation:** enter Recency (days), Frequency (purchases) and Monetary (total spend), click **Predict Segment**, and get the segment with a short description and a suggested action. Inputs go through the same `log1p` and `StandardScaler` as training before `kmeans.predict`.

**2. Product Recommendation:** type a product name, click **Get Recommendations**, and see 5 similar products with a match percentage. If the name is not found, the app suggests products whose names contain the typed text.

---

## ⚠️ Limitations
- Silhouette of 0.338 shows moderate separation: segments overlap somewhat, which is normal for real customer data.
- `POSTAGE` and `MANUAL` are service entries, not real products, and can appear in the similarity matrix.
- Cold start: products bought by fewer than 10 customers are not in the recommender, and a brand-new customer or product has no history.
- Only one year of data, so seasonality is based on a single cycle.
- Cluster numbers can change if the notebook is re-run, so always keep `kmeans_model.pkl`, `scaler.pkl` and `cluster_labels.pkl` together from the same run.

## 🚀 Future Work
Hybrid recommender (content + collaborative), time-aware RFM, customer lifetime value prediction, exclusion of service items, and A/B testing of campaigns per segment.

---

## 📂 Dataset
Online Retail transactions (Dec 2022 to Dec 2023): InvoiceNo, StockCode, Description, Quantity, InvoiceDate, UnitPrice, CustomerID, Country. The raw CSV is not included in this repository because of its size.