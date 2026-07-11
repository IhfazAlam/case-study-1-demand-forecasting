# E-Commerce & Retail Machine Learning Portfolio

Applied machine learning case studies focused on the problems that matter most to
e-commerce and retail businesses: **what to stock, who's about to leave, and who your
most valuable customers are.**

Each project is built as a full, reproducible pipeline — from data generation/loading
through modeling to a plain-English business takeaway — using the same methodology I
apply to real client data.

## Case Studies

### 1. [Demand Forecasting](case-study-1-demand-forecasting/)
Reduced forecast error by **47%** vs. a naive baseline, translating to an estimated
**$16,000+/year** in avoided stockout/overstock costs.
`Python` `LightGBM` `Time Series` `Feature Engineering`

## A note on the data
All three projects use synthetically generated datasets, built with realistic, documented
generation logic (seeded and fully reproducible — see each notebook) that mirrors real
e-commerce transaction, customer, and sales patterns. This was a deliberate choice to keep
every project fully reproducible for anyone reviewing this repo, without relying on
inconsistent public dataset licensing. The same pipelines in each notebook apply directly
to a client's real data exports with no structural changes required.

## About
I'm a data scientist / ML specialist focused on classical ML for e-commerce and retail —
forecasting, churn prediction, LTV modeling, and recommendation systems. I work remotely
with US-based e-commerce and retail businesses.

**Get in touch:** nabilbusinees.info@gmail.com | http://ihfaz-alam.netlify.app/ | https://www.linkedin.com/in/ihfaz-alam-95258b345/

## Setup
```bash
git clone <this-repo-url>
cd ml-portfolio
pip install -r requirements.txt
jupyter notebook
```
Each case study folder is self-contained — open its notebook in `notebooks/` and run all
cells to reproduce the full analysis from scratch.
