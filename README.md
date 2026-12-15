# Incrementality Modeling for Privacy-Conscious Retail Media

**Team Retail Media 1A | Break Through Tech AI Studio, Fall 2026**
**Host:** Independent Industry Challenge, designed and advised by Annamalai Annamalai

We used uplift modeling on 1 million anonymized advertising records to find the people who visit *because of* an ad, not the people who would have visited anyway.

---

## 👥 Team Members

| Name | GitHub Handle | Contribution |
|---|---|---|
| Samantha Betancourt | [@samaebet](https://github.com/samaebet) | Data discovery, data clean room research, issue creation and assignment, final presentation lead |
| Diya Jhawar | [@diyajh](https://github.com/diyajh) | Data discovery, T-Learner and transformed-outcome models, model training and comparison |
| Alyssa Flusser | [@aflusser](https://github.com/aflusser) | Data collection, research on treatment and control experiments, model evaluation, documentation |
| Syeda Urooj | [@syedaurooj06](https://github.com/syedaurooj06) | Exploratory data analysis, class imbalance analysis, model evaluation, documentation |
| Elaine Huan | [@e-huan](https://github.com/e-huan) | Model evaluation and comparison, conclusions, documentation |

---

## 🎯 Project Highlights

- Built and compared **four targeting strategies**: random ranking, response prediction, a T-Learner, and a transformed-outcome model.
- Selected the T-Learner, which reached **6.28 percentage points (pp) of visit uplift** in its top 10% of the held-out test set (95% CI: 4.41 to 8.15). The average effect of the ad was 0.97 pp.
- Estimated **about 942 extra visits** from targeting 15,000 people with the T-Learner, compared with about 178 from random targeting.
- Showed why high visit rates can mislead advertisers: **30.8%** of the control group in the response model's top decile visited *without* being assigned the ad.
- Reported treatment and control counts and 95% confidence intervals for every audience group, so close results are not oversold.

---

## 👩🏽‍💻 Setup and Installation

### Repository structure

```text
├── data/                               # Prepared Criteo splits, data dictionary, sampling docs
│   ├── train.csv.gz                    # 700,000 records
│   ├── validation.csv.gz               # 150,000 records
│   └── test.csv.gz                     # 150,000 records
├── docs/images/                        # Figures used in this README
├── notebooks/
│   ├── 00_student_starter.ipynb        # Original starter notebook
│   └── 01_uplift_modeling.ipynb        # Full analysis: EDA, models, evaluation
├── Challenge-Project-Overview.md       # Challenge brief from our advisor
├── LICENSE
├── README.md
└── requirements.txt
```

The data is already in the repository, so there is nothing extra to download.

### Option 1: Google Colab

1. Open [`notebooks/01_uplift_modeling.ipynb`](notebooks/01_uplift_modeling.ipynb) in [Google Colab](https://colab.research.google.com/) (**File > Open notebook > GitHub**).
2. Select **Runtime > Run all**. The first cells clone this repository and install the dependencies.

### Option 2: Run locally

We ran the project with Python 3.13.

**1. Clone the repository**

```bash
git clone https://github.com/Break-Through-Tech/Retail-Media-1A-incrementality-modeling-for-privacy-conscious-retail-media.git
cd Retail-Media-1A-incrementality-modeling-for-privacy-conscious-retail-media
```

**2. Create and activate a virtual environment**

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
```

**3. Install the dependencies**

```bash
pip install -r requirements.txt jupyter
```

**4. Open the notebook**

```bash
jupyter notebook notebooks/01_uplift_modeling.ipynb
```

Skip the two setup cells that clone the repository and install packages, then run the rest in order.

Random seeds are fixed, so the results should match the tables below.

---

## 🏗️ Project Overview

### Context

This project was completed through the **Break Through Tech AI Program**, where student teams work on industry machine learning challenges during AI Studio. Ours was an Independent Industry Challenge built around a fictional scenario:

- **SolePeak Footwear** is an advertiser that wants to know whether its ads create additional visits.
- **MarketBridge Retail Media** is a retailer that delivers those ads and measures the campaign.

In the scenario, the two companies work through a privacy-conscious data clean room. The Criteo data is a stand-in for the table they could analyze there. It did not come from a retailer or a clean room.

### Objective and scope

Our main question was: **can uplift modeling rank people by how much an ad changes their chance of visiting, and does that beat random targeting and standard response prediction?**

- **In scope:** exploratory analysis, two baselines, two uplift models, validation and test evaluation, and interpretation.
- **Out of scope:** identity matching, building a clean room, and return on ad spend (the data has no cost or revenue).

### Why it matters to the business

A campaign can look successful simply because it reached people who were already going to visit. Measuring incrementality helps the business:

- **Spend more efficiently** by focusing on audiences whose behavior the ad changes.
- **Measure campaigns honestly** by separating the ad's effect from ordinary behavior.
- **Protect privacy** by reporting results for groups of people rather than individuals.

---

## 📊 Data Exploration

### Dataset

We used the [Criteo Uplift Prediction Dataset](https://ailab.criteo.com/criteo-uplift-prediction-dataset/) (unbiased version 2.1), which combines randomized online advertising experiments. Our Challenge Advisor drew a reproducible random sample of 1,000,000 records from the original 13,979,592 and split it for the project.

| Split | Records | Treatment | Control | Visit rate | Conversion rate |
|---|---:|---:|---:|---:|---:|
| Training | 700,000 | 594,967 | 105,033 | 4.69% | 0.28% |
| Validation | 150,000 | 127,493 | 22,507 | 4.69% | 0.28% |
| Test | 150,000 | 127,493 | 22,507 | 4.69% | 0.28% |

Each file is a compressed CSV with 16 columns:

| Column | Meaning | How we used it |
|---|---|---|
| `f0` to `f11` | 12 anonymized numerical features | Model inputs |
| `treatment` | Randomly assigned to the ad (1) or not (0) | Defines the comparison groups |
| `visit` | Whether a visit occurred | Primary outcome |
| `conversion` | Whether a conversion occurred | Explored only, because it is very rare |
| `exposure` | Whether the person was actually exposed to the ad | Excluded, because it happens after assignment |

### Preprocessing and assumptions

- **Checked data quality:** column names, row counts, missing values, and binary values all passed, so no rows were removed or filled in.
- **Prevented leakage:** only `f0` to `f11` enter the models. We did not use `exposure` as a feature or a filter.
- **Standardized features** inside each model pipeline, using training data only.
- **Assumed no feature meanings:** the features are anonymized, so we do not guess what they represent.
- **Measured the effect of being *assigned* the ad.** Only about 3% of records were actually exposed to it.

### Insights from EDA

**1. The groups are uneven and the outcomes are rare.** Treatment outnumbers control by about 5.7 to 1, which makes control group estimates noisier. There are about 20 non-visits for every visit and 351 non-conversions for every conversion. A model that always predicts "no visit" would be over 95% accurate, so accuracy is not a useful metric here.

![Bar charts showing 85.0% treatment and 15.0% control records, and a 4.69% visit rate compared with a 0.28% conversion rate](docs/images/01_class_balance.png)

*Figure 1. Control records and positive outcomes are both scarce, so we focused on visits and reported uncertainty throughout.*

**2. The ad works, but the average effect is small.** The visit rate was 4.84% in the treatment group and 3.87% in the control group, an uplift of 0.97 pp (95% CI: 0.84 to 1.10). That is about 1 extra visit per 100 people, which raises the question of who is driving it.

![Bar chart of training visit rates: 3.87% for control and 4.84% for treatment, an overall uplift of 0.97 percentage points](docs/images/02_visit_rate_by_group.png)

*Figure 2. Assignment was random, so the gap between the bars estimates the ad's average effect.*

---

## 🧠 Model Development

### Models and why we chose them

| Model | How it works | Why we included it |
|---|---|---|
| **Random ranking** | Gives each record a random score | Shows what targeting achieves with no information |
| **Response prediction** | Logistic regression trained on treatment records only | Represents the common approach of targeting likely visitors |
| **T-Learner** (selected) | Two logistic regressions, one for treatment and one for control | Estimates uplift directly and is easy to explain |
| **Transformed outcome** | One Ridge regression on an adjusted visit target | Estimates uplift with a single model |

We chose **scikit-learn** linear models because they train in seconds on 700,000 rows, are reproducible in a free Colab notebook, and give every approach a similar level of complexity. We used pandas and NumPy for data processing and Matplotlib and Seaborn for charts.

### Technical approach

The T-Learner scores each person as the difference between two predictions:

```text
uplift = P(visit | treatment) - P(visit | control)
```

The transformed-outcome model predicts an adjusted target, where `p` is the training treatment rate (0.85):

```text
Z = visit * (treatment - p) / (p * (1 - p))
```

### Training and evaluation

1. **Train** every model on the training split (70% of the data).
2. **Rank** validation records (15%) from highest to lowest score and divide them into 10 equal groups, or deciles.
3. **Measure uplift** in each decile as the treatment visit rate minus the control visit rate, with a 95% confidence interval.
4. **Select** the model with the highest top-decile uplift on validation data.
5. **Evaluate** the selected model once on the untouched test split (15%).

We kept all 12 features and used fixed settings: `max_iter=1000` for logistic regression and `alpha=1.0` for Ridge. We did not run a hyperparameter search.

### Code highlights

| File or function | What it does |
|---|---|
| [`notebooks/01_uplift_modeling.ipynb`](notebooks/01_uplift_modeling.ipynb) | Runs the full analysis, from data checks to final conclusions |
| `evaluate_ranking()` | Ranks records, breaks ties consistently, builds deciles, and calculates uplift, confidence intervals, and incremental visits |
| `response_model` | The response prediction baseline |
| `treatment_model`, `control_model` | The two halves of the T-Learner |
| `transformed_outcome_model` | Ridge regression on the adjusted visit target |
| `cumulative_uplift()` | Estimates total extra visits as more of the ranked audience is targeted |
| [`data/prepare_criteo_sample.py`](data/prepare_criteo_sample.py) | Our advisor's script that created the sample and splits |

---

## 📈 Results & Key Findings

### Model comparison on validation data

Each row describes the model's top decile, which contains 15,000 records.

| Model | Visit rate, treatment | Visit rate, control | Uplift | 95% CI | Estimated extra visits |
|---|---:|---:|---:|---:|---:|
| Random ranking | 4.8% | 4.5% | 0.3 pp | -0.7 to 1.2 | 38 |
| Response prediction | 35.8% | 30.8% | 5.1 pp | 2.9 to 7.2 | 760 |
| Transformed outcome | 26.3% | 20.8% | 5.5 pp | 3.5 to 7.4 | 819 |
| **T-Learner (selected)** | **25.8%** | **19.7%** | **6.1 pp** | **4.2 to 8.0** | **916** |

![Top-decile uplift with 95% confidence intervals for four models, with the T-Learner highest at 6.1 percentage points and random ranking lowest at 0.3](docs/images/03_model_comparison.png)

*Figure 3. All three trained models beat random ranking. Their intervals overlap, so the T-Learner's lead over the other two is not conclusive.*

### Final results on test data

| Model | Top-decile uplift | 95% CI | Estimated extra visits |
|---|---:|---:|---:|
| Random ranking | 1.18 pp | 0.30 to 2.06 | 178 |
| **T-Learner** | **6.28 pp** | **4.41 to 8.15** | **942** |

![T-Learner test uplift by decile: 6.28 percentage points in the top decile, with most other deciles close to zero](docs/images/04_t_learner_test_deciles.png)

*Figure 4. The top decile stands out clearly. Most other groups are close to zero.*

![Cumulative extra visits on the test set: the T-Learner reaches 942 at 10% of the audience and about 1,228 at 20%, then levels off, while random ranking rises gradually to the same total of about 1,454](docs/images/05_cumulative_uplift.png)

*Figure 5. The T-Learner reaches most of the extra visits within the first 20% of the audience, while random ranking needs far more people to get there.*

### What we found

- **The ad's effect is concentrated.** The T-Learner's top 10% gives about 942 of the 1,454 extra visits (roughly 65%) we would expect from advertising to the whole test set.
- **The result held up on new data.** Top-decile uplift was 6.1 pp on validation and 6.28 pp on test.
- **Likely visitors are not the same as persuadable visitors.** The response model's top group had the highest visit rate but a smaller estimated uplift than the T-Learner's.
- **Business takeaway:** SolePeak could prioritize the top decile and test its spending on the rest, where we found little evidence that the ad changes behavior.

---

## 💭 Discussion and Reflection

### What worked

- **Modeling treatment and control separately** gave us an estimate of what would happen without the ad, which response prediction cannot provide.
- **Ranking by decile** turned individual scores that cannot be checked into group results that can.
- **Keeping the test set untouched** until the end makes the final estimate more trustworthy.

### What didn't work as well, and why

- **We could not prove the T-Learner is the best model.** Each top decile has only about 2,000 control records, so the confidence intervals are wide. In the top 20% of validation data, the T-Learner and response model were nearly tied (about 1,228 and 1,243 extra visits).
- **Response prediction was stronger than we expected.** In this data, many likely visitors also responded to the ad, so the two rankings performed similarly.
- **The T-Learner ranked the lower deciles less clearly.** Its bottom decile still had a control visit rate near 9% and an uncertain uplift. We treat that group as low priority, not as proven non-responders.
- **Conversions were too rare to model reliably**, with only 1,987 in 700,000 training records.

### Limitations

- **Small group imbalance:** the T-Learner's top decile has a slightly higher treatment share (86.4%) than the full test set (85.0%), so the 65% share is approximate.
- **Privacy:** we worked with row-level data outside a clean room. Anonymized features are not a formal privacy guarantee.
- **Fairness:** the data has no demographic information, so we could not check whether results differ across groups.
- **Generalization:** results from these experiments may not carry over to other campaigns or retailers.

### What we learned

Predicting *who will visit* and predicting *who will visit because of an ad* are different problems. We also learned to work with uneven groups and rare outcomes, and to report uncertainty instead of declaring a winner from a small difference.

---

## 🚀 Next Steps

- **Try more flexible uplift models**, such as X-Learners, uplift trees, and gradient boosting, and tune their settings.
- **Add full-ranking metrics**, such as the Qini coefficient, to compare models beyond the top decile.
- **Narrow the uncertainty** by using more of the original 14 million records, especially control records.
- **Simulate clean room rules**, such as minimum group sizes and added noise, to see how they affect decile results.
- **Use richer engagement signals**, within strict privacy limits, along with cost and revenue data to estimate return on ad spend.

---

## 📝 License

- **Code:** licensed under the [MIT License](LICENSE).
- **Data:** the Criteo dataset and our prepared sample are licensed under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/), for noncommercial use only. See [`data/DATA_LICENSE.md`](data/DATA_LICENSE.md) for attribution and changes.

Criteo does not endorse this project or its conclusions.

---

## 📄 References

- Diemert, E., Betlei, A., Renaudin, C., Amini, M.-R., Gregoir, T., & Rahier, T. (2021). [A Large Scale Benchmark for Individual Treatment Effect Prediction and Uplift Modeling](https://arxiv.org/abs/2111.10106).
- Criteo AI Lab. [Criteo Uplift Prediction Dataset](https://ailab.criteo.com/criteo-uplift-prediction-dataset/).
- scikit-uplift. [User Guide: Uplift Modeling](https://www.uplift-modeling.com/en/latest/user_guide/).
- scikit-learn. [User Guide](https://scikit-learn.org/stable/user_guide.html).
- IAB Tech Lab. [Data Clean Room Guidance](https://iabtechlab.com/datacleanrooms/).

---

## 🙏 Acknowledgements

Thank you to our Challenge Advisor, **Annamalai Annamalai**, for designing this challenge, preparing the dataset, and guiding our work, and to our AI Studio Coach, **Anushka Naik**, for her support and feedback. We are also grateful to the **Break Through Tech AI Program** for making this project possible.
