# ---
# jupyter:
#   kernelspec:
#     display_name: Python 3
#     name: python3
# ---

# %% [markdown]
# # The credit card fraud dataset
#
# The classification notebooks of this course predict whether a card payment
# is a fraud. In this notebook, we take a first look at that data and save the
# smaller version that the other notebooks load.
#
# The data holds the card payments made by European cardholders over two days
# of September 2013. It was collected by Worldline and the Machine Learning
# Group of the Université Libre de Bruxelles, and is available on OpenML.
#
# ```{note}
# This notebook downloads the data with `fetch_openml`, so it is meant to be
# run locally rather than in a web browser. The other notebooks load the CSV
# file it saves, so you don't need to run it to follow the course.
# ```

# %%
from sklearn.datasets import fetch_openml

credit_card = fetch_openml(data_id=1597, as_frame=True, parser="pandas").frame

# %%
from skrub import TableReport

TableReport(credit_card)

# %% [markdown]
# Each row is one card payment. For confidentiality, the authors did not
# publish the original features. They published their principal components
# instead, `V1` to `V28`, which have no meaning we could interpret. `Amount` is
# the amount of the payment. `Class`, the target of our models, is `"1"` for a
# fraud and `"0"` for a legitimate payment, with pandas' `category` dtype.

# %%
credit_card["Class"].value_counts()

# %% [markdown]
# Only 492 of the 284,807 payments are frauds, fewer than 2 in 1,000. A model
# that accepts every payment would be right 99.8 percent of the time, so
# accuracy says little about a fraud detector.
#
# ## Amounts of frauds and legitimate payments
#
# In the classification notebooks, accepting a fraud loses its whole amount.
# We compare the amounts of frauds and legitimate payments with a few
# quantiles.

# %%
amount_quantiles = credit_card.groupby("Class", observed=True)["Amount"].quantile(
    [0.25, 0.5, 0.75, 0.9]
)
amount_quantiles.unstack().round(2)

# %% [markdown]
# Frauds are more often very small. A quarter of them are of at most 1,
# against 5.65 for legitimate payments. They are also more often large. A
# tenth of them are above 346.75, against 202.72 for legitimate payments.
# These large frauds weigh the most in the money a fraud detector saves.
#
# ## The anonymized features
#
# The principal components have no names we could interpret, but some of them
# separate the classes well. We plot two of them, `V14` and `V4`, drawing the
# frauds on top of the legitimate payments.

# %%
import matplotlib.pyplot as plt

is_fraud = credit_card["Class"] == "1"

fig, ax = plt.subplots(figsize=(8, 6))
ax.scatter(
    credit_card.loc[~is_fraud, "V14"],
    credit_card.loc[~is_fraud, "V4"],
    s=2,
    alpha=0.2,
    color="tab:gray",
    label="legitimate",
)
ax.scatter(
    credit_card.loc[is_fraud, "V14"],
    credit_card.loc[is_fraud, "V4"],
    s=6,
    color="tab:red",
    label="fraud",
)
ax.set(xlabel="V14", ylabel="V4")
_ = ax.legend(markerscale=3)

# %% [markdown]
# Most frauds lie away from the cloud of legitimate payments, with a lower
# `V14` or a higher `V4`. A model can spot them easily. Other frauds sit
# inside the cloud and look like legitimate payments, at least in these two
# features. These are the hard cases.
#
# ## Downsampling the legitimate payments
#
# TabICL reads every training row as context, so the classification notebooks
# train on 1,500 rows to run on a laptop CPU. A random sample of 1,500
# payments would hold only 2 or 3 frauds on average, too few to learn from or
# to evaluate a model on. We therefore keep all 492 frauds, and add a random
# sample of 9,508 legitimate payments, for 10,000 rows in total. The
# classification notebooks draw their training and test sets from these rows.

# %%
import pandas as pd

subset = pd.concat(
    [credit_card[is_fraud], credit_card[~is_fraud].sample(9_508, random_state=0)]
)
subset.shape

# %% [markdown]
# Let's compare the fraud rate of the sample with that of the full data.

# %%
pd.DataFrame(
    {
        "full data": credit_card["Class"].value_counts(normalize=True),
        "sample": subset["Class"].value_counts(normalize=True),
    }
)

# %% [markdown]
# Fraud is still rare in the sample, at about 5 percent of the payments, but
# it is about 30 times more common than in the full data. The full data comes
# from a real stream of payments, so its fraud rate is the one a bank meets
# once a model is deployed, that is, in production.
#
# ```{note}
# Frauds are about 30 times rarer in production than in our sample. The ROC
# curve does not depend on the fraud rate, because each of its two axes is
# computed within one class. Precision compares frauds with false alarms, so
# the PR curve would drop in production. The probabilities would be too high
# as well, since they follow the fraud rate of the training data. Before
# deploying a model, check its probabilities on data with the production
# fraud rate.
# ```
#
# ## Saving the dataset
#
# We save the sample as a CSV file in the `datasets` folder.

# %%
subset.to_csv("../datasets/credit_card.csv", index=False)

# %% [markdown]
# A CSV file stores text and doesn't remember pandas dtypes. After loading it,
# `Class` holds the integers 0 and 1 instead of the categories `"0"` and
# `"1"`, so the other notebooks use it directly as the target.
