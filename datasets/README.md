## Dataset Information

---
**Source:** [bike_sharing](https://www.openml.org/d/42712) ([original
source](https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset))

**License:** [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

**Attribution:** Please cite the following when using this dataset: Fanaee-T,
H. (2013). Bike Sharing [Dataset]. UCI Machine Learning Repository.
https://doi.org/10.24432/C5W894.

**Modifications:** `bike_sharing.csv` is derived from version 2 of the OpenML
`Bike_Sharing_Demand` dataset. It keeps the hours up to the end of the longest
stretch of consecutive hours (April to October 2012) and drops the last 1,495
hours. The notebook `python_scripts/datasets_bike_sharing.py` creates it.

---
**Source:** [credit_card](https://www.openml.org/d/1597) ([original
source](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud))

**License:** [DbCL v1.0](https://opendatacommons.org/licenses/dbcl/1-0/)

**Attribution:** Please cite the following when using this dataset: Dal
Pozzolo, A., Caelen, O., Johnson, R. A., & Bontempi, G. (2015). Calibrating
Probability with Undersampling for Unbalanced Classification. In Symposium on
Computational Intelligence and Data Mining (CIDM), IEEE.

**Modifications:** `credit_card.csv` is derived from version 1 of the OpenML
`creditcard` dataset. It keeps all 492 frauds and a random sample of 9,508 of
the 284,315 legitimate transactions, for 10,000 rows. Frauds make up about 5
percent of the rows, against 0.17 percent in the original data. The notebook
`python_scripts/datasets_credit_card.py` creates it.
