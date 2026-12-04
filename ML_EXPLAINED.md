# The machine-learning parts, in plain English

## 1. Random forest: what predicts how many people a country vaccinated?
**Question:** Which country traits (income, age, development, life expectancy, hospital beds) are linked to final vaccination coverage?
**Model:** a *random forest* is hundreds of decision trees, each trained on a random slice of the data. Each tree makes a guess and the forest averages them, which smooths out any one tree's quirks.
**Is it any good?** We use *5-fold cross-validation*: split the countries into five groups, train on four, test on the fifth, and repeat. The score (R-squared) says how much of the variation in coverage the model explains on countries it did not train on. 0 means no better than guessing the average; 1 is perfect.
**Which factor matters most?** *Permutation importance*: scramble one factor and see how much worse the predictions get.
**What it does not prove:** it finds association, not cause. Income may stand in for health-system strength, logistics and supply access.

## 2. K-means clustering: what kinds of rollout exist?
**Question:** Do countries fall into groups?
**Model:** K-means picks 4 centre points and assigns each country to the closest one, then moves the centres until the groups stop changing. We standardize the inputs first so GDP does not swamp the others.
**Judgement call:** the number of groups (4) is a choice, picked for interpretability. The labels ("Fast and high coverage", "Low income, low coverage") are ours, applied by looking at each group's median.

## Interview Q&A
**Why a random forest instead of linear regression?** It captures non-linear effects and interactions without me specifying them, and works well on small tabular data.
**Why cross-validation?** One train/test split can be lucky or unlucky. Five folds give a steadier estimate.
**How would you choose the number of clusters?** Compare a few values with a silhouette score and check the groups make business sense.
**What are the limits?** About 170 countries, missing data for some, and association is not cause.
