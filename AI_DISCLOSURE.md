# Tools and AI assistance — Assignment 3924

Yash Kumar

Python 3.11 was used with NumPy, pandas, SciPy, PyMC, PyTensor, Numba, ArviZ, scikit-learn, Matplotlib and pytest. Conda managed the environment and LaTeX was used for typesetting. I ran the reported Bayesian fits, predictions, counterfactual calculations and ridge regression locally on my Mac.

ChatGPT assisted with literature searches, mathematical formulation, code and test development, and preparation and review of the analysis and report. Claude assisted with implementation, numerical checks, alternative model experiments and technical review.

All model parameters and regression coefficients were estimated exclusively from the first two datasets. During development, predictions from four Bayesian model configurations were compared against the measurements in the third dataset. These comparisons did not involve re-estimating parameters using the third dataset. The ridge regression benchmark was subsequently developed after examining prediction errors. Consequently, although no models were fitted to the third dataset, the evaluation cannot be considered a fully independent out-of-sample assessment.
