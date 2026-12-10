# References

TU Delft PhD assignment 3924 — Bayesian CO₂ modelling and ventilation

## Sources and their role

References supporting the report. The following works are attributed in the report through descriptions of the evidence they supply.

- Candanedo, L. M. and Feldheim, V. (2016). *Accurate occupancy detection of an office room from light, temperature, humidity and CO₂ measurements using statistical learning models*. Energy and Buildings 112, 28–39. https://doi.org/10.1016/j.enbuild.2015.11.071. Supplied experimental literature: room dimensions and measurement setup (Section 2), the faster CO₂ increase following the second occupant's arrival (Section 3), sensor accuracy and measurement range (Table 2), and door conditions (Table 5). The authors did not propose the present physical state-space model or the six-reading exclusion rule.
- Candanedo, L. M. (2016). *Occupancy Detection*. UCI Machine Learning Repository. https://doi.org/10.24432/C5X01N. CC BY 4.0. Original data files `datatest.txt`, `datatraining.txt`, `datatest2.txt`.
- Persily, A. and de Jonge, L. (2017). *Carbon dioxide generation rates for building occupants*. Indoor Air 27, 868–879. https://doi.org/10.1111/ina.12383. Physiological reference magnitude for the generation prior; the representative two-adult calculation is a modelling assumption rather than a measured occupant count.
- Tomastik, R., Narayanan, S., Banaszuk, A. and Meyn, S. (2010). *Model-based real-time estimation of building occupancy during emergency egress*. Pedestrian and Evacuation Dynamics 2008, 215–224. https://doi.org/10.1007/978-3-642-04504-2_16. Related occupancy estimation literature cited by the supplied paper; the present linear-Gaussian model uses a standard Kalman filter rather than their extended filter.
- Grot, R. A. and Persily, A. K. (1986). *Measured Air Infiltration and Ventilation Rates in Eight Large Office Buildings*. ASTM STP 904, 151–183. https://doi.org/10.1520/STP19647S. Consulted after the original prior was chosen to check the plausibility of its ventilation magnitude. Infiltration is not identical to total effective air exchange.
- NOAA (18 May 2016). *Warming due to carbon dioxide jumped by half in 25 years*. https://www.noaa.gov/news/warming-due-to-carbon-dioxide-jumped-by-half-in-25-years. Historical atmospheric CO₂ of approximately 399 ppm in 2015; consulted after fitting to check the incoming-air prior magnitude.
- Hoerl, A. E. and Kennard, R. W. (1970). *Ridge Regression: Biased Estimation for Nonorthogonal Problems*. Technometrics 12(1), 55–67. https://doi.org/10.1080/00401706.1970.10488634. Methodological reference for L2 regularisation of regression coefficients when predictors are correlated; added retrospectively to document the supplementary ridge model in Task 2.
