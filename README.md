# Care Days

Care Days is a PetFinder.my AI Fur Good demonstration. It estimates care days for one cat or dog, turns the estimate into a shelter-supplied budget, and lets a judge rehearse a sponsor pledge.

## Run the demo

Open [the hosted demo](https://shi1720.github.io/care-days/), or serve the `docs` directory with `python -m http.server --directory docs`. The four static assets work without network access. The hosted demo uses GitHub Pages. There are no functions, tokens, payment APIs, real pledges, or cloud inference charges.

Enter a profile and care costs, select **Update care plan**, then enter a pledge amount and select **Simulate pledge**. **Download campaign brief** saves text suitable for shelter review. The browser forgets simulated pledges when it closes or reloads the page.

## Reproduce the model

Run `python train.py --data data --demo docs` using Python 3.9 or newer, NumPy 1.26.4, pandas 2.2.2 and scikit-learn 1.5.0. The script fetches projected CSVs of the archived public-domain City of Austin events, rebuilds the five temporal partitions, exports the browser model, and reports grouped errors in `validation.json`. The source-data checksums in that file identify the exact extracts used. On Kaggle, enable internet for the two official Austin Open Data API requests, or make matching projected extracts available in the temporary data directory shown in the notebook. The saved notebook outputs include aggregate validation and the exported model.

The final model improved individual held-out MAE from **10.70 to 9.93 days** across **12,280 episodes** and RMSE from **11.64 to 11.30 days**. Its 80% interval covered **84.5%** on the same holdout. A check of average durations for 86 month/species/intake cohorts showed worse MAE than the recent-average baseline, **3.12 vs 2.63 days**. This demo estimates one animal at a time. A date in the Austin data marks a shelter episode, which can include time spent outside the facility. The model has yet to be validated on Malaysian outcomes.

[City of Austin intake data](https://data.austintexas.gov/Health-and-Community-Services/Austin-Animal-Center-Intakes-10-01-2013-to-05-05-2/wter-evkm) · [City of Austin outcome data](https://data.austintexas.gov/Health-and-Community-Services/Austin-Animal-Center-Outcomes-10-01-2013-to-05-05-/9t4d-g238) · [Open data terms](https://data.austintexas.gov/stories/s/City-of-Austin-Open-Data-Terms-of-Use/ranj-cccq)
