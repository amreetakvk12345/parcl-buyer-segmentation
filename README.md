# Parcl Buyer Segmentation – Submission Package

## Deliverables
- `app.py`: Streamlit dashboard with the four requested modules and four filters.
- `Research_Paper_Buyer_Segmentation.pdf` and `.docx`: research paper.
- `segmented_clients.csv`: cleaned client-level table with engineered purchase features and assigned segments.
- `cleaned_properties.csv`: cleaned property listing data.
- `client_property_features.csv`: modelling table.
- `cluster_evaluation.csv`, `cluster_profiles.csv`, `analysis_summary.json`: supporting outputs.
- `clients.csv`, `properties.csv`: original data for reproducibility.

## Run locally
Install Python 3.10+, then run `pip install -r requirements.txt` and `streamlit run app.py`.

## Publish a live URL (Streamlit Community Cloud)
1. Create/sign in to GitHub and create a public repository.
2. Upload `app.py`, `requirements.txt`, `segmented_clients.csv`, and `cleaned_properties.csv` to the repository root.
3. Open https://share.streamlit.io/ and connect GitHub.
4. Select the repository, branch `main`, main file `app.py`, then click Deploy.
5. Copy the generated `https://....streamlit.app` URL for submission.

A live URL cannot be created from this workspace because publishing requires authorization to your GitHub/Streamlit account. Do not submit a guessed URL.

## Method notes
- K-Means k=2, random_state=42, n_init=20; StandardScaler and OneHotEncoder.
- k=2 chosen for balanced cluster sizes and interpretability. k=3 had slightly higher silhouette but only 51 records in its smallest cluster.
- Segment labels describe observed purchase-value profiles only; income and net worth are not in the source data.
- Available listings have blank client references and were not assigned to buyers.
- Geographic view is a country-region treemap because coordinates/boundary identifiers were not supplied.
