"""Presentation walkthrough using exported coursework evidence."""
from pathlib import Path
import json
import pandas as pd
import streamlit as st

ASSETS = Path(__file__).parent / 'assets' / 'walkthrough'


def chart(name, caption, compact=False):
    with st.container(horizontal_alignment='center'):
        st.image(str(ASSETS / f'{name}.png'), caption=caption, alt=caption,
                 width=620 if compact else 'stretch')


def render_walkthrough(settings):
    st.subheader('From railway records to review suggestions', icon=':material/route:')
    st.write('Follow the five coursework tasks. Each step explains what was done, why it matters and what the results show.')
    st.caption('1 Prepare data → 2 Explore patterns → 3 Build features → 4 Compare models → 5 Evaluate and deploy')
    steps = ['1 · Prepare', '2 · Explore', '3 · Transform', '4 · Train', '5 · Evaluate & deploy']
    step = st.segmented_control('Presentation step', steps, default=steps[0], required=True,
                                key='viva_step', width='stretch')
    with st.container(border=True, key='viva_content'):
        if step == steps[0]:
            st.subheader('Task 1 · Understand the problem and prepare the data')
            st.write('The question: can service, passenger and weather information help identify a station stop that may have an incident?')
            st.info('This is binary classification: predict incident or no incident. The probability supports a staff review decision.')
            with st.grid(3):
                st.metric('Original records', '99,998', border=True)
                st.metric('Original columns', '32', border=True)
                st.metric('Duplicate rows', '0', border=True)
            st.dataframe(pd.DataFrame([
                ['Load and inspect', 'Load the CSV using reproducible project paths; inspect dimensions and feature types.'],
                ['Missing data', '7,933 dwell-time values were missing (7.93%).'],
                ['Consistency correction', '974 temperatures outside valid minimum–maximum bounds were changed to missing.'],
                ['Preserve records', 'All rows and target labels were kept; assertions checked that other cells were unchanged.'],
                ['Large booking values', 'Retained: a busy service is not automatically a data error.'],
                ['Reserve the test set', '79,998 development records and 20,000 test records; stratified split, random seed 42.'],
            ], columns=pd.Series(['Action', 'What we did'])), hide_index=True, alt='Data preparation actions and observed quality findings.')
            st.caption('Temperature correction assumes the three temperature fields use comparable units and conditions. Missing numeric inputs are imputed later inside the model pipeline.')
            st.success('Key take away: Correct inconsistent temperatures, keep the records, and hold back test data before training.')
        elif step == steps[1]:
            st.subheader('Task 2 · Explore the development data')
            st.write('Summary statistics and charts helped us understand demand, weather and incident patterns. These analyses used the development set.')
            chart('class_balance', 'Incident and non-incident records in the development set.', compact=True)
            st.write('About 15 in every 100 records contain an incident. A model that always predicts no incident would score 85.39% accuracy while missing every incident, so accuracy alone is not useful here.')
            topic = st.selectbox('Explore a finding', ['Passenger demand', 'Temperature', 'Feature relationships', 'Station comparisons'], key='viva_eda')
            figures = {
                'Passenger demand': ('bookings', 'Booking counts have a long upper tail; unusually busy services were retained.'),
                'Temperature': ('temperature', 'Temperature distribution after the consistency correction; missing readings are excluded from this plot.'),
                'Feature relationships': ('correlations', 'Related measurements can carry overlapping information. Correlation does not establish cause.'),
                'Station comparisons': ('stations', 'Incident rates and sample sizes differ between stations; this motivates subgroup evaluation.'),
            }
            chart(*figures[topic], compact=True)
            interpretations = {
                'Passenger demand': 'The median is 20 bookings, while the mean is 48.5. A small number of busy services pulls the average up. Only 2.13% exceed 300 bookings; these were kept because a high count alone does not indicate an error.',
                'Temperature': 'The median is 13.19 degrees C, with recorded values from -6.98 to 32.61 after cleaning. The plot excludes 774 missing development readings, which are handled by the training-fitted imputer.',
                'Feature relationships': 'Bookings and their forecast are strongly related (r = 0.982), as are temperature and feels-like temperature (r = 0.991). These pairs contain overlapping information; the correlations do not tell us what causes incidents.',
                'Station comparisons': 'The recorded incident rate ranges from 6.35% at WKF to 38.31% at LDS. Performance should therefore be checked by station. These differences alone do not show that a station causes incidents.',
            }
            st.write(interpretations[topic])
            st.caption('The dataset covers Azuma services in 2023–2024. Results cannot automatically be generalised to other train classes or future services.')
            st.success('Key take away: Class imbalance led me to prioritise incident detection and precision–recall metrics, rather than accuracy alone.')
        elif step == steps[2]:
            st.subheader('Task 3 · Turn raw inputs into model features')
            st.markdown('**Raw inputs → consistency checks → derived features → imputation → encoding and scaling → model**')
            st.dataframe(pd.DataFrame([
                ['Missing numbers', 'Fill with the training median; add indicators for missing values.', 'Avoid losing records.'],
                ['Categories', 'Fill missing categories with the most frequent value, then one-hot encode.', 'Convert station/weather labels into model inputs; tolerate unseen categories.'],
                ['Numeric scale', 'StandardScaler fitted on training data.', 'Give Logistic Regression comparable feature scales; use a shared pipeline.'],
                ['Passenger exchange', 'Boarding forecast + alighting forecast.', 'Represent total expected passenger movement at a stop.'],
                ['Time of day', 'Convert hour to sine and cosine.', 'Keep 23:00 and 00:00 close together.'],
                ['Feature selection', 'Drop index, constant train class, dwell time and amplitude; replace hour/coarse location period.', 'Remove identifiers, redundant inputs and measurements with uncertain pre-incident availability.'],
            ], columns=pd.Series(['Transformation', 'What we did', 'Why'])), hide_index=True, alt='Feature transformations and their reasons.')
            st.metric('Transformed model inputs', '214')
            st.write('Each cross-validation training fold learns its own imputation, encoding and scaling. Validation and test records do not teach these transformations.')
            st.warning('The passenger-exchange feature had a sensible domain rationale, but removing it improved development AP by about 0.0032 in a diagnostic comparison. We report that honestly; it was not proven to improve prediction.')
            st.success('Key take away: The pipeline keeps preparation reproducible and prevents validation data from influencing learned transformations.')
        elif step == steps[3]:
            st.subheader('Task 4 · Train, tune and select a model')
            st.write('Logistic Regression provides a simple linear baseline. Random Forest can learn nonlinear relationships and interactions between inputs.')
            st.dataframe(pd.DataFrame([
                ['Logistic Regression', 'C: 0.1, 1, 10; class weight: none or balanced', '6', 'C = 1; no class weighting'],
                ['Random Forest', 'Depth: 12 or 20; class weight: none or balanced', '4', 'Depth = 20; no class weighting'],
            ], columns=pd.Series(['Model', 'GridSearchCV search space', 'Configurations', 'Best setting'])), hide_index=True, alt='Candidate model tuning grids and selected settings.')
            st.caption('Forest fixed settings: 100 trees, minimum 5 samples per leaf. Three shuffled stratified folds; random seed 42.')
            experiments = pd.read_csv(ASSETS / 'experiment_summary.csv')
            table = experiments[['model', 'cv_average_precision', 'cv_average_precision_std', 'train_average_precision']].copy()
            table.columns = ['Model', 'Mean validation AP', 'Fold standard deviation', 'Mean training AP']
            st.dataframe(table.round(4), hide_index=True, alt='Development cross-validation results for both candidates.')
            st.write('AP means average precision: a summary of precision across recall levels. Random Forest won on development validation AP (0.3677 versus 0.3237), before test evaluation.')
            st.warning('The forest’s training AP was much higher than validation AP, suggesting overfitting. Stratification preserves class proportions but does not separate repeated services into independent groups.')
            st.markdown('**Reproducibility evidence:** saved experiment logs, fixed seed, preprocessing assertions, prediction-shape checks, and model files with version identifiers.')
            st.success('Key take away: Random Forest had the better validation score, so it was selected before looking at test results.')
        else:
            st.subheader('Task 5 · Evaluate, deploy and monitor')
            st.write('Development out-of-fold predictions selected an F2 threshold, which gives more importance to recall than precision. Model choice and thresholds were fixed before the final test evaluation.')
            st.caption('Threshold tuning reused the development data used for model tuning. It is not a nested-CV estimate. Test set: 20,000 records — 2,922 incidents and 17,078 non-incidents.')
            metrics = pd.read_csv(ASSETS / 'test_metrics.csv')
            comparison = metrics.loc[metrics.setting.eq('OOF F2'), ['model', 'AP', 'ROC_AUC', 'precision', 'recall', 'F1', 'alert_rate']].copy()
            comparison.columns = ['Model', 'AP', 'ROC AUC', 'Precision', 'Recall', 'F1', 'Alert rate']
            st.dataframe(comparison.round(4), hide_index=True, alt='Held-out test comparison at each model’s development-selected threshold.')
            st.caption('Precision, recall and alert rate are proportions: 0.8234 means 82.34%.')
            plot = st.selectbox('Evaluation chart', ['Confusion matrices', 'Precision–recall curves', 'ROC curves'], key='viva_evaluation')
            figures = {
                'Confusion matrices': ('confusion', 'The forest detected 2,406 incidents, missed 516, raised 8,150 false alerts and correctly left 8,928 non-incidents unflagged.'),
                'Precision–recall curves': ('precision_recall', 'Forest test AP = 0.393 versus 0.331 for Logistic Regression. This chart makes the detection–false-alert trade-off visible.'),
                'ROC curves': ('roc', 'Forest ROC AUC = 0.760 versus 0.711 for Logistic Regression; higher values indicate better ranking of incidents above non-incidents.'),
            }
            chart(*figures[plot])
            st.warning('At the 11.25% threshold, the forest detects 82.3% of incidents, but only 22.8% of alerts are correct. About 53 of every 100 records trigger review. Staff capacity must be considered.')
            st.write('At the default 50% threshold, forest recall was only 10.0%. Lowering the threshold detects more incidents at the cost of more false alerts. An alert means “review suggested”, not incident confirmation.')
            st.markdown('**Deployment:** the saved forest and preprocessing pipeline power single and CSV batch predictions in this Streamlit app. A local FastAPI service was also checked through real HTTP requests.')
            st.markdown('**Monitoring:** track alert volume, response time, missing inputs, unseen categories and changes in input distributions (PSI). The web app keeps aggregate information for the latest 50 requests in the current session.')
            demo = json.loads((ASSETS / 'monitoring_demo_results.json').read_text())
            st.dataframe(pd.DataFrame([
                ['Before deliberate shift', demo['normal_snapshot']['drift']['on_train_forecast']['psi'], 'No trigger'],
                ['After deliberate shift', demo['after_shift_snapshot']['drift']['on_train_forecast']['psi'], 'Review triggered'],
            ], columns=pd.Series(['Local API simulation', 'Boarding forecast PSI', 'Result'])).round(4), hide_index=True,
                alt='Simulated monitoring test: boarding forecast distribution shift triggered review.')
            st.caption('Simulation evidence, not live production traffic. Illustrative triggers: PSI above 0.2 or missingness up by 5 percentage points, after at least 200 records. The second snapshot is cumulative.')
            st.info('Verified outcomes are not collected, so live accuracy and concept drift cannot be measured. Next steps: collect outcomes, validate on grouped/time-based splits, and assess probability calibration and staff workload.')
            st.success('Key take away: The model supports human review. Deployment is demonstrated, but reliable operational use needs further validation and outcome-based monitoring.')
    st.caption('Charts and aggregate outputs exported from the verified notebook run v1_20261205T043147_017417Z. '
               'Deployed model version: ' + settings['run_id'] + '. The reproducibility rerun matched its test metrics; no retraining occurs in this app.')
