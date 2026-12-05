"""Streamlit interface for the saved TNR model. AI-assisted coursework code."""
import io
import json
import base64
from pathlib import Path
import pandas as pd
import streamlit as st
from prediction import SETTINGS, load_pipeline, predict_frame, monitoring_summary

st.set_page_config(page_title='Rail Incident Insights', page_icon=':material/train:', layout='wide')


@st.cache_data(max_entries=1)
def hero_background():
    return base64.b64encode((Path(__file__).parent / 'assets' / 'railway-background.png').read_bytes()).decode('ascii')


# Full-page decorative background and panels use our own stable container keys.
st.html(f'''<style>
 .st-key-rail_workspace {{ position: relative; isolation: isolate; }}
.st-key-rail_workspace::before {{
    content: ""; position: fixed; inset: 0; z-index: -1; pointer-events: none;
    background: linear-gradient(110deg, rgba(5,17,29,.90), rgba(5,17,29,.67)),
                url("data:image/png;base64,{hero_background()}") center / cover no-repeat;
}}
.st-key-rail_hero {{
    padding: clamp(1.5rem, 4vw, 3rem);
    border-radius: 20px;
    background: linear-gradient(110deg, rgba(12,35,52,.88), rgba(12,35,52,.40));
    border: 1px solid #486478;
    box-shadow: 0 12px 32px rgba(0,0,0,.18);
}}
.st-key-rail_hero h1 {{ color: #ffffff; letter-spacing: -.035em; }}
.st-key-rail_hero p {{ color: #e2edf4; max-width: 38rem; font-size: 1.08rem; }}
.st-key-performance_panel, .st-key-prediction_form, .st-key-prediction_output,
.st-key-batch_form {{ background: rgba(10,28,44,.94); border-radius: 16px; }}
.st-key-prediction_form {{ padding: 1.5rem; border: 1px solid #486478; }}
</style>''')
with st.container(key='rail_workspace'):
    with st.sidebar:
        st.title('TNR', icon=':material/train:')
        st.caption('INCIDENT PREDICTION')
        st.badge('Research demonstration', icon=':material/science:', color='blue')
        st.space('small')
        st.subheader('From inputs to insight')
        st.markdown('**01 / Describe the stop**  \nRoute, passenger demand and weather.')
        st.markdown('**02 / Estimate the risk**  \nApply the trained incident model.')
        st.markdown('**03 / Review the result**  \nUse the estimate to support human review.')
        with st.container(border=True):
            st.markdown('**Model at a glance**')
            st.caption('Random Forest | Azuma services | 2023-2024')
            st.metric('Alert threshold', f"{SETTINGS['threshold']:.2%}")
        st.caption('Coursework demonstration only. Not a validated railway safety system.')

    with st.container(key='rail_hero'):
        st.title('Rail Incident Insights', anchor=False)
        st.markdown('**Every stop. A more informed decision.**')
        st.markdown('Explore incident risk from service conditions, passenger demand and weather. '
                    'Turn model estimates into informed human review.')
    with st.container(horizontal=True):
        st.badge('Saved model', icon=':material/model_training:', color='blue')
        st.badge('Human review required', icon=':material/verified_user:', color='orange')

    for name, value in {'events': [], 'single_result': None, 'batch_result': None}.items():
        if name not in st.session_state:
            st.session_state[name] = value


    @st.cache_resource(max_entries=1)
    def cached_pipeline():
        return load_pipeline()


    def remember(event):
        st.session_state.events = (st.session_state.events + [event])[-50:]


    def category(label, field):
        values = SETTINGS['categories'][field]
        default = SETTINGS['example'][field]
        return st.selectbox(label, values, index=values.index(default), key='input_'+field)


    def numeric(label, field, minimum=None, maximum=None, integer=False):
        value = SETTINGS['example'][field]
        if integer:
            return st.number_input(label, min_value=minimum, max_value=maximum,
                                   value=int(value), step=1, key='input_'+field)
        return st.number_input(label, min_value=float(minimum) if minimum is not None else None,
                               max_value=float(maximum) if maximum is not None else None,
                               value=float(value), step=0.1, key='input_'+field)


    view = st.segmented_control('Workspace', ['Single prediction', 'Batch prediction', 'Session monitoring', 'Model information'],
                                default='Single prediction', key='view', required=True, width='stretch')

    if view != 'Session monitoring':
        metrics = SETTINGS['test_metrics']
        test_records = sum(int(metrics[name]) for name in ('TN', 'FP', 'FN', 'TP'))
        with st.container(border=True, key='performance_panel'):
            st.subheader('Model performance and alert trade-off', icon=':material/query_stats:')
            st.caption(f"Held-out test set: {test_records:,} records | Alert threshold: {SETTINGS['threshold']:.2%}")
            with st.grid(3):
                st.metric('Incident recall', f"{metrics['recall']:.1%}", border=True,
                          help='Percentage of actual incidents that triggered an alert.')
                st.metric('Alert precision', f"{metrics['precision']:.1%}", border=True,
                          help='Percentage of alerts that corresponded to actual incidents.')
                st.metric('Alerts per 100 records', f"About {metrics['alert_rate'] * 100:.0f}", border=True,
                          help='Test-set alert rate, rounded to a whole number per 100 records.')
            st.write('The model detected about 82 of every 100 actual incidents, but only about '
                     '23 of every 100 alerts corresponded to an incident. Most alerts were false alarms.')
            st.caption('Staff would need to review roughly half of all records at this threshold. '
                       'Check that review capacity can support this workload. These are test-set results; '
                       'future performance and alert volume may differ.')

    if view == 'Single prediction':
        st.subheader('Assess a station stop', icon=':material/train:')
        st.caption('Inputs start with synthetic demonstration values. Review all fields before submitting.')
        inputs, output = st.columns([2, 1], gap='large')
        with inputs, st.form('prediction_form'):
            row = {}
            st.subheader('01 / Route and schedule', icon=':material/route:')
            a, b, c = st.columns(3)
            with a:
                row['origin'] = category('Origin station code', 'origin')
                row['location'] = category('Prediction station code', 'location')
                row['train_route_id'] = category('Route code', 'train_route_id')
                row['origin_part_of_day'] = category('Departure period', 'origin_part_of_day')
            with b:
                row['dest'] = category('Destination station code', 'dest')
                row['location_hour'] = numeric('Station hour (0-23)', 'location_hour', 0, 23, integer=True)
                row['train_service'] = numeric('Service code', 'train_service', 0, integer=True)
                row['dest_part_of_day'] = category('Arrival period', 'dest_part_of_day')
            with c:
                row['year'] = numeric('Year', 'year', 2000, 2100, integer=True)
                row['month'] = category('Month', 'month')
                row['day'] = category('Weekday', 'day')
            st.subheader('02 / Passenger demand', icon=':material/groups:')
            a, b = st.columns(2)
            with a:
                row['on_train_bookings'] = numeric('Boarding bookings', 'on_train_bookings', 0)
                row['on_train_forecast'] = numeric('Boarding forecast', 'on_train_forecast', 0)
            with b:
                row['off_train_bookings'] = numeric('Alighting bookings', 'off_train_bookings', 0)
                row['off_train_forecast'] = numeric('Alighting forecast', 'off_train_forecast', 0)
            with st.expander('03 / Weather conditions', expanded=True, icon=':material/cloud:'):
                st.caption('Weather units follow the dataset assumptions: temperature in Celsius, pressure in hPa, wind in m/s and precipitation in mm.')
                a, b, c = st.columns(3)
                with a:
                    row['weather_main'] = category('Weather category', 'weather_main')
                    row['temp'] = numeric('Temperature', 'temp')
                    row['feels_like'] = numeric('Feels-like temperature', 'feels_like')
                    row['temp_min'] = numeric('Minimum temperature', 'temp_min')
                with b:
                    row['temp_max'] = numeric('Maximum temperature', 'temp_max')
                    row['pressure'] = numeric('Air pressure', 'pressure', 0)
                    row['humidity'] = numeric('Humidity (%)', 'humidity', 0, 100)
                    row['wind_speed'] = numeric('Wind speed', 'wind_speed', 0)
                with c:
                    row['rain_1h'] = numeric('Rain in the last hour', 'rain_1h', 0)
                    row['snow_1h'] = numeric('Snow in the last hour', 'snow_1h', 0)
                    row['clouds_all'] = numeric('Cloud cover (%)', 'clouds_all', 0, 100)
            submitted = st.form_submit_button('Predict incident risk', type='primary', icon=':material/analytics:', key='predict_single', width='stretch')
        if submitted:
            try:
                result, notices, event = predict_frame(pd.DataFrame([row]), cached_pipeline())
                st.session_state.single_result = (result, notices)
                remember(event)
            except ValueError as error:
                st.session_state.single_result = None
                st.error(str(error))
        with output, st.container(border=True, key='prediction_output'):
            if st.session_state.single_result is not None:
                result, notices = st.session_state.single_result
                st.subheader('Prediction result', icon=':material/analytics:')
                st.caption('Based on the last submitted inputs.')
                probability = float(result.iloc[0].incident_probability)
                threshold = float(SETTINGS['threshold'])
                st.metric('Estimated incident probability', f"{probability:.2%}", border=True)
                st.metric('Alert threshold', f"{threshold:.2%}", border=True)
                if probability >= threshold:
                    st.warning('Review suggested', icon=':material/fact_check:')
                    st.write('The estimated probability meets or exceeds the alert threshold. '
                             'This is a suggestion for staff to review the station conditions, '
                             'not confirmation that an incident will happen.')
                else:
                    st.info('Below alert threshold', icon=':material/info:')
                    st.write('The estimated probability is below the alert threshold, so this record '
                             'does not trigger a model alert. An incident can still occur; '
                             'continue normal operational checks.')
                st.caption('The threshold was selected to prioritise incident detection. '
                           'Decisions use unrounded values; displayed percentages are rounded.')
                st.caption('This probability is a model estimate, not a calibrated guarantee.')
                for notice in notices:
                    st.warning(notice)

            else:
                st.subheader('Your result appears here', icon=':material/query_stats:')
                st.caption('Review the example values, enter your conditions and select Predict incident risk.')
                st.metric('Estimated incident probability', 'Not calculated', border=True)
                st.caption('Results include the probability, alert decision and any input-quality warnings.')

    elif view == 'Batch prediction':
        st.subheader('Assess multiple stops', icon=':material/upload_file:')
        st.caption('Up to 1,000 records and 2 MB. Upload the input columns in the template; results contain row numbers rather than your input data.')
        template = pd.DataFrame([SETTINGS['example']]).to_csv(index=False)
        st.download_button('Download synthetic input template', template, 'tnr_input_template.csv', mime='text/csv', key='template')
        with st.form('batch_form'):
            uploaded = st.file_uploader('Input CSV', type=['csv'], key='input_csv')
            submitted = st.form_submit_button('Predict batch', type='primary', key='predict_batch', icon=':material/analytics:', width='stretch')
        if submitted:
            st.session_state.batch_result = None
            if uploaded is None:
                st.error('Choose a CSV file first.')
            elif uploaded.size > 2*1024*1024:
                st.error('The file must be no larger than 2 MB.')
            else:
                try:
                    data = pd.read_csv(io.BytesIO(uploaded.getvalue()), nrows=1001)
                    result, notices, event = predict_frame(data, cached_pipeline())
                    st.session_state.batch_result = (result, notices)
                    remember(event)
                except (ValueError, UnicodeError, pd.errors.ParserError) as error:
                    st.error(str(error))
        if st.session_state.batch_result is not None:
            result, notices = st.session_state.batch_result
            for notice in notices:
                st.warning(notice)
            st.subheader('Batch results')
            alerts = result['decision'].eq('Review suggested')
            with st.grid(3):
                st.metric('Total records', f'{len(result):,}', border=True)
                st.metric('Alerts', f'{int(alerts.sum()):,}', border=True)
                st.metric('Percentage flagged', f'{alerts.mean():.1%}', border=True)
            st.caption('Summary covers the entire last predicted batch, regardless of the filters below.')
            alerts_only = st.toggle('Show alerts only', key='batch_alerts_only')
            order = st.selectbox('Sort results', ['Original row order', 'Highest probability first',
                                                'Lowest probability first'], key='batch_sort')
            visible = result.loc[alerts].copy() if alerts_only else result.copy()
            if order != 'Original row order':
                visible = visible.sort_values('incident_probability',
                                              ascending=order == 'Lowest probability first', kind='stable')
            st.caption(f'Showing {len(visible):,} of {len(result):,} records. '
                       'The record column keeps the original input record number (1-based, excluding the CSV header and blank lines). '
                       'Use Sort results to set the download order.')
            if visible.empty:
                st.info('No alerts in this batch. Turn off Show alerts only to see all records.')
            st.dataframe(visible, hide_index=True, alt='Filtered batch probabilities and decisions with original input record numbers.')
            st.download_button('Download filtered results', visible.to_csv(index=False), 'tnr_filtered_predictions.csv',
                               mime='text/csv', key='download_filtered_predictions', disabled=visible.empty)
            st.download_button('Download all predictions', result.to_csv(index=False), 'tnr_predictions.csv', mime='text/csv', key='download_predictions')

    elif view == 'Session monitoring':
        st.subheader('Monitor this session', icon=':material/monitoring:')
        st.caption('Only your latest 50 prediction requests in this session. Refreshing or leaving may reset these records; download the summary to retain it.')
        summary, drift = monitoring_summary(st.session_state.events)
        if not summary:
            st.info('Make a prediction to see session monitoring.')
        else:
            with st.grid(3):
                st.metric('Records processed', f"{summary['records']:,}", border=True)
                st.metric('Alert rate', f"{summary['alert_rate']:.1%}", border=True)
                st.metric('95th percentile request time', f"{summary['p95_latency_ms']:.0f} ms", border=True)
            st.dataframe(drift.round(4), hide_index=True, alt='Input distribution changes and missing-value rates compared with development data.')
            st.caption('PSI above 0.2 or missingness more than 5 percentage points above baseline triggers review after 200 records. These are illustrative thresholds.')
            if (drift.Status == 'Review input changes').any():
                st.warning('Some inputs differ from the development data. Review data quality before relying on these predictions.')
            st.dataframe(pd.DataFrame({'Field':list(summary['unknown_category_rates']),
                                       'Unseen category rate':list(summary['unknown_category_rates'].values())}),
                         hide_index=True, alt='Rate of previously unseen station and weather categories in this session.')
            report = json.dumps({'summary':summary, 'drift':drift.to_dict('records'), 'run_id':SETTINGS['run_id']}, indent=2)
            st.download_button('Download monitoring summary', report, 'tnr_monitoring.json', mime='application/json', key='download_monitoring')
        st.info('Live accuracy cannot be measured here because verified incident outcomes are not collected.')

    else:
        st.subheader('Understand the model', icon=':material/model_training:')
        st.markdown('Random Forest with training-fitted preprocessing and a development-selected F2 threshold. Training data covers 2023-2024 and the Azuma train class.')
        metrics = SETTINGS['test_metrics']
        st.metric('Average precision', f"{metrics['AP']:.3f}", border=True)
        st.warning('The selected threshold detects more incidents but produces many false alerts. Performance on future services and other train classes is unverified.')
        st.markdown('The probability is a model estimate, not a calibrated guarantee. Use only information available before an incident. Weather units and feature timing need confirmation from the original data documentation.')
        st.caption('Model run: '+SETTINGS['run_id'])
        st.caption('No retraining occurs in this app. Uploaded records are processed in memory; session monitoring stores aggregates only.')

    st.space('small')
    st.caption('TNR incident prediction | MSc Applied AI | Estimates support review, not safety decisions.')
