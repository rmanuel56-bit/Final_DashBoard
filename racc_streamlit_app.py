
"""Run: python -m streamlit run racc_streamlit_app.py
Keep the three part_*.py files in the same folder. Install requirements.txt first.
"""
from io import BytesIO
from datetime import date, time
from pathlib import Path
import hashlib
import math
import re
import numpy as np
import pandas as pd
import streamlit as st
try:
    from part_2_data import REQUIRED, prepare_data, make_counts, statistical_analysis, features
    from part_3_models import classification_analysis, prediction_analysis
    from part_4_results import forecasting_analysis, download_package
    from part_5_clustering import clustering_analysis, hotspot_analysis
except ModuleNotFoundError as exc:
    st.error('Missing file or Python package: ' + str(exc.name))
    st.info('Extract the complete ZIP into one folder, then install requirements.txt. Run the main file only.')
    st.stop()

def show_table(title, frame, key):
    st.subheader(title)
    if frame.empty:
        st.info('No rows meet the requirements for this table.'); return
    st.dataframe(frame, width='stretch')
    st.download_button('Download CSV', frame.to_csv(index=False).encode('utf-8'),
                       file_name=key + '.csv', mime='text/csv', key='download_' + key)

def run_analysis(bundle, key, function, *args):
    try:
        with st.spinner('Running ' + key + '…'):
            bundle['results'][key] = function(*args)
        st.success('Analysis completed.')
    except Exception as exc:
        st.error(key.capitalize() + ': ' + str(exc))
        with st.expander('Error details'): st.exception(exc)

def show_classification(result):
    st.write('Selected using development data:', result['selected_name'])
    show_table('Classification performance (including Decision Tree)', result['metrics'], 'classification_metrics')
    show_table('Decision Tree precision, recall and F1 by class', result['decision_tree_report'], 'decision_tree_report')

    # Display the trained Decision Tree as a visual graph.
    st.subheader('Decision Tree Graph')
    if result.get('tree_dot'):
        st.graphviz_chart(result['tree_dot'], use_container_width=True)
    else:
        st.warning('Decision Tree graph data was not found. Check that part_3_models.py returns the tree_dot value.')

    if result['metrics'].iloc[0].ROC_AUC < .55:
        st.warning('Held-out discrimination is close to chance. Feature rankings are exploratory, not validated risk factors.')
    for title, key in [('Development comparison', 'cv'), ('Train/test dates', 'split'),
                       ('Class-level results', 'report'), ('Four-class reference results', 'multiclass_report')]:
        with st.expander(title): show_table(title, result[key], 'classification_' + key)
    st.write('Binary confusion matrix: 0 = minor/no injury; 1 = major/fatal.')
    st.dataframe(result['confusion'], width='stretch')
    st.subheader('Which variables matter to the selected model?')
    st.bar_chart(result['importance'].set_index('variable')['macro_F1_drop'])
    show_table('Variable importance', result['importance'], 'classification_importance')
    show_table('Variable-set comparisons', result['variable_combinations'], 'classification_variable_sets')
    show_table('Supported weather/road/vehicle combinations', result['observed_combinations'], 'observed_combinations')
    st.caption('Combinations use predictions from earlier-year training folds. Importance is post-evaluation and does not establish causation.')
    with st.expander('Simple reference-tree rules'): st.code(result['rules'], language='text')

def prediction_form(bundle):
    result = bundle['results'].get('classification')
    if result is None: return
    st.subheader('Try one severity prediction')
    with st.form('severity_form'):
        a, b = st.columns(2)
        when = a.date_input('Date', date(2024, 8, 15)); clock = b.time_input('Time', time(20, 0))
        location = a.text_input('Location', 'P1 San Teodoro')
        vehicle = b.text_input('Vehicle type', 'Motorcycle')
        weather = a.selectbox('Weather', sorted(bundle['data']['clean'].weather.dropna().unique()))
        road = b.selectbox('Road condition', sorted(bundle['data']['clean'].road_condition.dropna().unique()))
        gender = a.selectbox('Gender as recorded', ['Male', 'Female', 'Male & Female'])
        submitted = st.form_submit_button('Predict severity')
    if submitted:
        record = dict(zip(REQUIRED, [when.strftime('%d/%m/%Y'), clock.strftime('%I:%M %p'), location,
                                    weather, road, vehicle, '', '', gender]))
        incoming = prepare_data(pd.DataFrame([record]).to_csv(index=False).encode())['clean']
        probability = result['model'].predict_proba(features(incoming))[0, 1]
        st.metric('Model probability: major injury or fatal', f'{probability:.1%}')
        st.caption('Illustrative prediction among reported records. Review the performance table before use.')

def main():
    st.set_page_config(page_title='RACC analysis', layout='wide')

    # Load the custom theme from style.css in the same folder as this script.
    css_path = Path(__file__).resolve().parent / 'style.css'
    if css_path.is_file():
        css = css_path.read_text(encoding='utf-8')
        st.markdown(f'<style>\n{css}\n</style>', unsafe_allow_html=True)
    else:
        st.warning(f'Custom theme not loaded: {css_path.name} was not found beside this app.')

    st.title('RACC data analysis')
    st.caption('Upload your CSV and run the analysis you need. All results stay in this browser session.')
    upload = st.sidebar.file_uploader('Upload CSV dataset', type=['csv'], key='dataset_upload')
    with st.sidebar.expander('CSV and cleaning settings'):
        fix = st.checkbox('Apply documented provisional date corrections', True, key='date_fixes')
        encoding = st.selectbox('Encoding', ['utf-8-sig', 'utf-8', 'cp1252', 'latin-1'], key='encoding')
        separator_name = st.selectbox('Separator', ['Comma', 'Semicolon', 'Tab'], key='separator')
        separator = {'Comma': ',', 'Semicolon': ';', 'Tab': '\t'}[separator_name]
    coverage = st.sidebar.checkbox('Assume complete recording calendar', True, key='calendar_coverage')
    page = st.sidebar.radio('Analysis', ['1. Upload and cleaning', '2. Statistics and EDA',
        '3. Classification and prediction', '4. Forecasting and downloads',
        '5. K-Means clustering', '6. Accident hotspot analysis',
        '7. Decision-making support', '8. Accident hotspot mapping'], key='analysis_page')
    if upload is None:
        st.session_state.pop('racc_bundle', None)
        st.info('Upload RACC.csv using the left panel.')
        st.code(','.join(REQUIRED), language='text'); return
    signature = hashlib.sha256(upload.getvalue() + str((fix, encoding, separator, coverage)).encode()).hexdigest()
    bundle = st.session_state.get('racc_bundle')
    if bundle is None or bundle['signature'] != signature:
        st.session_state.pop('racc_bundle', None)
        try:
            prepared = prepare_data(upload.getvalue(), fix, encoding, separator)
        except Exception as exc:
            st.error('Could not read this dataset: ' + str(exc)); return
        bundle = {'signature': signature, 'data': prepared, 'results': {}, 'filename': upload.name}
        st.session_state['racc_bundle'] = bundle
    d = bundle['data']['clean']; results = bundle['results']
    a, b, c = st.columns(3)
    a.metric('Records', len(d)); b.metric('Usable injury grades', int(d.injury_grade.notna().sum()))
    c.metric('Analyses completed', len(results))
    st.caption('Repeated rows are retained. Counts describe reported records, not verified unique accidents or accident rates.')

    if page.startswith('1.'):
        st.header('Upload and data cleaning')
        show_table('Data quality', bundle['data']['audit'], 'data_quality')
        st.write('Exact repeats after the first occurrence:', bundle['data']['exact_repeats'])
        st.write('Unusable dates:', int(d.date.isna().sum()), '| Missing/unusable times:', int(d.hour.isna().sum()))
        show_table('Dates requiring review', bundle['data']['date_review'], 'date_review')
        show_table('Cleaned data', d, 'cleaned_data')
        st.info('Proposed year/date repairs require source-owner confirmation. Conscious and Unconscious are not injury grades. Missing target labels are not imputed.')

    elif page.startswith('2.'):
        st.header('Statistical analysis and EDA')
        if st.button('Run statistical analysis', key='run_statistics'):
            run_analysis(bundle, 'statistics', statistical_analysis, d)
        if 'statistics' in results:
            for title, key in [('Category frequencies', 'frequencies'), ('Exploratory association tests', 'associations'),
                               ('Severity-label coverage by year', 'severity_coverage'), ('Numeric description', 'numeric_summary')]:
                show_table(title, results['statistics'][key], 'statistics_' + key)
            st.caption('Association tests collapse provisional incidents, permute labels within year and adjust p-values using Benjamini–Hochberg. Independence and reporting completeness remain assumptions.')
        category = st.selectbox('Explore a variable', ['weather', 'road_condition', 'vehicle', 'area', 'severity', 'gender_group', 'cause'], key='eda_variable')
        st.bar_chart(d[category].fillna('missing').value_counts().head(20))
        st.subheader('Missing values')
        st.bar_chart(d[['date', 'hour', 'location', 'injury_grade']].isna().mean().mul(100))
        dated = d.loc[d.date.notna()]
        if not dated.empty:
            st.subheader('Monthly reported rows')
            st.line_chart(dated.groupby(pd.Grouper(key='date', freq='MS')).size())
            st.subheader('Severity vocabulary by year')
            st.bar_chart(pd.crosstab(d.year, d.severity.fillna('missing')))

    elif page.startswith('3.'):
        st.header('Classification and numeric prediction')
        st.write('Severity classification uses injury-grade recording years with at least 50% valid grades. The latest eligible dates are held out; preprocessing is fitted within training folds.')
        if st.button('Run classification', key='run_classification'):
            run_analysis(bundle, 'classification', classification_analysis, d)
        if 'classification' in results:
            show_classification(results['classification']); prediction_form(bundle)
        st.divider(); st.subheader('Predict daily reported-row counts')
        st.caption('One-day-ahead predictions use observed earlier days. A calendar day absent from the file is assumed to have zero recorded rows. MAE selection can favor a zero-median baseline; compare all error metrics.')
        if not coverage: st.info('Enable the complete recording-calendar assumption to model counts.')
        if st.button('Run numeric prediction', disabled=not coverage, key='run_prediction'):
            try: counts = make_counts(d)
            except Exception as exc: st.error(str(exc))
            else: run_analysis(bundle, 'prediction', prediction_analysis, counts)
        if 'prediction' in results:
            r = results['prediction']
            show_table('Numeric prediction performance', r['metrics'], 'prediction_metrics')
            st.line_chart(r['predictions'].set_index('date')[['actual', 'predicted']])
            show_table('Next day after the dataset end', r['next_day'], 'next_day')
            show_table('Daily prediction variables', r['importance'], 'prediction_importance')
            show_table('Daily variable-set comparisons', r['variable_combinations'], 'prediction_variable_sets')
            with st.expander('Development comparison and split'):
                show_table('Development MAE', r['cv'], 'prediction_cv'); st.dataframe(r['split'])
            st.caption('Importance describes the best learned reference if a constant baseline wins; it does not show that the learned model improves on that baseline.')

    elif page.startswith('4.'):
        st.header('Forecasting, model performance and downloads')
        horizon = st.slider('Months beyond the dataset end', 1, 24, 12, key='forecast_horizon')
        if st.button('Run monthly forecasting', disabled=not coverage, key='run_forecast'):
            try: counts = make_counts(d)
            except Exception as exc: st.error(str(exc))
            else: run_analysis(bundle, 'forecast', forecasting_analysis, counts, horizon)
        if 'forecast' in results:
            r = results['forecast']
            show_table('Monthly forecast performance', r['metrics'], 'forecast_metrics')
            st.line_chart(r['holdout'].set_index('date')[['actual', 'predicted']])
            show_table('Forecast after the dataset end', r['future'], 'future_forecast')
            st.line_chart(r['future'].set_index('date')[['predicted', 'approx_90pct_low', 'approx_90pct_high']])
            st.caption(f"Approximate 90% intervals use {r['calibration_errors']} development errors. Holdout coverage: {r['interval_coverage']:.1%}. Temporal dependence and small samples limit coverage guarantees.")
            st.info('Forecast dates follow the last dataset month and may already be in the past. Update the data before current operational use.')
            with st.expander('Forecast development comparison'): show_table('Development MAE', r['cv'], 'forecast_cv')
        performance = [r['metrics'].assign(task=task) for task, r in results.items() if 'metrics' in r]
        if performance: show_table('All completed model evaluations', pd.concat(performance, ignore_index=True), 'all_model_metrics')
        st.download_button('Download all completed results (ZIP)', download_package(bundle['data'], results, upload.name),
            file_name='RACC_results.zip', mime='application/zip', key='download_results')
        st.caption('The ZIP includes cleaned data and the analyses you have actually run. Run statistics, classification, numeric prediction and forecasting to include every task.')

    elif page.startswith('5.'):
        st.header('K-Means accident pattern clustering')
        st.caption('Exploratory groupings of reported incident proxies. Silhouette compares k values; clusters do not predict accident occurrence.')
        k_option = st.selectbox('Number of clusters', [3, 2, 4, 5, 6, 7, 8, 'Automatic (best Silhouette Score)'], index=0, key='cluster_k')
        if st.button('Run K-Means', key='run_clustering'):
            run_analysis(bundle, 'clustering', clustering_analysis, d, None if isinstance(k_option, str) else k_option)
        if 'clustering' in results:
            r=results['clustering']
            st.write('Selected:',r['selected_name'])
            show_table('Silhouette evaluation',r['silhouette'],'clustering_silhouette')
            st.bar_chart(r['silhouette'].set_index('k')['silhouette_score'])
            show_table('Cluster profiles',r['profiles'],'clustering_profiles')
            show_table('Cluster assignments',r['assignments'],'clustering_assignments')
            st.warning('Clusters summarize records only. They are not verified accident risk, causal factors, or future hotspot predictions.')
    elif page.startswith('6.'):
        st.header('Bunawan accident concentration by barangay')
        if st.button('Analyze barangay counts',key='run_hotspots'):
            run_analysis(bundle,'hotspots',hotspot_analysis,d)
        if 'hotspots' in results:
            r=results['hotspots']
            show_table('Barangay reported-incident proxy counts',r['barangay_counts'],'hotspot_barangays')
            st.bar_chart(r['barangay_counts'].set_index('area')['reported_incident_proxies'])
            show_table('Data limitations',r['data_limitations'],'hotspot_limitations')
            st.warning('Barangay counts are not road-segment hotspots. Road-name/segment extraction, verified coordinates, and traffic exposure are needed for AH26 versus municipal/barangay-road comparisons.')


    elif page.startswith('7.'):
        st.header('7. Decision-making support')
        st.write(
            'Compare two or more recorded conditions and review practical safety actions. '
            'Recommendations combine observed dataset patterns with general road-safety precautions; '
            'they do not prove that a factor caused an accident.'
        )
        st.caption(
            'All comparisons describe reported records only. Small groups and missing severity labels '
            'can make percentages unstable. Verify records and inspect the actual site before decisions.'
        )

        # Interactive combination analysis: leave a selector empty to include every value.
        factor_options = {
            'Weather': 'weather',
            'Road condition': 'road_condition',
            'Vehicle type': 'vehicle',
            'Recorded cause': 'cause',
            'Area / location': 'area',
        }
        chosen_factors = st.multiselect(
            'Choose at least two factors to compare',
            options=list(factor_options.keys()),
            default=['Weather', 'Road condition'],
            key='decision_factors',
        )
        selected_values = {}
        for label in chosen_factors:
            col = factor_options[label]
            if col not in d.columns:
                st.warning(f'The dataset does not contain the expected field for {label}: {col}.')
                continue
            values = sorted(d[col].dropna().astype(str).unique().tolist())
            selected_values[col] = st.multiselect(
                f'Filter {label.lower()} (leave empty for all)',
                options=values,
                default=[],
                key='decision_filter_' + col,
            )

        subset = d.copy()
        for col, values in selected_values.items():
            if values:
                subset = subset[subset[col].astype(str).isin(values)]
        st.subheader('Observed combination')
        a, b, c = st.columns(3)
        a.metric('Matching records', len(subset))
        severity_text = subset['severity'].fillna('').astype(str).str.casefold()
        severe_mask = severity_text.str.contains(
            r'major injury|serious injury|severe injury|\\bfatal\\b', regex=True
        )
        b.metric('Severe/fatal labels', int(severe_mask.sum()))
        b_rate = (100 * severe_mask.mean()) if len(subset) else 0.0
        c.metric('Severe/fatal share', f'{b_rate:.1f}%' if len(subset) else 'N/A')

        # Compare the selected subset with the full dataset, using only known severity labels.
        all_severity = d['severity'].fillna('').astype(str).str.casefold()
        all_known = all_severity.str.strip().ne('')
        subset_known = severity_text.str.strip().ne('')
        overall_severe_rate = (
            100 * all_severity[all_known].str.contains(
                r'major injury|serious injury|severe injury|\\bfatal\\b', regex=True
            ).mean()
        ) if all_known.any() else np.nan
        subset_severe_rate = (
            100 * severity_text[subset_known].str.contains(
                r'major injury|serious injury|severe injury|\\bfatal\\b', regex=True
            ).mean()
        ) if subset_known.any() else np.nan
        if pd.notna(subset_severe_rate) and pd.notna(overall_severe_rate):
            st.write(f'Known-severity severe/fatal share in selected records: **{subset_severe_rate:.1f}%**')
            st.write(f'Known-severity severe/fatal share across all records: **{overall_severe_rate:.1f}%**')
            st.write(f'Difference: **{subset_severe_rate - overall_severe_rate:+.1f} percentage points**')
        else:
            st.info('There are not enough known severity labels to compare severe/fatal shares.')

        if len(chosen_factors) < 2:
            st.info('Choose at least two factors above to make a multi-factor comparison.')
        elif len(subset) == 0:
            st.warning('No records match these selections. Clear one or more filters and try again.')
        else:
            st.subheader('Combination details')
            display_cols = [factor_options[x] for x in chosen_factors if factor_options[x] in subset.columns]
            display_cols = list(dict.fromkeys(display_cols + ['severity']))
            st.dataframe(subset[display_cols].head(200), use_container_width=True)
            if len(subset) > 200:
                st.caption('Showing the first 200 matching records; summary metrics use all matching records.')

        st.subheader('Recommended actions based on the selected conditions')
        recommendation_items = []
        selected_weather = ' '.join(selected_values.get('weather', [])).casefold()
        selected_road = ' '.join(selected_values.get('road_condition', [])).casefold()
        selected_vehicle = ' '.join(selected_values.get('vehicle', [])).casefold()
        selected_cause = ' '.join(selected_values.get('cause', [])).casefold()
        if any(x in selected_weather for x in ['rain', 'storm', 'wet']):
            recommendation_items.append((
                'Rainy / stormy weather selected',
                'Reduce speed, increase following distance, use headlights as appropriate, and avoid sudden braking or steering. Check tire tread and brake operation before travel.'
            ))
        if any(x in selected_road for x in ['mud', 'slipper', 'wet', 'flood', 'pothole', 'loose']):
            recommendation_items.append((
                'Potentially slippery or damaged road selected',
                'Approach slowly and avoid abrupt braking, acceleration, or turning. Road personnel should inspect the surface, drainage, mud/silt buildup, and potholes; place warnings only where a hazard is confirmed.'
            ))
        if any(x in selected_vehicle for x in ['motorcycle', 'motor cycle', 'scooter']):
            recommendation_items.append((
                'Motorcycle selected',
                'Check both brakes, tire condition and pressure, lights, and helmet fastening. On slippery roads, keep movements smooth, avoid sharp leaning, and increase stopping distance.'
            ))
        if any(x in selected_cause for x in ['brake', 'mechanical', 'tire', 'tyre']):
            recommendation_items.append((
                'Recorded cause mentions a vehicle/mechanical issue',
                'Arrange a qualified vehicle inspection and check the relevant component before the vehicle returns to service. Treat the recorded cause as unverified until confirmed.'
            ))
        if subset_severe_rate is not None and pd.notna(subset_severe_rate) and pd.notna(overall_severe_rate) and subset_severe_rate > overall_severe_rate:
            recommendation_items.append((
                'Observed severe/fatal share is above the dataset-wide share',
                'Validate the source records and review the combination with road-safety personnel. Check exposure and reporting completeness before allocating resources; the difference alone does not establish increased risk.'
            ))
        if subset['severity'].fillna('').astype(str).str.contains(r'(?i)\\bfatal\\b').any():
            recommendation_items.append((
                'Fatal label present in the selected records',
                'Verify the incident record promptly and follow the responsible agency’s established review process. Consider a site assessment by qualified personnel; do not infer the cause from this dashboard alone.'
            ))
        if not recommendation_items:
            recommendation_items.append((
                'General precaution',
                'Maintain vehicles in roadworthy condition, obey speed limits, use appropriate protective equipment, and verify local road conditions before recommending infrastructure changes.'
            ))
        for heading, advice in recommendation_items:
            st.markdown(f'**{heading}**')
            st.write(advice)

        st.subheader('Compare combinations in the data')
        if len(chosen_factors) >= 2:
            group_cols = [factor_options[x] for x in chosen_factors if factor_options[x] in d.columns]
            combo_data = d.copy()
            for col, values in selected_values.items():
                if values:
                    combo_data = combo_data[combo_data[col].astype(str).isin(values)]
            if group_cols and not combo_data.empty:
                combo_data['_known_severity'] = combo_data['severity'].fillna('').astype(str).str.strip().ne('')
                combo_data['_severe_fatal'] = combo_data['severity'].fillna('').astype(str).str.casefold().str.contains(
                    r'major injury|serious injury|severe injury|\\bfatal\\b', regex=True
                )
                combo_table = combo_data.groupby(group_cols, dropna=False).agg(
                    reported_records=('severity', 'size'),
                    known_severity_records=('_known_severity', 'sum'),
                    severe_fatal_records=('_severe_fatal', 'sum'),
                ).reset_index()
                combo_table['severe_fatal_share_pct'] = np.where(
                    combo_table['known_severity_records'] > 0,
                    100 * combo_table['severe_fatal_records'] / combo_table['known_severity_records'],
                    np.nan,
                )
                combo_table = combo_table.sort_values(
                    ['reported_records', 'severe_fatal_share_pct'], ascending=[False, False]
                )
                show_table('Factor-combination comparison', combo_table, 'decision_factor_combinations')
            else:
                st.info('No combinations are available for the current filters.')

        st.subheader('Area review priorities')
        decision = d.copy()
        decision['area'] = decision['area'].fillna('Unknown').astype(str).str.strip()
        decision['severity_text'] = decision['severity'].fillna('').astype(str).str.casefold()
        decision['is_fatal'] = decision['severity_text'].str.contains(r'\\bfatal\\b', regex=True).astype(int)
        decision['is_severe'] = decision['severity_text'].str.contains(
            r'major injury|serious injury|severe injury|\\bfatal\\b', regex=True
        ).astype(int)
        decision['is_unknown_severity'] = decision['severity'].isna().astype(int)
        decision_summary = decision.groupby('area', dropna=False).agg(
            reported_records=('area', 'size'),
            severe_or_fatal_records=('is_severe', 'sum'),
            fatal_records=('is_fatal', 'sum'),
            unknown_severity_records=('is_unknown_severity', 'sum'),
        ).reset_index()
        if decision_summary.empty:
            st.info('No area-level records are available for decision support.')
        else:
            max_records = max(int(decision_summary['reported_records'].max()), 1)
            max_severe = max(int(decision_summary['severe_or_fatal_records'].max()), 1)
            decision_summary['screening_score'] = 100 * (
                0.60 * decision_summary['reported_records'] / max_records +
                0.40 * decision_summary['severe_or_fatal_records'] / max_severe
            )
            decision_summary['suggested_review_level'] = pd.cut(
                decision_summary['screening_score'],
                bins=[-0.01, 25, 50, 75, 100.01],
                labels=['Routine review', 'Monitor', 'High-priority review', 'Urgent review'],
            ).astype(str)
            decision_summary = decision_summary.sort_values(
                ['screening_score', 'reported_records'], ascending=False
            ).reset_index(drop=True)
            a, b, c = st.columns(3)
            a.metric('Areas assessed', len(decision_summary))
            b.metric('Reported records', len(decision))
            c.metric('Severe/fatal labels', int(decision_summary['severe_or_fatal_records'].sum()))
            show_table('Area review priorities', decision_summary, 'decision_support_priorities')
            st.bar_chart(decision_summary.head(15).set_index('area')['screening_score'])
            st.warning(
                'Scores are relative to this dataset, not risk probabilities. Verify duplicate reports, '
                'traffic exposure, coordinates, and on-site conditions before taking action.'
            )

    elif page.startswith('8.'):
        st.header('8. Accident hotspot mapping')
        st.caption('Upload a verified coordinate lookup for recorded locations. Coordinates represent lookup points, not necessarily exact crash sites.')
        st.write('Required lookup CSV columns: LOCATION CLEAN, LATITUDE, LONGITUDE.')
        geo_upload = st.file_uploader('Upload location coordinates CSV', type=['csv'], key='hotspot_coordinates')
        if geo_upload is not None:
            try:
                import folium
                from branca.element import Element
                from streamlit_folium import st_folium

                def normalize_location(value):
                    if pd.isna(value):
                        return None
                    value = re.sub(r'\s+', ' ', str(value)).strip()
                    value = re.sub(r'(?i)\bP\s*-?\s*(\d+)\b', lambda m: 'P' + m.group(1), value)
                    return value.casefold() or None

                geo = pd.read_csv(geo_upload, encoding='utf-8-sig')
                geo.columns = [str(c).strip().upper().replace('_', ' ') for c in geo.columns]
                needed = {'LOCATION CLEAN', 'LATITUDE', 'LONGITUDE'}
                if not needed.issubset(geo.columns):
                    st.error(f'Missing lookup columns: {sorted(needed - set(geo.columns))}')
                elif 'location' not in d.columns:
                    st.error('Cleaned dataset has no location column.')
                elif 'injury_grade' not in d.columns:
                    st.error('The cleaned dataset has no usable injury-grade field; severity-colored mapping cannot be generated.')
                else:
                    geo['_key'] = geo['LOCATION CLEAN'].map(normalize_location)
                    for c in ['LATITUDE', 'LONGITUDE']:
                        geo[c] = pd.to_numeric(geo[c], errors='coerce')
                    geo = geo.dropna(subset=['_key', 'LATITUDE', 'LONGITUDE'])
                    geo = geo[geo['LATITUDE'].between(-90, 90) & geo['LONGITUDE'].between(-180, 180)].copy()
                    if geo['_key'].duplicated().any():
                        st.warning('Duplicate location names in the lookup; the first valid coordinate is used. Verify these entries.')
                    geo = geo.drop_duplicates('_key')
                    map_by = st.radio('Map records by', ['Barangay (all records placed in the ten barangays)', 'Exact location text'], key='hotspot_map_by')

                    if map_by.startswith('Barangay'):
                        # Each distinct incident proxy (date, time, location) is counted once in its barangay.
                        locs = d[['area', 'proxy', 'injury_grade']].drop_duplicates(['area', 'proxy']).copy()
                        locs['location'] = locs['area'].astype('string').str.title()
                        locs['_key'] = locs['area'].map(normalize_location)
                        locs = locs[locs['_key'].isin(geo['_key'])]
                        st.caption('Barangay mode counts distinct incident proxies per barangay. Points are barangay lookup points, not crash sites. Records outside the ten barangays are not shown.')
                    else:
                        locs = d[['location', 'injury_grade']].copy()
                        locs['_key'] = locs['location'].map(normalize_location)
                        locs = locs.dropna(subset=['_key'])
                        st.caption('Exact-text mode plots only records whose location text equals a name in the lookup file, so most records are not shown.')
                    locs['severity_group'] = locs['injury_grade'].astype('string').str.strip().str.lower()
                    valid_grades = ['fatal', 'major injury', 'minor injury', 'no injury']
                    locs['severity_group'] = locs['severity_group'].where(locs['severity_group'].isin(valid_grades), 'unknown')
                    counts = locs.groupby('_key').agg(
                        records=('_key', 'size'), location=('location', 'first'),
                        fatal=('severity_group', lambda x: int((x == 'fatal').sum())),
                        major_injury=('severity_group', lambda x: int((x == 'major injury').sum())),
                        minor_injury=('severity_group', lambda x: int((x == 'minor injury').sum())),
                        no_injury=('severity_group', lambda x: int((x == 'no injury').sum())),
                        unknown=('severity_group', lambda x: int((x == 'unknown').sum()))
                    ).reset_index()
                    mapped = counts.merge(geo[['_key', 'LATITUDE', 'LONGITUDE']], on='_key', how='inner')
                    st.write(f'Matched {len(mapped)} of {len(counts)} distinct recorded locations.')
                    if mapped.empty:
                        st.info('No locations matched. Check spelling and ensure the lookup uses the same location names as the accident records.')
                    else:
                        # Use solid, high-contrast colors. Fatal or major injury
                        # makes the location high priority; minor injury is moderate.
                        def classify_location(row):
                            if row['fatal'] > 0 or row['major_injury'] > 0:
                                return 'High priority — Fatal/major injury recorded', '#FF1744'
                            if row['minor_injury'] > 0:
                                return 'Moderate priority — Minor injury recorded', '#FFB300'
                            if row['no_injury'] > 0:
                                return 'Lower priority — No injury recorded', '#00E676'
                            return 'Unclassified severity', '#B388FF'

                        risk = mapped.apply(classify_location, axis=1)
                        mapped['risk_level'] = [x[0] for x in risk]
                        shade_by = st.radio('Darken markers by', ['Reported records (more records = darker)', 'Major or fatal records (more = darker)'], key='hotspot_shade')
                        mapped['risk_value'] = mapped['records'] if shade_by.startswith('Reported') else mapped['fatal'] + mapped['major_injury']
                        from branca.colormap import LinearColormap
                        risk_scale = LinearColormap(['#FFF3B0', '#FD8D3C', '#BD0026', '#4D0010'], vmin=0, vmax=max(1, float(mapped['risk_value'].max())))
                        risk_scale.caption = 'Risk indicator: darker color = higher (' + ('reported records' if shade_by.startswith('Reported') else 'major or fatal records') + ')'
                        mapped['map_color'] = [risk_scale(float(v)) for v in mapped['risk_value']]
                        m = folium.Map(location=[mapped['LATITUDE'].mean(), mapped['LONGITUDE'].mean()], zoom_start=12, control_scale=True)
                        for _, r in mapped.iterrows():
                            popup_html = (
                                f"<b>{r['location']}</b><br>Risk classification: {r['risk_level']}<br>"
                                f"Total reported records: {r['records']}<br>Fatal: {r['fatal']}<br>"
                                f"Major injury: {r['major_injury']}<br>Minor injury: {r['minor_injury']}<br>"
                                f"No injury: {r['no_injury']}<br>Unknown/unusable severity: {r['unknown']}"
                            )
                            marker_location = [r['LATITUDE'], r['LONGITUDE']]
                            folium.CircleMarker(
                                location=marker_location,
                                radius=min(26, 6 + 1.6 * math.sqrt(r['records'])),
                                color='#222222', weight=1.5, fill=True,
                                fill_color=r['map_color'], fill_opacity=1.0,
                                tooltip=f"{r['location']} — {r['risk_level']} ({r['records']} records)",
                                popup=folium.Popup(popup_html, max_width=300)
                            ).add_to(m)

                        risk_scale.add_to(m)
                        st_folium(m, width=None, height=560, returned_objects=[])
                        show_cols = ['location', 'records', 'fatal', 'major_injury', 'minor_injury', 'no_injury', 'unknown', 'risk_level', 'LATITUDE', 'LONGITUDE']
                        st.dataframe(mapped[show_cols], use_container_width=True)
                        st.download_button('Download severity hotspot map HTML', m.get_root().render(),
                                           file_name='Bunawan_RoadAccident_Severity_Hotspots.html', mime='text/html')
                        st.warning('Marker color follows the selected indicator: the darker the color, the higher the count. This is a screening view of recorded counts and labels, not a calculated accident probability, an exposure-adjusted risk rate, or proof that the lookup point is the exact crash site.')
            except Exception as exc:
                st.error(f'Could not process the location coordinates: {exc}')

if __name__ == '__main__':
    main()
