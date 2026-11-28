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
        if st.button('Run K-Means', key='run_clustering'):
            run_analysis(bundle, 'clustering', clustering_analysis, d)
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
